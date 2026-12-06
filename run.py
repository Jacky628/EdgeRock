#!/usr/bin/env python3
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'runtime'))
os.environ.pop('PYTHONPATH', None)

import argparse
import json
import runpy
import time

from inference import ROOT, Engine, dump


def benchmark(args):
    import torch
    from benchmark_workloads import build_benchmark_workload
    from collections import deque
    from inference import Stream

    engine = Engine(args.model, args.batch, args.profile, backend=args.backend, device=args.device, dtype=args.dtype)
    mode = args.workload_mode
    use_cuda = engine.device.type == 'cuda'
    eos = getattr(engine.model.generation_config, 'eos_token_id', None)
    if eos is None:
        eos = engine.tokenizer.eos_token_id
    eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
    if engine.tokenizer.eos_token_id is not None:
        eos.append(engine.tokenizer.eos_token_id)
    chat_end = engine.tokenizer.get_vocab().get('<|im_end|>')
    if chat_end is not None:
        eos.append(chat_end)
    eos = tuple(dict.fromkeys(eos))
    fixed = mode in {'fixed_shared', 'unique_prompts'}
    specialized = (engine.backend == 'cuda' and fixed and len(engine.tokenizer) >= 20
                   and not engine.model.config.has_experimental_memory_features())
    waves = [build_benchmark_workload(
        mode=mode, batch_size=args.batch, k=args.k,
        prefill_length=max(1, args.prefill // 4) if i and args.batch == 1 else args.prefill,
        max_new_tokens=max(1, args.max_new_tokens // 2) if i and args.batch == 1 else args.max_new_tokens,
        vocab_size=len(engine.tokenizer),
        eos_token_ids=eos, seed=i, device=engine.device if specialized else 'cpu',
    ) for i in range(2 if mode == 'mixed_length' else 1)]

    def measure(warmup):
        cap = args.warmup if warmup else args.max_new_tokens
        seed = 20260827 if warmup else 20260828 + args.prefill + (args.batch if args.batch > 1 else 0)
        first = waves[0]
        if specialized:
            result = engine.benchmark_generate(
                engine.model, first['input_ids'], first['attention_mask'], slot_batch_size=args.batch,
                max_new_tokens=cap, temperature=1.0, top_k=20, top_p=0.95, presence_penalty=1.5,
                eos_token_ids=(), pad_token_id=engine.tokenizer.pad_token_id, stop_check_interval_tokens=128,
                attempt_ids=first['attempt_ids'], prefill_group_ids=first['prefill_group_ids'],
                max_new_tokens_per_attempt=torch.full_like(first['attempt_ids'], cap),
                refill_batch_size=min(args.batch, 16), refill_prefetch_size=min(args.batch, 16),
                prefill_chunk_size=min(4 if args.prefill >= 8192 else 16, max(1, 32768 // args.prefill)),
                prefill_token_chunk_size=16384, sampling_vocab_size=len(engine.tokenizer),
                counter_sampling_backend='triton_top20', counter_seed=seed,
                adaptive_tail_compaction=False, mechanical_repetition_early_stop=False)
            return result.metrics, int(result.generated_lengths.sum())

        queue = deque()
        for wave, workload in enumerate(waves):
            for i, length in enumerate(workload['prompt_lengths']):
                queue.append(dict(input_ids=workload['input_ids'][i, -length:].tolist(),
                    attempt_id=wave*args.batch+i,
                    prefill_group_id=wave*args.batch+int(workload['prefill_group_ids'][i]),
                    max_tokens=cap if warmup else int(workload['max_new_tokens_per_attempt'][i])))

        def fetch(count):
            return [queue.popleft() for _ in range(min(count, len(queue)))]

        stream = Stream(engine, fetch, lambda rows: None)
        metrics = engine.run_stream(stream, fetch(args.batch), cap=cap, temperature=1.0,
            top_k=min(20, len(engine.tokenizer)), top_p=0.95, presence_penalty=1.5, seed=seed,
            fixed=fixed, mechanical=False, stop_interval=1 if not fixed else 128, eos_ids=first['eos_token_ids'])
        return metrics, stream.completed_tokens

    with torch.inference_mode():
        start = time.perf_counter()
        warm, _ = measure(True)
        cold = dict(seconds=time.perf_counter()-start, ttft_seconds=warm['initial_prefill_seconds'])
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(engine.device)
        metrics, generated = measure(False)
    prefill = metrics['initial_prefill_seconds'] + metrics['refill_prefill_seconds']
    decode = metrics['generation_wall_seconds'] - prefill
    tokens = sum(w['unique_prefill_tokens'] for w in waves)
    receipt = dict(status='COMPLETE', workload_mode=mode, unique_prompts=sum(w['unique_prompts'] for w in waves),
        unique_prefill_tokens=tokens, batch=args.batch, k=args.k, prefill_tokens=args.prefill,
        generated_tokens=generated, decode_tokens=args.max_new_tokens,
        ttft_seconds=metrics.get('time_to_first_token_seconds', metrics['initial_prefill_seconds']), decode_seconds=decode,
        decode_tokens_per_second=metrics['decode_useful_token_events']/max(decode, 1e-9),
        prefill_unique_tokens_per_second=tokens/max(prefill, 1e-9),
        end_to_end_output_tokens_per_second=generated/metrics['generation_wall_seconds'],
        peak_allocated_gib=torch.cuda.max_memory_allocated(engine.device)/2**30 if use_cuda else None,
        peak_reserved_gib=torch.cuda.max_memory_reserved(engine.device)/2**30 if use_cuda else None,
        warmup=cold, model_load_seconds=engine.load_seconds, operators=engine.operators,
        torch=torch.__version__, backend=engine.backend, gpu=torch.cuda.get_device_name(engine.device) if use_cuda else None,
        metrics=metrics)
    dump(args.output, receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def generation_engine(args):
    return Engine(
        args.model, args.batch, args.profile, backend=args.backend, device=args.device, dtype=args.dtype,
        prefix_cache=args.prefix_cache, prefix_cache_max_bytes=args.prefix_cache_max_bytes,
        prefix_cache_stride=args.prefix_cache_stride, speculative_draft_k=args.speculative_draft_k,
        speculative_measure_baseline=args.speculative_measure_baseline,
    )


def serve(args):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from queue import Queue
    import threading
    import uuid
    from transformers import TextStreamer
    engine = generation_engine(args)
    warmup_started = time.perf_counter()
    if args.batch == 1:
        engine.generate([dict(prompt='Compute 17 × 23.', max_tokens=16)], cap=16, mechanical=False)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value, status=200):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/v1/models':
                self.send_json(dict(object='list', data=[dict(id='EdgeRock-4B', object='model', owned_by='rockmatrix-ai')]))
            else:
                self.send_json(dict(status='READY', model='EdgeRock-4B', backend=engine.backend, batch_capacity=args.batch))

        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                standard = self.path == '/v1/chat/completions'
                if self.path not in {'/', '/v1/chat/completions'}:
                    self.send_json({'error': {'message': 'Unknown endpoint'}}, 404)
                    return
                unsupported = [key for key in ['tools', 'tool_choice', 'response_format', 'stop'] if request.get(key)]
                if unsupported or request.get('n', 1) != 1:
                    self.send_json({'error': {'message': 'This endpoint supports plain text chat with n=1.'}}, 400)
                    return
                prompts = [{'messages': request['messages']}] if standard else request.get('prompts') or [{'messages': request['messages']}]
                settings = {key: request[key] for key in ['temperature', 'top_k', 'top_p', 'presence_penalty', 'seed'] if key in request}
                cap = int(request.get('max_completion_tokens', request.get('max_tokens', request.get('max_new_tokens', args.max_new_tokens))))
                identity, created = 'chatcmpl-' + uuid.uuid4().hex, int(time.time())

                def completion(rows):
                    row = rows[0]
                    text = engine.tokenizer.decode([t for t in row['response_ids'] if t not in (248044, 248046)], skip_special_tokens=False)
                    usage = dict(prompt_tokens=row['prompt_tokens'], completion_tokens=row['generated_tokens'], total_tokens=row['prompt_tokens']+row['generated_tokens'])
                    reason = 'length' if row['cap_hit'] else 'stop'
                    return text, usage, reason

                if standard and request.get('stream'):
                    queue = Queue()
                    class TokenStream(TextStreamer):
                        def on_finalized_text(self, text, stream_end=False):
                            if text:
                                queue.put(('text', text))
                    decoder = TokenStream(engine.tokenizer, skip_prompt=False, skip_special_tokens=False)
                    def on_tokens(attempt, tokens):
                        tokens = [t for t in tokens if t not in (248044, 248046)]
                        if tokens:
                            decoder.put(engine.torch.tensor(tokens)[None])
                    def generate():
                        try:
                            with lock:
                                rows, metrics = engine.generate(prompts, cap=cap, on_tokens=on_tokens, **settings)
                            decoder.end()
                            queue.put(('done', completion(rows)))
                        except Exception as error:
                            queue.put(('error', str(error)))
                    threading.Thread(target=generate, daemon=True).start()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    def event(value):
                        self.wfile.write(('data: ' + json.dumps(value, ensure_ascii=False) + '\n\n').encode())
                        self.wfile.flush()
                    event(dict(id=identity, object='chat.completion.chunk', created=created, model='EdgeRock-4B', choices=[dict(index=0, delta={'role':'assistant'}, finish_reason=None)]))
                    while True:
                        kind, value = queue.get()
                        if kind == 'error':
                            event({'error': {'message': value}})
                            break
                        if kind == 'text':
                            event(dict(id=identity, object='chat.completion.chunk', created=created, model='EdgeRock-4B', choices=[dict(index=0, delta={'content':value}, finish_reason=None)]))
                        else:
                            text, usage, reason = value
                            event(dict(id=identity, object='chat.completion.chunk', created=created, model='EdgeRock-4B', choices=[dict(index=0, delta={}, finish_reason=reason)]))
                            if request.get('stream_options', {}).get('include_usage'):
                                event(dict(id=identity, object='chat.completion.chunk', created=created, model='EdgeRock-4B', choices=[], usage=usage))
                            break
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
                    return
                with lock:
                    rows, metrics = engine.generate(prompts, cap=cap, **settings)
                if standard:
                    text, usage, reason = completion(rows)
                    self.send_json(dict(id=identity, object='chat.completion', created=created, model='EdgeRock-4B', choices=[dict(index=0, message={'role':'assistant', 'content':text}, finish_reason=reason)], usage=usage))
                else:
                    self.send_json(dict(outputs=rows, metrics=metrics))
            except (KeyError, TypeError, ValueError) as error:
                self.send_json({'error': {'message': str(error)}}, 400)
            except (BrokenPipeError, ConnectionResetError):
                return

    print(json.dumps(dict(status='READY', host=args.host, port=args.port, backend=engine.backend,
        batch=args.batch, warmup_seconds=time.perf_counter()-warmup_started)), flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


def main():
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('NLTK_DATA', str(ROOT/'runtime/third_party/verifiers/nltk_data'))
    if len(sys.argv)>1 and sys.argv[1]=='_verify':
        kind=sys.argv[2]
        sys.argv=[sys.argv[0],*sys.argv[3:]]
        runpy.run_module('evaluation.'+{'math':'math_verifier','code':'code_verifier','instruction':'instruction_verifier'}[kind],run_name='__main__')
        return
    parser=argparse.ArgumentParser(description='EdgeRock-4B inference and reproducible evaluation')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['demo','generate','serve','benchmark','evaluate','score','status','_worker','audit','train-demo','stress-gen']:
        p=sub.add_parser(name)
        p.add_argument('--model',type=Path,default=ROOT)
        p.add_argument('--output',type=Path,default=Path('outputs')/name)
        if name in {'demo','generate','serve','benchmark','evaluate','_worker'}:
            p.add_argument('--batch',type=int,default=1 if name in {'demo','serve'} else (None if name=='generate' else 320))
            p.add_argument('--backend',choices=['auto','torch','cuda'],default='auto')
            p.add_argument('--device')
            p.add_argument('--dtype',choices=['float32','float16','bfloat16'])
            p.add_argument('--profile',choices=['fast','reference'],default='fast')
            p.add_argument('--max-new-tokens',type=int,default=4096 if name in {'demo','benchmark'} else 131072)
        if name in {'demo','generate','evaluate','_worker','train-demo','stress-gen'}:
            p.add_argument('--seed',type=int,default=20260923)
        if name in {'demo', 'generate', 'serve'}:
            p.add_argument('--prefix-cache', action='store_true')
            p.add_argument('--prefix-cache-max-bytes', type=int)
            p.add_argument('--prefix-cache-stride', type=int)
            p.add_argument('--speculative-draft-k', type=int, default=0)
            p.add_argument('--speculative-measure-baseline', action='store_true')
        if name=='demo':
            p.add_argument('--prompt',default='计算 17 × 23，并简短说明计算过程。')
        if name=='generate':
            p.add_argument('--input',type=Path,required=True)
        if name=='serve':
            p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000)
        if name=='benchmark':
            p.add_argument('--prefill',type=int,default=4096)
            p.add_argument('--warmup',type=int,default=256)
            p.add_argument('--k',type=int,default=None)
            p.add_argument('--workload-mode',choices=['fixed_shared','unique_prompts','natural_stop','mixed_length'],default='fixed_shared')
        if name=='audit':
            p.add_argument('--batch',type=int,default=1)
        if name=='train-demo':
            p.add_argument('--steps',type=int,default=12)
        if name in {'stress-gen', 'evaluate'}:
            p.add_argument('--seq-len',type=int,default=64)
            p.add_argument('--num-facts',type=int,default=16)
            p.add_argument('--num-updates',type=int,default=6)
            p.add_argument('--num-distractors',type=int,default=12)
            p.add_argument('--num-switches',type=int,default=12)
            p.add_argument('--num-patches',type=int,default=16)
        if name=='stress-gen':
            p.add_argument('--samples-per-track',type=int,default=4)
        if name in {'evaluate','score'}:
            p.add_argument('--suite',choices=['text','memory','vision','stress'],default='text')
            p.add_argument('--sources',nargs='*')
            p.add_argument('--cpu-workers',type=int,default=160)
        if name=='evaluate':
            p.add_argument('--stress-input',type=Path,help='Read stress-gen JSONL instead of synthesizing questions.')
            p.add_argument('--gpus',default='0')
            p.add_argument('--attempts',type=Path,help='Rerun selected source/question/sample identities from a Parquet file.')
            p.add_argument('--limit-per-source',type=int)
            p.add_argument('--k',type=int,help='Override automatic K; such runs are reported separately.')
            p.add_argument('--generate-only',action='store_true')
        if name=='_worker':
            p.add_argument('--rank',type=int,required=True)
            p.add_argument('--port',type=int,required=True)
            p.add_argument('--suite',choices=['text','memory','vision','stress'],default='text')
    args=parser.parse_args()
    if args.command=='generate' and args.batch is None:
        args.batch = 1 if (args.prefix_cache or args.speculative_draft_k) else 320
    if args.command=='benchmark':
        if args.k is None:
            args.k = next((k for k in range(min(8, args.batch), 0, -1) if args.batch % k == 0), 1) if args.workload_mode == 'fixed_shared' else 1
        if args.workload_mode != 'fixed_shared' and args.k != 1:
            parser.error('k must be 1 for workloads with unique prompts')
        if min(args.batch, args.prefill, args.max_new_tokens, args.warmup, args.k) < 1:
            parser.error('benchmark batch, lengths, warmup, and k must be positive')
        if args.batch % args.k:
            parser.error('benchmark k must divide batch size')
        benchmark(args)
    elif args.command=='audit':
        from configuration_edgerock import EdgeRockConfig
        from training.ablations import audit_architecture_and_state
        from serving.speculative import audit_speculative_draft_support
        cfg_path = args.model / 'config.json' if args.model.is_dir() else args.model
        cfg = EdgeRockConfig(**json.loads(cfg_path.read_text()))
        report = {
            'architecture': audit_architecture_and_state(cfg, batch_size=args.batch),
            'speculative_draft': audit_speculative_draft_support(args.model),
        }
        dump(args.output, report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    elif args.command=='train-demo':
        from training.minimal_case import run_minimal_scorer_repro
        report = run_minimal_scorer_repro(steps=args.steps, seed=args.seed)
        dump(args.output, report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    elif args.command=='stress-gen':
        from evaluation.stress_suite import generate_stress_suite
        from evaluate import stress_options, stress_tokenizer
        tokenizer = stress_tokenizer(args.model) if args.model != ROOT or (ROOT/'tokenizer.json').exists() else None
        suite = generate_stress_suite(samples_per_track=args.samples_per_track, tokenizer=tokenizer,
                                      paired_controls=True, **stress_options(args))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in suite))
        print(json.dumps({'status': 'COMPLETE', 'samples': len(suite), 'seq_len': args.seq_len, 'output': str(args.output)}, ensure_ascii=False), flush=True)
    elif args.command=='serve':
        serve(args)
    elif args.command in {'demo','generate'}:
        prompts=[args.prompt] if args.command=='demo' else [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
        engine=generation_engine(args)
        rows,metrics=engine.generate(prompts,cap=args.max_new_tokens,seed=args.seed)
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'responses.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        dump(args.output/'metrics.json',metrics)
        for row in rows:
            print(row['response'],flush=True)
        print(json.dumps({'ttft_seconds':metrics.get('time_to_first_token_seconds', metrics['initial_prefill_seconds']),'decode_tokens_per_second':metrics['decode_tokens_per_second'],'output':str(args.output)},ensure_ascii=False))
    elif args.command=='status':
        print((args.output/'STATUS.json').read_text())
    else:
        from evaluate import evaluate,score,worker
        {'evaluate':evaluate,'score':score,'_worker':worker}[args.command](args)

if __name__ == '__main__':
    main()
