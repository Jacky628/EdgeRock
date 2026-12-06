# Running EdgeRock-4B

[Model overview](README.md) · [Runtime and measurement protocol](docs/runtime.md) · [Full results](docs/results.md)

This repository provides inference and evaluation code. Download the matching checkpoint from [Hugging Face](https://huggingface.co/rockmatrix-ai/EdgeRock). Run the commands below from this repository's root and pass the checkpoint directory with `--model`.

## Installation

Install PyTorch for your platform, then install the bundled Transformers dependency and runtime:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ./wheels/transformers-5.7.0.dev0-py3-none-any.whl -e .
hf download rockmatrix-ai/EdgeRock --local-dir checkpoints/EdgeRock-4B \
  --include '*.safetensors' '*.json' '*.jinja' 'tokenizer*' 'vocab*' 'merges*' \
  --exclude 'evaluation_data/*'
cp config.json configuration_edgerock.py modeling_edgerock.py checkpoints/EdgeRock-4B/
```

The runtime and checkpoint use `EdgeRockConfig`, `EdgeRockForCausalLM`, and the `edgerock` model type. The installation command copies the matching configuration and model modules from this release into the checkpoint directory. The runtime supplies `runtime/chat_template.jinja` for the text checkpoint; it opens the assistant reasoning segment with `<think>`.

### Portable PyTorch

```bash
python -I run.py demo --model checkpoints/EdgeRock-4B \
  --backend torch --device cpu --prompt 'Compute 17 × 23.' --max-new-tokens 512
```

Use `--backend torch --device cuda` for CUDA without custom extensions. CPU defaults to FP32; supported CUDA devices default to BF16. `--backend auto` selects the optimized path on Hopper when its dependencies are installed and otherwise uses PyTorch. The report's performance results use the optimized Hopper CUDA runtime.

For standard Transformers generation:

```python
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "checkpoints/EdgeRock-4B"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
tokenizer.chat_template = Path("runtime/chat_template.jinja").read_text()
model = AutoModelForCausalLM.from_pretrained(
    path, trust_remote_code=True, dtype=dtype, backend="torch"
).to(device).eval()
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Compute 17 × 23."}],
    tokenize=False, add_generation_prompt=True,
)
inputs = tokenizer(text, return_tensors="pt").to(device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### Optimized Hopper environment

The supplied Dockerfile installs the pinned CUDA dependencies against its NVIDIA PyTorch base image. Build it on a Linux GPU host:

```bash
docker build -t edgerock-runtime .
docker run --rm --gpus all --ipc=host \
  -v "$PWD/checkpoints/EdgeRock-4B:/checkpoint:ro" \
  -v "$PWD/outputs:/outputs" edgerock-runtime \
  demo --model /checkpoint --output /outputs/demo --max-new-tokens 512
```

The CUDA path uses FLA, TileLang, causal-conv1d, FlashAttention, and Triton. See `requirements.txt` and the Dockerfile for the pinned environment. First use of a new shape can trigger compilation.

## Generate and serve

```bash
python -I run.py demo --model checkpoints/EdgeRock-4B \
  --backend cuda --profile fast --batch 1 \
  --prompt 'Compute 17 × 23.' --max-new-tokens 2048

python -I run.py generate --model checkpoints/EdgeRock-4B \
  --backend cuda --profile fast --batch 32 \
  --input prompts.jsonl --output outputs/generation
```

Each line of `prompts.jsonl` is a JSON object, for example:

```json
{"prompt":"Compute 17 × 23.","max_tokens":512}
```

`messages` and preformatted `prompt_text` inputs are also accepted. Output directories contain `responses.jsonl` and `metrics.json`.

Start the lightweight text API:

```bash
python -I run.py serve --model checkpoints/EdgeRock-4B \
  --backend cuda --profile fast --batch 1 --port 8000
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"EdgeRock-4B","messages":[{"role":"user","content":"Compute 17 × 23."}],"temperature":0,"max_tokens":512,"stream":true,"stream_options":{"include_usage":true}}'
```

The server supports `GET /v1/models`, text chat completions, SSE streaming, and token usage. It serializes generation calls; native frameworks provide scheduling for concurrent independent API requests. The batch endpoint at `/` accepts a `messages` array or a `prompts` array.

## Precision profiles and memory accounting

| Profile / Path | Weights / MLP / output head | Local and anchor KV | GDN decode state storage | GDN updates / normalization / gates |
| --- | --- | --- | --- | --- |
| `fast`, `--backend cuda` (all batch sizes: 1 / 32 / 64 / 128 / 256 / 320 / 512) | BF16, unquantized | BF16 | BF16 (`bf16_non_anchor`) | FP32 |
| `reference`, `--backend cuda` | BF16, unquantized | BF16 | BF16 (`bf16_non_anchor`) | FP32 |
| `--backend torch` (CUDA / CPU) | BF16 (CUDA) / FP32 (CPU) | BF16 / FP32 | FP32 | FP32 |
| Native serving adapters (`vllm_edgerock`, `sglang_models`) | BF16, unquantized | BF16 | FP32 (`--mamba-ssm-cache-dtype float32`) | FP32 |

`install_inference()` in `runtime/model/inference_kernels.py` sets `model.config.gdn_recurrent_state_storage = 'bf16_non_anchor'`, storing GDN recurrent state in BF16 across **all** batch sizes in `--backend cuda` (`fast` and `reference`) while keeping recurrent updates, normalization, and gates in FP32 (matching `docs/runtime.md`). Historical report tables that list FP32 at batch size 1 and FP16 at batch size $>1$ reflect an earlier pre-release storage layout; in the released runtime, `bf16_non_anchor` is unified across all CUDA batch sizes, and batch size 512 additionally enables shared packed-weight storage (`b512_share_bf16_weights`, saving 4.95 GiB).

Per-sequence constant $O(1)$ persistent state is reported at four distinct accounting levels (`python -I run.py audit`):
- **72.00 MiB/seq (`75,497,472` B)**: Configured attention KV upper bound across 8 SWA+RMA layers (`W = 1,024` local window + `K = 1,024` committed anchors + `C = 256` pending candidates $= 2,304$ slots/layer).
- **71.97 MiB/seq (`75,464,704` B pure KV / `75,472,888` B with SWA ring mask)**: Actual decode-step attention KV payload (`W - 1 = 1,023` cached local ring slots + `1,024` committed anchors + `256` pending candidates).
- **97.76 MiB/seq (`102,506,680` B)**: Full persistent history per sequence (`71.97 MiB` attention KV payload + `24.00 MiB` GDN recurrent state in BF16 + `1.50 MiB` GDN conv1d state + `0.289 MiB` metadata and counters).
- **Device allocation (`allocated_mib` / `reserved_mib`)**: Total PyTorch CUDA allocator footprint including model weights (`~8.91 GiB`), workspace buffers, and CUDA Graph pools.

The technical report gives EdgeRock-4B AIME 2025 and 2026 pass@1 scores of 77.4% and 84.6%. Its Qwen3.5-4B comparison scores are 80.8% and 87.9%. These are historical results. To report scores for another checkpoint, retain the evaluation protocol, question and attempt identities, generated answers and scoring output. See the [published results and aggregation method](docs/results.md).

## Reproduce fixed-length performance workloads

```bash
# Single request, sustained generation
python -I run.py benchmark --model checkpoints/EdgeRock-4B \
  --profile fast --batch 1 --prefill 131072 --max-new-tokens 131072 \
  --output outputs/b1-128k-128k.json

# Batch size 512, 32K input and 32K output
python -I run.py benchmark --model checkpoints/EdgeRock-4B \
  --profile fast --batch 512 --prefill 32768 --max-new-tokens 32768 \
  --output outputs/b512-32k-32k.json

# Short workload
python -I run.py benchmark --model checkpoints/EdgeRock-4B \
  --profile fast --batch 1 --prefill 4096 --max-new-tokens 2048 \
  --output outputs/b1-4k-2k.json
```

Each invocation includes a separate 256-token warmup. Use three fresh processes per configuration. The benchmark uses synthetic tokens, temperature 1, top-k 20, top-p 0.95, presence penalty 1.5, EOS disabled, and fixed output length. Batch size 1 uses one prompt; larger batches use up to eight continuations per prompt (`--k 8` from batch size 8 onward). `--k 1` requests unique prompts.

The fixed-length single-request benchmark uses the selected output-head/sampling-state fusion. General generation uses the native generator to retain EOS, configurable sampling, streaming, and refill behavior. Both keep the same model precision and history capacity.

`decode_tokens_per_second` excludes prefill and the first token of each response. `end_to_end_output_tokens_per_second` counts all generated output tokens and includes prefill **time**, but never input tokens. Loading, warmup, tokenization, and text decoding are outside these timings. [Complete workload grid and results](docs/runtime.md).

## Native single-request text generation

Use `--batch 1 --prefix-cache` with `demo`, `generate` or `serve` to reuse text prefixes within one Engine. Set `--prefix-cache-max-bytes` to limit resident snapshot tensor bytes and `--prefix-cache-stride` to store intermediate prefixes. Model instances have independent cache namespaces. After an external weight update that bypasses PyTorch version tracking, call `invalidate_model_prefix_cache(model)` before serving the next request.

Use `--speculative-draft-k 3` to enable n-gram proposals. Add `--speculative-measure-baseline` to time an additional ordinary generation with matching sampling settings and initial cache contents. The receipt reports wall time, emitted tokens and a managed tensor memory estimate. CUDA runs also report allocator measurements. On H100 SXM (`2026-12-02` acceptance), `B=1` prefix caching achieved `3/3` multi-turn hits and a `1.26×` HTTP/SSE speedup (`6.104 s -> 4.844 s` on `1,632` prompt tokens), whereas transactional `draft_k=3` n-gram speculation on a short math prompt (`Compute 17 × 23.`) produced **no net speedup** (`9.471 s` vs. `7.142 s` ordinary baseline; `34.04%` acceptance, `1.48` mean emitted tokens, `213.0 MiB` managed workspace, `312.2 MiB` CUDA peak increment, `13.83 GiB` peak allocated). See [docs/runtime.md](docs/runtime.md).

## Native serving frameworks

Use separate environments for vLLM and SGLang and retain each framework's dependencies. The adapters implement fixed-memory state in request slots, on one GPU with tensor-parallel size one. Prefix caching and speculative decoding remain disabled. Use the native Engine for shared SWA writer projections, feedback or block-end admission. The external adapters have their own runtime and state layout.

### vLLM

The adapter has been exercised with vLLM `0.28.1rc1.dev13+g76c0c6530`, PyTorch `2.13.0+cu130`, and Transformers `5.16.1`:

```bash
python -m pip install --no-deps --no-build-isolation -e .
VLLM_PLUGINS=edgerock vllm serve "$PWD/checkpoints/EdgeRock-4B" \
  --trust-remote-code --served-model-name EdgeRock-4B \
  --chat-template "$PWD/runtime/chat_template.jinja" \
  --dtype bfloat16 --max-model-len 16384 \
  --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --gpu-memory-utilization 0.6 --no-enable-prefix-caching \
  --mamba-cache-mode none --mamba-ssm-cache-dtype float32 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}' \
  --additional-config '{"gdn_prefill_backend":"triton"}'
```

The `edgerock` plugin uses BF16 MLP execution and FP32 recurrent state.

> **PyPI `vllm==0.28.0 / 0.29.0` note (`2026-12-02` H100 SXM acceptance):** Upstream `Qwen3_5ForCausalLM` in PyPI `vllm 0.28.0` and `0.29.0` (`PyTorch 2.13.0+cu130`, `Transformers 5.16.1`) exhibits a GDN decode-state corruption regression under `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",...}'` (reproducible even when `EdgeRockMemory` and `EdgeRockDecoderLayer` are removed). When using PyPI `vllm 0.28/0.29`, omit `--compilation-config` and pass `--enforce-eager` instead (verified 100% greedy token parity with native EdgeRock and `BS=1/3/8` slot reuse; standalone `EdgeRockMemory` SM90 CUDA Graph + `PAD_SLOT_ID=-1` passes with `0.0` max diff).

### SGLang

The adapter has been exercised with SGLang `0.5.20`, PyTorch `2.13.0+cu130`, and Transformers `5.12.1`:

```bash
python -m pip install --no-deps --no-build-isolation -e .
SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models python -m sglang.launch_server \
  --model-path "$PWD/checkpoints/EdgeRock-4B" --trust-remote-code --served-model-name EdgeRock-4B \
  --chat-template "$PWD/runtime/chat_template.jinja" \
  --dtype bfloat16 --context-length 16384 --chunked-prefill-size 4096 \
  --max-running-requests 4 --max-mamba-cache-size 4 \
  --max-total-tokens 65536 --mem-fraction-static 0.6 \
  --disable-radix-cache --disable-prefill-cuda-graph \
  --cuda-graph-bs-decode 1 2 4 \
  --attention-backend fa3 --page-size 1 \
  --linear-attn-prefill-backend triton --linear-attn-decode-backend triton \
  --mamba-ssm-dtype float32
```

Set request and Mamba-slot capacities together: anchor-state allocation follows Mamba-slot capacity. These framework paths have been exercised with complete EOS-terminated answers, concurrent requests, and slot reuse. The report's long-generation measurements come from the specialized runtime above.

> **CUDA 12.8 host note (`2026-12-02` H100 SXM acceptance):** Installing SGLang `0.5.20` on CUDA 12.8 hosts may require `--prerelease=allow` and `setuptools wheel`; when launching `sglang.launch_server`, set `SGLANG_ENABLE_JIT_DEEPGEMM=0` (skips FP8-only DeepGEMM JIT requiring NVCC `>= 12.9`). With `--cuda-graph-bs-decode 1 2 4` and `--attention-backend fa3`, `BS=1`, `BS=3 -> 4` padded CUDA Graph, and `8`-way slot reuse all match native EdgeRock greedy token outputs.

## Evaluation

Download evaluation inputs and the visual frontend into the checkpoint directory, then install the evaluation dependencies:

```bash
hf download rockmatrix-ai/EdgeRock --local-dir checkpoints/EdgeRock-4B \
  --include 'evaluation_data/*' 'vision/*'
python -m pip install -e '.[evaluation]'

python -I run.py evaluate --model checkpoints/EdgeRock-4B \
  --suite text --gpus 0,1,2,3,4,5,6,7 --batch 320 --output outputs/text
python -I run.py evaluate --model checkpoints/EdgeRock-4B \
  --suite vision --gpus 0,1,2,3,4,5,6,7 --output outputs/vision
python -I run.py evaluate --model checkpoints/EdgeRock-4B \
  --suite memory --gpus 0,1,2,3,4,5,6,7 --output outputs/memory
python -I run.py status --output outputs/text
python -I run.py score --model checkpoints/EdgeRock-4B --output outputs/text
```

> **Vision dependency & CPU worker sizing:** `--suite vision` requires `torchvision` matching your installed PyTorch build (e.g., `torchvision==0.23.0+cu128` installed with `--no-deps` on `PyTorch 2.8.0+cu128`) because `Qwen3VLVideoProcessor` imports `torchvision` inside `AutoProcessor.from_pretrained`. On lower-core hosts (such as 16 vCPU machines), pass `--cpu-workers 8` or `--cpu-workers 16`: DuckDB threads, scoring pool workers, and external verifier pools (`verifier_worker_counts`) scale down automatically (and verifier pools are skipped for `vision` and `memory`).

The synthetic text stress suite runs through the evaluation worker and scorer. For example:

```bash
python -I run.py evaluate --suite stress --model checkpoints/EdgeRock-4B \
  --backend torch --device cpu --batch 1 --limit-per-source 2 --cpu-workers 1 \
  --sources semantic_paraphrase --seq-len 256 --max-new-tokens 8 --output outputs/stress-smoke
```

Use `--stress-input` to evaluate a generated JSONL file. The generator provides separate controls for facts, updates, distractors, task switches and patch descriptions. Formal evaluation records the actual prompt token count including the chat template. It retains the full question when it exceeds the requested length. Task switching uses one text prompt, and the multimodal competition track uses textual patch descriptions. The abstention track includes answerable controls with the same context identity.

Use a fresh output directory for each evaluation. `--generate-only` stops after response generation; `score` runs CPU verification on existing fragments. `--sources` selects benchmarks, and `--k` overrides the automatic repetition count. The report's text settings are temperature 0.6, top-p 0.95, top-k 20, presence penalty 0, seed 20260923, and a 131,072-token response cap. Automatic repetition is 64 responses for sources below 100 questions, 16 for 100–10,000, and one above 10,000. Visual and memory diagnostics use reference arithmetic.

Final-answer extraction is independent of the reference answer. Code is checked by executable tests; IFEval and IFBench use strict instruction verification. DROP contributes F1 to the aggregate, and subject/subtask macro-averages are preserved where prescribed. [Results and metric definitions](docs/results.md) and Appendix A of the report give the complete protocol.

`STATUS.json` tracks attempts; `GENERATION_COMPLETE.json` records persisted generation counts; `RESULTS.json` contains scores, denominators, and sampling settings after verification. A partial run is marked `INCOMPLETE`.
