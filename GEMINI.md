# GEMINI.md

Guidance for Antigravity and Gemini coding agents working in this repository. Setup, install, and demo commands live in [AGENTS.md](AGENTS.md); full run, serve, and evaluation commands live in [USAGE.md](USAGE.md). Do not duplicate them here.

## Project Overview

**EdgeRock (`edgerock-runtime`)** is the inference, serving, and evaluation runtime for **EdgeRock-4B**, a multimodal reasoning model with constant-size $O(1)$ persistent history (97.76 MiB/seq total; 72 MiB attention KV).

- 32-layer Qwen3.5-4B backbone: 24 Gated DeltaNet (GDN) layers plus 8 full-attention layers at `[3, 7, 11, 15, 19, 23, 27, 31]`.
- Each full-attention layer pairs a 1,024-token SWA ring buffer with an independent Rock Memory Anchor module (`IndependentGQAMemory`): 1,024 committed KV anchors per KV group (`num_key_value_heads=4`, `head_dim=256`) and a 256-token pending buffer (`max_commit_chunk=256`).
- Requires Python $\ge 3.10$, PyTorch $\ge 2.6$, and `./wheels/transformers-5.7.0.dev0-py3-none-any.whl`.
- Backends: portable `--backend torch` (CPU FP32 / CUDA BF16) and Hopper `--backend cuda` (SM90, FLA, TileLang, `causal-conv1d`, FlashAttention-2, Triton, CUDA Graphs).
- Disabled: weight quantization and CPU history offload. Prefix caching and transactional $n$-gram speculative decoding are off by default (opt-in at `--batch 1` on the native `Engine`; always off in vLLM/SGLang).

## Commands

Always invoke the CLI as `python -I run.py <subcommand>` (it strips `PYTHONPATH`). Subcommands: `demo`, `generate`, `serve`, `benchmark`, `evaluate`, `status`, `score`, `audit`, `train-demo`, `stress-gen`.

Direct `pytest` runs must pass `PYTHONPATH=.:runtime`:

```bash
PYTHONPATH=.:runtime pytest -q                                    # full suite
PYTHONPATH=.:runtime pytest tests/test_runpod_watchdog.py -q      # single file
```

Notes that are easy to miss:
- `benchmark`: `--k` defaults to `min(8, batch)` and must divide `--batch`.
- `evaluate --suite vision` needs a `torchvision` matching the installed PyTorch; on lower-core hosts pass `--cpu-workers 8` or `16`.
- vLLM on PyPI `0.28.0/0.29.0`: omit `--compilation-config` and use `--enforce-eager` (upstream GDN `FULL_DECODE_ONLY` bug).
- SGLang on CUDA 12.8 hosts: set `SGLANG_ENABLE_JIT_DEEPGEMM=0` (the FP8 DeepGEMM JIT needs NVCC $\ge$ 12.9). Launch with `SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models`.
- vLLM is loaded as a plugin: `VLLM_PLUGINS=edgerock` (`vllm_edgerock:register`).

## Architecture & Key Invariants

### Import Roots & `sys.path`
- `run.py` sets `sys.dont_write_bytecode = True`, pops `PYTHONPATH`, and prepends `<repo_root>` and `<repo_root>/runtime` to `sys.path`.
- Modules in `runtime/` import siblings as top-level modules (`from inference import Engine`, `from model.fixed_memory import load_model`). `modeling_edgerock.py` loads `model.<name>` via `_cuda_module()`. Scripts and tests outside `run.py` must put both `.` and `./runtime` on `sys.path`.

### Module Boundaries
- **Model definitions** (`configuration_edgerock.py`, `modeling_edgerock.py`, `config.json`): `EdgeRockConfig` subclasses `Qwen3_5TextConfig` (`model_type = "edgerock"`). `modeling_edgerock.py` defines `EdgeRockModel`, `EdgeRockForCausalLM`, `IndependentGQAMemory`, `IndependentMemoryState`, SWA ring caches, and GDN layers.
- **Runtime & vision** (`runtime/inference.py`, `runtime/vision.py`):
  - `Engine` resolves `--backend auto` to `cuda` only on NVIDIA SM90 when `fla`, `flash_attn`, `causal_conv1d`, and `tilelang` are all installed; otherwise `torch`.
  - `Stream` handles left-padded batching, async refill, streaming, and repetition stopping.
  - `vision.py` pairs `EdgeRockForCausalLM` with `Qwen3_5VisionModel` (`<model>/vision/model.safetensors`) using 4D position IDs.
- **CUDA kernels** (`runtime/model/`, `runtime/optimizations/`):
  - `independent_memory.py` holds the Triton RMA kernels (indexed prefill, split-K decode reads, top-$k$ admission every 256 evicted SWA tokens).
  - `inference_kernels.py:install_inference()` installs the fused norms/projections, counter PRNG, physical-ring SWA decode (`EFFICIENT_ATTENTION` with zero-stride KV views), and `cuda_graph_generate_top20_dynamic_refill`.
  - `runtime/optimizations/*.py` are frozen Hopper `fast` patches whose hashes are tracked in `SOURCE.json`. Do not edit them.
- **Evaluation** (`runtime/evaluate.py`, `runtime/evaluation/`, `runtime/scoring/`): `evaluate.py` builds a DuckDB queue from `<model>/evaluation_data/` and spawns per-GPU `_worker` processes. `score()` forks verifier pools sized by `verifier_worker_counts(suite, cpu_workers)`: `32/16/8` when `cpu_workers >= 56`, scaled down below that, and skipped for `vision`/`memory`.

### Non-Obvious Gotchas & Invariants
1. **GDN state storage (`bf16_non_anchor`)**: `install_inference()` stores GDN recurrent state in BF16 at all batch sizes in `--backend cuda`, with FP32 updates. `b1_bf16_selected.install()` asserts this. Historical report tables keep the pre-release FP32@B1 / FP16@B>1 figures; do not mix them with current numbers.
2. **B1 fast benchmark vs. general generation**: with `backend=cuda`, `profile=fast`, `batch=1`, `engine.benchmark_generate` uses `b1_bf16_output_fusion.generation_function()`, restricted to fixed-length runs (`temperature=1.0`, `top_k=20`, `top_p=0.95`, no EOS, no streaming/refill). `Engine.generate()` and `Engine.run_stream()` use `cuda_graph_generate_top20_dynamic_refill` (or `run_torch_stream`).
3. **Assistant `<think>` prefix**: `runtime/chat_template.jinja` and `inference.prompt_text()` end prompts with `<|im_start|>assistant\n<think>\n`, so generated `response_ids` start inside `<think>`. `think_protocol_status()` fails with `redundant_think_open` if `<think>` is generated, and requires one `</think>` plus a non-empty answer before EOS (`248044` / `248046`).
4. **vLLM & SGLang adapters** (`vllm_edgerock.py`, `sglang_models/edgerock.py`): set `config.model_type = 'qwen3_5_text'` during backbone init and patch `config.fixed_memory_swa_layers` with `EdgeRockDecoderLayer` + `EdgeRockMemory`. TP=1, no prefix/radix caching, no speculative decoding. In SGLang, `--max-running-requests` must equal `--max-mamba-cache-size`.
5. **Runpod GPU Pod watchdog**: whenever creating or starting a Runpod GPU Pod via MCP (`create-pod` / `pod-action` `start`), immediately run `python3 docs/superpowers/scripts/runpod/pod_watchdog.py start --pod-id <POD_ID>` (defaults: `--idle-minutes 20 --max-hours 30.0 --max-usd 150.0`) and print the emergency stop commands for the user. Pass `--pod-id <POD_ID>` to `pod_runner.py` (`run-step`, `push-tar`, `pull-dir`) so heartbeats stay fresh. Run `pod_watchdog.py stop-now --pod-id <POD_ID>` before long debugging pauses, and `pod_watchdog.py disarm --pod-id <POD_ID>` after `delete-pod`. See `docs/superpowers/scripts/runpod/README.md`.
