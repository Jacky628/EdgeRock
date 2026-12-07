# GEMINI.md

This file provides guidance to Antigravity and Gemini coding agents when working with code in this repository.

## Project Overview

**EdgeRock (`edgerock-runtime`)** is the inference, serving, diagnostics, evaluation, and audit runtime for **EdgeRock-4B**, a 32-layer Qwen3.5-4B hybrid multimodal reasoning model with constant $O(1)$ history (`97.76 MiB/seq` total; `72.00 MiB` configured / `71.97 MiB` decode KV): 24 Gated DeltaNet (GDN) layers + 8 full-attention layers at `[3, 7, 11, 15, 19, 23, 27, 31]`. Each full-attention layer pairs a 1,024-token SWA ring with `IndependentGQAMemory` (`372,310,272` RMA params: 1,024 anchors + 256 pending slots per KV group, `num_key_value_heads=4`, `head_dim=256`).

Requires Python $\ge 3.10$, PyTorch $\ge 2.6$, and `./wheels/transformers-5.7.0.dev0-py3-none-any.whl`. Backends: portable `--backend torch` (CPU FP32 / CUDA BF16) and Hopper `--backend cuda` (SM90 BF16, FLA `0.5.1`, TileLang `0.1.9`, `causal-conv1d`, FlashAttention-2, Triton, CUDA Graphs). Weight quantization and CPU offload are disabled; `--prefix-cache` and `--speculative-draft-k` are opt-in at `--batch 1` on native `Engine` only (off in vLLM/SGLang).

## Commands

### Setup & Install

```bash
python -m venv .venv && source .venv/bin/activate
# Install platform PyTorch >= 2.6 first:
python -m pip install ./wheels/transformers-5.7.0.dev0-py3-none-any.whl -e .
python -m pip install -e '.[evaluation]' # DuckDB, PyArrow, SciPy, SymPy, verifiers
python -m pip install -e '.[cuda]'       # Hopper SM90 kernels
docker build -t edgerock-runtime .       # nvcr.io/nvidia/pytorch:26.03-py3
cp config.json configuration_edgerock.py modeling_edgerock.py checkpoints/EdgeRock-4B/
```

### Tests (`pytest`)

The 146-test CPU suite needs `pytest`, `triton`, and `.[evaluation]` (no checkpoint/GPU):

```bash
PYTHONPATH=.:runtime pytest -q                                     # full suite
PYTHONPATH=.:runtime pytest tests/test_paper_revision.py -q        # single file
PYTHONPATH=.:runtime pytest tests/test_paper_revision.py::test_topk_and_threshold -q # single test
```

### CLI & Reproducibility

No linter/formatter/typechecker; keep 4-space style. Run `python -I run.py <subcommand>` (`edgerock`). Subcommands: `demo`, `generate`, `serve`, `benchmark`, `evaluate`, `score`, `status`, `audit`, `train-demo`, `stress-gen`.

```bash
python -I run.py demo --model checkpoints/EdgeRock-4B --backend torch --device cpu --prompt 'Compute 17 × 23.' --max-new-tokens 512
python -I run.py audit --model . --batch 1 --output outputs/audit.json
python -I run.py train-demo --steps 12 --seed 20260923 --output outputs/train-demo.json
python -I run.py stress-gen --samples-per-track 2 --seq-len 64 --output outputs/stress.jsonl
python -I run.py evaluate --suite stress --model checkpoints/EdgeRock-4B --backend torch --device cpu --batch 1 --limit-per-source 2 --cpu-workers 1 --output outputs/stress-smoke
python3 revision/edgerock_recheck.py .
SOURCE_DATE_EPOCH=1796601600 python3 docs/paper/make_figures.py
(cd docs/paper && sha256sum -c ../../revision/source.sha256)
```

Key flags:
- `benchmark`: `--workload-mode` (`fixed_shared`, `unique_prompts`, `natural_stop`, `mixed_length`); `--k` defaults to largest divisor of `--batch` $\le 8$ for `fixed_shared`, else `1`, and must divide `--batch`.
- `evaluate`: suites `text`, `memory`, `vision`, `stress`; `--suite vision` needs matching `torchvision`. Pass `--cpu-workers 8`/`16` on lower-core hosts; `--suite text --cpu-workers 1` scores in-process (no `BaseManager`).
- vLLM (`VLLM_PLUGINS=edgerock`): on PyPI `0.28.0/0.29.0`, omit `--compilation-config` and pass `--enforce-eager` (upstream GDN `FULL_DECODE_ONLY` bug).
- SGLang (`SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models`): `--max-running-requests` == `--max-mamba-cache-size`; on CUDA 12.8 set `SGLANG_ENABLE_JIT_DEEPGEMM=0` (needs NVCC $\ge 12.9$).

## Architecture & Key Invariants

### Import Roots & `sys.path`
- `run.py` sets `sys.dont_write_bytecode=True`, pops `PYTHONPATH`, and prepends `.` and `./runtime` (`conftest.py` adds both for `pytest`).
- `runtime/` modules import siblings as top-level packages (`inference`, `model.*`, `serving.*`, `training.*`, `diagnostics.*`, `evaluation.*`); `modeling_edgerock.py` loads `model.<name>` via `_cuda_module()`. External scripts must add `.` and `./runtime`.

### Module Boundaries
- **Model & config** (`configuration_edgerock.py`, `modeling_edgerock.py`, `config.json`): `EdgeRockConfig` (`model_type="edgerock"`) subclasses `Qwen3_5TextConfig` (SGLang's under `SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models`), merges `DEFAULT_INDEPENDENT_MEMORY`, and exposes `get_layer_memory_spec()` / `has_experimental_memory_features()`. `modeling_edgerock.py` defines `EdgeRockModel`, `EdgeRockForCausalLM`, `IndependentGQAMemory`, `IndependentMemoryState`, `select_topk`/`merge_topk`, SWA rings, and GDN layers.
- **Runtime, serving & vision** (`runtime/inference.py`, `runtime/serving/`, `runtime/vision.py`, `runtime/benchmark_workloads.py`): `Engine` picks `cuda` under `--backend auto` only on SM90 with `fla`, `flash_attn`, `causal_conv1d`, `tilelang` (else `torch`). `Stream` manages left-padded batching, refill, streaming, and repetition stop. `serving/prefix_cache.py` (`PrefixSnapshotCache`; call `invalidate_model_prefix_cache(model)` after external weight writes) and `serving/speculative.py` (`TransactionalSpeculativeDecoder`, `NGramPromptLookupProposer`) require `batch=1`. `vision.py` pairs `EdgeRockForCausalLM` + `Qwen3_5VisionModel` (`<model>/vision/model.safetensors`, 4D MRoPE).
- **CUDA kernels** (`runtime/model/`, `runtime/optimizations/`): `independent_memory.py` has Triton RMA kernels (indexed prefill, split-K decode with null slot, top-$k$ admission every 256 evictions). `inference_kernels.py:install_inference()` installs fused norms/projections, counter PRNG, ring SWA decode (`EFFICIENT_ATTENTION`), and `cuda_graph_generate_top20_dynamic_refill`.
- **Training & diagnostics** (`runtime/training/`, `runtime/diagnostics/`): `training/` has `compute_posthoc_utility`, `pairwise_admission_ranking_loss`, `stages.py`, `ablations.py` (ledger/sidecars), `minimal_case.py` (`revision/run_paired_scorer.py`). `diagnostics/` has `MemoryDiagnosticsRecorder`, `apply_memory_interventions` (`force_retain_positions`, `mask_source_positions`, `ablate_layers`), and 5-pass `run_variable_binding_attribution` (7-way with `insufficient_evidence`).
- **Evaluation & paper** (`runtime/evaluate.py`, `runtime/evaluation/`, `runtime/scoring/`, `docs/paper/`, `revision/`): `evaluate.py` builds `tasks.duckdb` from `<model>/evaluation_data/` or `stress_suite.py` and spawns `_worker` processes. `score()` sizes verifiers via `verifier_worker_counts(suite, cpu_workers)` (`32/16/8` at `>=56`, scaled below, `0` for `vision`/`memory`) and computes cluster CIs (`statistics.py`, `estimable=False` on singleton strata or incomplete pairs).

### Non-Obvious Gotchas & Invariants
1. **GDN state (`bf16_non_anchor`) & ledger**: `install_inference()` stores GDN state in BF16 at all CUDA batches with FP32 updates (`b1_bf16_selected.install()` asserts this; `batch>=512` adds `b512_share_bf16_weights`, saving `4.95 GiB`). Keep the 4 per-seq figures distinct (`72.00 MiB` configured KV, `71.97 MiB` decode KV, `97.76 MiB` persistent history, vs. CUDA allocator)—`test_p0_diagnostics_and_docs.py` checks `USAGE.md`; never mix pre-release `FP32@B1`/`FP16@B>1` tables with current numbers.
2. **Specialized benchmark vs. generation**: `benchmark` uses `benchmark_generate` (`Engine` installs `b1_bf16_selected`) only when `backend=="cuda"`, `num_hidden_layers==32`, `prefix_cache`/`speculative_draft_k` off, `workload_mode` in `fixed_shared`/`unique_prompts`, and `has_experimental_memory_features()` is `False`. At `batch=1` (`fast`), `b1_bf16_output_fusion` is fixed-length only (`temperature=1.0`, `top_k=20`, `top_p=0.95`, no EOS/streaming/refill); `generate()`/`run_stream()` use `cuda_graph_generate_top20_dynamic_refill` or `run_torch_stream`.
3. **Assistant `<think>` prefix**: `chat_template.jinja` and `prompt_text()` end with `<|im_start|>assistant\n<think>\n`, so `response_ids` begin inside `<think>`. `think_protocol_status()` fails with `redundant_think_open` if `<think>` recurs, requiring one `</think>` + non-empty answer before EOS (`248044`/`248046`).
4. **Scorer gradient & utility offset**: Discrete top-$K$ passes zero LM gradient to the scorer (`grad=None` without `pairwise_admission_ranking_loss`). Non-`-100` `labels[q]` supervises utility at `q` (`window <= q - src < window + horizon_blocks * max_commit_chunk`), while shifted LM loss predicts `labels[q]` from `q - 1`.
5. **vLLM & SGLang adapters** (`vllm_edgerock.py`, `sglang_models/edgerock.py`): Set `config.model_type='qwen3_5_text'` during init, patch `fixed_memory_swa_layers` with `EdgeRockDecoderLayer` + `EdgeRockMemory`, enforce TP=1 (no prefix/radix cache or speculation), and reject heterogeneous windows, `shared_swa_kv`, `admission_timing="block_end"`, `feedback_enabled`, `quota_recent_slots>0`, `age_decay_lambda!=0`, or non-`"learned"` admission in `validate_serving_layer_specs()`.
6. **Hash-locked files & README**: Do not edit `runtime/optimizations/*.py` (`SOURCE.json`) or `runtime/model/inference_kernels.py` without updating `revision/release-hashes.txt`. Editing `docs/paper/*.tex`, `audit_paper.sty`, or `figures/*.pdf` breaks `revision/source.sha256`; `edgerock_recheck.py` parses `#### EdgeRock-4B vs Qwen3.5-4B: all 29 benchmarks` in `README.md`.
7. **Runpod GPU Pod watchdog**: On MCP `create-pod`/`pod-action` `start`, run `python3 docs/superpowers/scripts/runpod/pod_watchdog.py start --pod-id <POD_ID>` (defaults: `--idle-minutes 20 --max-hours 30.0 --max-usd 150.0`) and print emergency stop commands. Pass `--pod-id <POD_ID>` to `pod_runner.py` (`run-step`, `push-tar`, `pull-dir`), run `stop-now` before pauses, and `disarm` after `delete-pod` (`docs/superpowers/scripts/runpod/README.md`).
