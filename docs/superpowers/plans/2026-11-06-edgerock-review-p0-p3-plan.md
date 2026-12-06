# EdgeRock P0–P3 Review Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the complete P0, P1, P2, and P3 code deliverables required by `edgerock-report-zh-review-synthesized.md` while maintaining 100% backward compatibility with the default `EdgeRock-4B` checkpoint and frozen Hopper optimization hashes.

**Architecture:** Extend `EdgeRockConfig` (`configuration_edgerock.py`) and `IndependentGQAMemory` / `EdgeRockModel` (`modeling_edgerock.py`, `runtime/model/independent_memory.py`) with opt-in switches for training gradients, controlled ablations, diagnostic hooks, capacity-aware null entries, quota/feedback/block-end admission, heterogeneous per-layer KV budgets, and conditional two-hop reads. Add dedicated runtime packages under `runtime/training/`, `runtime/diagnostics/`, `runtime/evaluation/`, and `runtime/serving/` (hybrid prefix snapshot cache and transactional speculative decoding) and expose `train-demo`, `audit`, `stress-gen`, and extended `benchmark` modes in `run.py`.

**Tech Stack:** Python >= 3.10, PyTorch >= 2.5/2.6, bundled `transformers==5.7.0.dev0` (`transformers.models.qwen3_5`), Triton (`runtime/model/independent_memory.py`), `pytest`.

**Spec:** `docs/superpowers/specs/2026-11-06-edgerock-review-p0-p3-design.md`

## Global Constraints

- Default `config.json` behavior, parameter names, parameter counts (372,310,272 across 8 RMA layers), and `IndependentMemoryState` dataclass fields (exact 9 fields) MUST remain unchanged.
- Do NOT modify any file under `runtime/optimizations/*.py`; `runtime/optimizations/SOURCE.json` SHA-256 hashes MUST remain intact.
- Preserve exact `inspect.getsource` substring anchors in `Qwen3_5FixedMemoryDecoderLayer.forward`, `Qwen3_5FixedMemoryTextModel.forward`, and `Qwen3_5FixedWindowAttention.forward`.
- `run.py` strips `PYTHONPATH` and prepends `<repo_root>` and `<repo_root>/runtime`; all tests run with `PYTHONPATH=.:runtime pytest -q`.
- Optional CUDA dependencies (`fla`, `flash_attn`, `causal_conv1d`, `tilelang`) are imported lazily so `--backend torch` runs on CPU FP32 and CUDA BF16 without error.

## Review Focus

1. **Left-padded sequences (`attention_mask` with leading zeros) across P1/P2/P3:** `IndependentGQAMemory._sequence` sorts valid tokens via `order = valid.long().argsort(...)` and unsorts at the end; two-hop read, capacity-aware null logit, quota selection, and diagnostic recorders must respect `order` and `valid` masking without off-by-one corruption. (Tested in Tasks 3, 4, 6.)
2. **Exact commit boundary ($t \bmod C = 0$) in prefix snapshot & speculative rollback:** Restoring a snapshot at $t = C$ where `count == 0` and `pending_omitted == True` must zero-fill pending tensors and `-inf`-fill `pending_scores` so token $t+1$ starts a clean block rather than leaking stale pending scores into the next commit at $2C$. (Tested in Task 6.)
3. **Speculative verification crossing $t = C$ with partial rejection:** When draft tokens $[C-1, C, C+1, C+2]$ cross a block commit boundary at $C$ and token $C+1$ is rejected, token $C+1$'s target verification distribution must still see the committed bank $\mathcal{M}_1$ updated at $C$, and rollback + replay must leave the bank in $\mathcal{M}_1$ (if $C$ was accepted) or $\mathcal{M}_0$ with `count = C-1` (if $C$ was rejected). (Tested in Task 6.)
4. **Capacity-aware null logit on empty bank ($n_g = 0$) vs. full bank ($n_g = K$):** $\log(0)$ must never produce `NaN` in Torch or Triton when `positions < 0` for all slots ($n_g = 0$); empty bank must return exact `0.0`. (Tested in Task 4.)
5. **Cross-layer fusion `inspect.getsource` compatibility:** Editing `modeling_edgerock.py` must not alter the exact string literals matched by `b1_bf16_crosslayer.py` and `b1_bf16_swa_prepare.py`. (Tested in Task 1.)

---

### Task 1: P0 Configuration Extensions, Architecture/State Ledger, and Controlled Ablations

**Files:**
- Modify: `configuration_edgerock.py`
- Modify: `modeling_edgerock.py`
- Create: `runtime/training/__init__.py`
- Create: `runtime/training/ablations.py`
- Test: `tests/test_p0_training_and_ablations.py`

**Interfaces:**
- Produces:
  - `configuration_edgerock.DEFAULT_INDEPENDENT_MEMORY: dict[str, Any]`
  - `configuration_edgerock.LayerMemorySpec(window: int, capacity: int, max_commit_chunk: int, enabled: bool, two_hop: bool)`
  - `EdgeRockConfig.get_memory_settings() -> dict[str, Any]`
  - `EdgeRockConfig.get_layer_memory_spec(layer_idx: int) -> LayerMemorySpec`
  - `EdgeRockConfig.has_experimental_memory_features() -> bool`
  - `runtime.training.ablations.audit_architecture_and_state(config: EdgeRockConfig, batch_size: int = 1) -> dict[str, Any]`
  - `runtime.training.ablations.build_ablation_config(base_config: EdgeRockConfig, variant: str, **overrides) -> EdgeRockConfig`
  - `runtime.training.ablations.build_ablation_model(base_config: EdgeRockConfig, variant: str, **overrides) -> EdgeRockForCausalLM`
  - `runtime.training.ablations.convert_qwen35_to_edgerock(source_model_or_state_dict: Any, target_config: EdgeRockConfig) -> EdgeRockForCausalLM`

- [x] **Step 1: Write failing tests in `tests/test_p0_training_and_ablations.py` for parameter/memory ledgers, `SOURCE.json` & `inspect.getsource` anchors, and ablation variants (`edgerock_full`, `source_full_attention`, `gdn_swa_no_rma`, `gdn_swa_param_matched`, `writer_mode`, `admission_policy`)**
- [x] **Step 2: Run `PYTHONPATH=.:runtime pytest tests/test_p0_training_and_ablations.py -q` and verify RED failure**
- [x] **Step 3: Implement `EdgeRockConfig` extensions in `configuration_edgerock.py`, ablation/writer/policy support in `modeling_edgerock.py`, and ledger/ablation/converter functions in `runtime/training/ablations.py`**
- [x] **Step 4: Run `PYTHONPATH=.:runtime pytest tests/test_p0_training_and_ablations.py -q` and verify GREEN pass**

---

### Task 2: P0 Admission Scorer Training Loop, Post-Hoc Utility Losses, and Four-Stage Recipes

**Files:**
- Modify: `modeling_edgerock.py`
- Create: `runtime/training/losses.py`
- Create: `runtime/training/stages.py`
- Create: `runtime/training/minimal_case.py`
- Modify: `tests/test_p0_training_and_ablations.py`

**Interfaces:**
- Consumes: `EdgeRockConfig`, `EdgeRockForCausalLM` from Task 1
- Produces:
  - `IndependentGQAMemory._last_raw_scores: Tensor | None`
  - `runtime.training.losses.compute_posthoc_utility(model, input_ids, attention_mask=None, window=None, future_horizon=None, proxy_mode="value_weighted_attention") -> dict[int, Tensor]`
  - `runtime.training.losses.pairwise_admission_ranking_loss(raw_scores: Tensor, utility_targets: Tensor, valid_mask: Tensor | None = None, temperature: float = 1.0, margin_eps: float = 1e-6) -> Tensor`
  - `runtime.training.losses.edgerock_training_loss(student_model, input_ids, labels=None, attention_mask=None, teacher_model=None, teacher_logits=None, utility_targets=None, lambda_rank=1.0, lambda_distill=0.0, rank_temperature=1.0) -> dict[str, Tensor]`
  - `runtime.training.stages.STAGE_RECIPES: dict[str, StageRecipe]`
  - `runtime.training.stages.configure_stage_trainable_params(model: nn.Module, stage: str) -> dict[str, Any]`
  - `runtime.training.stages.StageTrainer`
  - `runtime.training.minimal_case.run_minimal_scorer_repro(steps: int = 25, seed: int = 42, device: str = "cpu") -> dict[str, Any]`

- [x] **Step 1: Add failing tests in `tests/test_p0_training_and_ablations.py` verifying zero scorer gradient under pure LM loss, non-zero gradient + improved held-out pairwise ranking under `pairwise_admission_ranking_loss`, 4-stage parameter freeze masks, and `run_minimal_scorer_repro`**
- [x] **Step 2: Run `PYTHONPATH=.:runtime pytest tests/test_p0_training_and_ablations.py -q` and verify RED failure**
- [x] **Step 3: Implement raw score capture & autograd-safe memory path in `modeling_edgerock.py`, plus `losses.py`, `stages.py`, and `minimal_case.py`**
- [x] **Step 4: Run `PYTHONPATH=.:runtime pytest tests/test_p0_training_and_ablations.py -q` and verify GREEN pass**

---

### Task 3: P0 Variable-Binding Time-Series Diagnostics, Causal Interventions, and Release Documentation/Benchmark Alignment

**Files:**
- Modify: `modeling_edgerock.py`
- Create: `runtime/diagnostics/__init__.py`
- Create: `runtime/diagnostics/recorder.py`
- Create: `runtime/diagnostics/interventions.py`
- Create: `runtime/diagnostics/variable_binding.py`
- Create: `runtime/benchmark_workloads.py`
- Modify: `USAGE.md`
- Test: `tests/test_p0_diagnostics_and_docs.py`

**Interfaces:**
- Consumes: `IndependentGQAMemory`, `EdgeRockForCausalLM`
- Produces:
  - `runtime.diagnostics.recorder.MemoryDiagnosticRecorder`
  - `runtime.diagnostics.interventions.MemoryInterventionSpec`
  - `runtime.diagnostics.interventions.apply_memory_intervention(model, spec: MemoryInterventionSpec)`
  - `runtime.diagnostics.variable_binding.diagnose_variable_binding_case(model, input_ids, evidence_spans, query_positions, ...)`
  - `runtime.benchmark_workloads.build_benchmark_inputs(batch, prefill, vocab_size, k=1, workload_mode="fixed_shared", seed=20260827, device="cpu")`

- [x] **Step 1: Write failing tests in `tests/test_p0_diagnostics_and_docs.py` for commit-boundary threshold monotonicity ($\tau_{b+1,g} \ge \tau_{b,g}$), full-bank zero-logit null weight $1/(K+1)$, evidence lifecycle tracking, oracle/mask/ablate causal interventions, left-padded sequence diagnostics, and `USAGE.md` / `benchmark_workloads` alignment**
- [x] **Step 2: Run `PYTHONPATH=.:runtime pytest tests/test_p0_diagnostics_and_docs.py -q` and verify RED failure**
- [x] **Step 3: Implement diagnostic hooks in `modeling_edgerock.py`, `runtime/diagnostics/*`, `runtime/benchmark_workloads.py`, and update `USAGE.md`**
- [x] **Step 4: Run `PYTHONPATH=.:runtime pytest tests/test_p0_diagnostics_and_docs.py -q` and verify GREEN pass**

---

### Task 4: P1 Memory Mechanism Ablations (Capacity-Aware Null Logit, Static Quota, Feedback/Age Eviction, Block-End Admission, Per-Layer Heterogeneous Capacities)

**Files:**
- Modify: `modeling_edgerock.py`
- Modify: `runtime/model/independent_memory.py`
- Modify: `vllm_edgerock.py`
- Modify: `sglang_models/edgerock.py`
- Modify: `runtime/inference.py`
- Test: `tests/test_p1_memory_mechanisms.py`

**Interfaces:**
- Consumes: `LayerMemorySpec` from Task 1
- Produces:
  - `modeling_edgerock.select_quota_topk(bank, candidates, capacity, recent_quota, recent_min_position)`
  - `modeling_edgerock.make_capacity_schedule(preset: str, config: EdgeRockConfig) -> dict[int, dict[str, int]]`
  - Capacity-aware null logit ($\ell_{0,h} = \log n_g + b_h$) in Torch (`modeling_edgerock.py`) and Triton (`runtime/model/independent_memory.py`)
  - Quota, `age_decay_lambda`, `feedback_enabled`, `admission_timing="block_end"`, and heterogeneous `(W_l, K_l, C_l)` in `IndependentGQAMemory`, `FixedMemoryHybridDynamicCache`, `vllm_edgerock.py`, and `sglang_models/edgerock.py`

- [x] **Step 1: Write failing tests in `tests/test_p1_memory_mechanisms.py` for capacity-aware null entry ($n=0$ returns 0; all-zero logits yield null weight $\sigma(b_h)$ invariant to $n \in [1, K]$), static quota deduplication & backfill, `age_decay_lambda` scan equivalence, feedback rescoring, `block_end` contextual admission, and per-layer heterogeneous $(W_l, K_l, C_l)$ budget conservation + vLLM/SGLang shape checks**
- [x] **Step 2: Run `PYTHONPATH=.:runtime pytest tests/test_p1_memory_mechanisms.py -q` and verify RED failure**
- [x] **Step 3: Implement P1 memory mechanisms in `modeling_edgerock.py`, `runtime/model/independent_memory.py`, `vllm_edgerock.py`, `sglang_models/edgerock.py`, and `runtime/inference.py`**
- [x] **Step 4: Run `PYTHONPATH=.:runtime pytest tests/test_p1_memory_mechanisms.py -q` and verify GREEN pass**

---

### Task 5: P1 Multi-Dimensional Stress Benchmark Suite and Cluster-Level Bootstrap Statistics

**Files:**
- Create: `runtime/evaluation/stress_suite.py`
- Create: `runtime/evaluation/statistics.py`
- Modify: `runtime/evaluate.py`
- Test: `tests/test_p1_stress_and_stats.py`

**Interfaces:**
- Produces:
  - `runtime.evaluation.stress_suite.generate_stress_suite(lengths=(2048,), fact_counts=(4, 16), update_counts=(0, 3), include_unanswerable=True, include_multimodal=True, seed=20260917) -> list[dict[str, Any]]`
  - `runtime.evaluation.stress_suite.score_stress_case(case: dict[str, Any], response_text: str, diagnostic_summary: dict[str, Any] | None = None) -> dict[str, Any]`
  - `runtime.evaluation.statistics.cluster_bootstrap_ci(records: list[dict], value_fn, cluster_key: str = "context_id", n_boot: int = 1000, confidence: float = 0.95, seed: int = 20260923) -> dict[str, float]`
  - `runtime.evaluation.statistics.paired_cluster_bootstrap_ci(records_a: list[dict], records_b: list[dict], value_fn, cluster_key: str = "context_id", n_boot: int = 1000, confidence: float = 0.95, seed: int = 20260923) -> dict[str, float]`
  - `runtime.evaluation.statistics.summarize_stress_results(records: list[dict]) -> dict[str, Any]`

- [x] **Step 1: Write failing tests in `tests/test_p1_stress_and_stats.py` covering all 7 stress tracks (multi-fact, state update conflict with stale-value rate, salient distractor flood, task switch, paraphrase, unanswerable abstention, multimodal slot competition) and cluster/paired bootstrap CIs**
- [x] **Step 2: Run `PYTHONPATH=.:runtime pytest tests/test_p1_stress_and_stats.py -q` and verify RED failure**
- [x] **Step 3: Implement `runtime/evaluation/stress_suite.py`, `runtime/evaluation/statistics.py`, and integrate cluster CI reporting into `runtime/evaluate.py`**
- [x] **Step 4: Run `PYTHONPATH=.:runtime pytest tests/test_p1_stress_and_stats.py -q` and verify GREEN pass**

---

### Task 6: P2 Conditional Two-Hop Read, Full Hybrid Prefix Snapshot Cache, P3 Transactional Speculative Decoding, and CLI Integration

**Files:**
- Modify: `modeling_edgerock.py`
- Modify: `runtime/model/independent_memory.py`
- Create: `runtime/serving/__init__.py`
- Create: `runtime/serving/prefix_cache.py`
- Create: `runtime/serving/speculative.py`
- Modify: `runtime/inference.py`
- Modify: `run.py`
- Test: `tests/test_p2_two_hop_and_prefix_cache.py`
- Test: `tests/test_p3_speculative.py`

**Interfaces:**
- Consumes: `EdgeRockForCausalLM`, `FixedMemoryHybridDynamicCache`, `IndependentGQAMemory`
- Produces:
  - Conditional two-hop read in `IndependentGQAMemory` (`modeling_edgerock.py` & `runtime/model/independent_memory.py`)
  - `runtime.serving.prefix_cache.PrefixCacheKey`, `HybridPrefixSnapshot`, `PrefixSnapshotCache`
  - `runtime.serving.speculative.audit_speculative_draft_support`, `DraftProposer`, `ModelDraftProposer`, `NGramPromptLookupProposer`, `TransactionalSpeculativeDecoder`, `SpeculativeMetrics`
  - CLI commands in `run.py`: `train-demo`, `audit`, `stress-gen`, and extended `benchmark`

- [x] **Step 1: Write failing tests in `tests/test_p2_two_hop_and_prefix_cache.py` and `tests/test_p3_speculative.py` covering two-hop read invariants (`gamma=0` exact identity, unrotated update + RoPE, single commit, sequence == decode), prefix snapshot boundaries (`C-1, C, C+1, 2C-1, 2C, 2C+1`, `pending_omitted` at $t \bmod C = 0$, divergent continuations, 4D MRoPE), MTP draft audit, greedy speculative bitwise equivalence across commit boundaries, stochastic rejection sampling TV-distance & non-repeating RNG substreams, and CLI smoke tests**
- [x] **Step 2: Run `PYTHONPATH=.:runtime pytest tests/test_p2_two_hop_and_prefix_cache.py tests/test_p3_speculative.py -q` and verify RED failure**
- [x] **Step 3: Implement two-hop read in `modeling_edgerock.py` / `independent_memory.py`, `runtime/serving/prefix_cache.py`, `runtime/serving/speculative.py`, `Engine` hooks in `runtime/inference.py`, and CLI subcommands in `run.py`**
- [x] **Step 4: Run full test suite `PYTHONPATH=.:runtime pytest -q` and CLI verification commands (`run.py train-demo`, `run.py audit`, `run.py stress-gen`) and verify GREEN pass**
