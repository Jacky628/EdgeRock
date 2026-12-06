from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path
from types import MethodType

import pytest
import torch

from modeling_edgerock import EdgeRockForCausalLM, FixedMemoryHybridDynamicCache
from test_p0_training_and_ablations import make_tiny_config

ROOT = Path(__file__).resolve().parents[1]


def _fused_query_arg_names() -> list[str]:
    try:
        from optimizations import b1_bf16_fusions

        return list(inspect.signature(b1_bf16_fusions.fused_query).parameters.keys())
    except ImportError:
        tree = ast.parse((ROOT / "runtime/optimizations/b1_bf16_fusions.py").read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "fused_query":
                return [arg.arg for arg in node.args.args]
        raise AssertionError("fused_query not found in b1_bf16_fusions.py")


def test_hopper_fast_3arg_fused_query_wrapper_compatibility():
    assert _fused_query_arg_names() == ["m", "u", "position_embeddings"]

    torch.manual_seed(11)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    ref_model = copy.deepcopy(model).eval()

    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        orig = mem._query_scores

        def strict_3arg_fused_query(m, u, position_embeddings, _orig=orig):
            return _orig(u, position_embeddings)

        mem._query_scores = MethodType(strict_3arg_fused_query, mem)

    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        ref = ref_model(input_ids=ids, use_cache=True)
        torch.testing.assert_close(out.logits, ref.logits, atol=1e-6, rtol=1e-6)

        dec = model(input_ids=ids[:, :1], past_key_values=out.past_key_values, use_cache=True)
        ref_dec = ref_model(input_ids=ids[:, :1], past_key_values=ref.past_key_values, use_cache=True)
        torch.testing.assert_close(dec.logits, ref_dec.logits, atol=1e-6, rtol=1e-6)


def test_feedback_enabled_default_weights_are_nonzero():
    cfg = make_tiny_config(feedback_enabled=True)
    mem = EdgeRockForCausalLM(cfg).model.layers[3].memory
    assert mem.feedback_alpha == pytest.approx(0.5)
    assert mem.feedback_beta == pytest.approx(0.1)


def test_two_hop_zero_gamma_preserves_hop1_feedback_and_diagnostics_weights():
    from diagnostics.recorder import MemoryDiagnosticsRecorder

    torch.manual_seed(17)
    cfg1 = make_tiny_config(capacity=4, max_commit_chunk=4, feedback_enabled=True, feedback_alpha=1.0, feedback_beta=0.0)
    cfg2 = make_tiny_config(
        capacity=4,
        max_commit_chunk=4,
        feedback_enabled=True,
        feedback_alpha=1.0,
        feedback_beta=0.0,
        two_hop_enabled=True,
        two_hop_init_gamma=0.0,
        two_hop_init_eta=1.0,
        two_hop_rank=16,
    )
    m1 = EdgeRockForCausalLM(cfg1).eval()
    m2 = EdgeRockForCausalLM(cfg2).eval()
    m2.load_state_dict(m1.state_dict(), strict=False)
    for idx in cfg1.fixed_memory_swa_layers:
        torch.nn.init.constant_(m1.model.layers[idx].memory.read_scale, 0.8)
        torch.nn.init.constant_(m2.model.layers[idx].memory.read_scale, 0.8)
        mem2 = m2.model.layers[idx].memory
        # Make hop-2 query meaningfully different from hop-1 while two_hop_gamma remains 0.0
        torch.nn.init.normal_(mem2.two_hop_down.weight, std=1.0)
        torch.nn.init.normal_(mem2.two_hop_up.weight, std=1.0)
        torch.nn.init.normal_(mem2.q2_norm.weight, mean=2.0, std=0.5)
        torch.nn.init.zeros_(mem2.two_hop_gamma)

    ids = torch.randint(0, cfg1.vocab_size, (1, 9))
    cache1 = FixedMemoryHybridDynamicCache(cfg1)
    cache2 = FixedMemoryHybridDynamicCache(cfg2)
    rec1 = MemoryDiagnosticsRecorder()
    rec2 = MemoryDiagnosticsRecorder()
    with torch.no_grad(), rec1.attach(m1), rec2.attach(m2):
        for t in range(9):
            m1(input_ids=ids[:, t : t + 1], past_key_values=cache1, use_cache=True)
            m2(input_ids=ids[:, t : t + 1], past_key_values=cache2, use_cache=True)

    for idx in cfg1.fixed_memory_swa_layers:
        s1 = cache1.layers[idx].memory_state
        s2 = cache2.layers[idx].memory_state
        torch.testing.assert_close(s2._feedback_ema, s1._feedback_ema, atol=1e-6, rtol=1e-6)
        assert torch.equal(s2.positions, s1.positions)
        events1 = rec1.summary()["layers"][idx]["read_events"]
        events2 = rec2.summary()["layers"][idx]["read_events"]
        assert len(events1) == len(events2) == 9
        for e1, e2 in zip(events1, events2):
            assert e2["mean_null_attention_weight"] == pytest.approx(e1["mean_null_attention_weight"], abs=1e-6)
            assert e2["max_slot_weight"] == pytest.approx(e1["max_slot_weight"], abs=1e-6)


def test_random_admission_policy_respects_seed():
    torch.manual_seed(23)
    cfg_a = make_tiny_config(capacity=2, max_commit_chunk=4, admission_policy="random", random_admission_seed=101)
    cfg_b = make_tiny_config(capacity=2, max_commit_chunk=4, admission_policy="random", random_admission_seed=202)
    m_a = EdgeRockForCausalLM(cfg_a).eval()
    m_b = EdgeRockForCausalLM(cfg_b).eval()
    m_b.load_state_dict(m_a.state_dict())

    ids = torch.randint(0, cfg_a.vocab_size, (1, 12))
    with torch.no_grad():
        embeds = m_a.model.embed_tokens(ids)
        pos = torch.arange(12).view(1, 1, -1).expand(3, 1, -1)
        pos_emb = m_a.model.rotary_emb(embeds, pos)
        u = m_a.model.layers[3].memory.input_norm(embeds)
        _, scores_a, _ = m_a.model.layers[3].memory._query_scores(u, pos_emb)
        _, scores_b, _ = m_b.model.layers[3].memory._query_scores(u, pos_emb)
    assert not torch.allclose(scores_a, scores_b)


def test_sidecar_mlp_single_canonical_class_without_double_loading():
    from modeling_edgerock import ParameterMatchedSidecarMLP as C1
    from training.ablations import ParameterMatchedSidecarMLP as C2
    from runtime.training.ablations import ParameterMatchedSidecarMLP as C3

    assert C1 is C2
    assert C2 is C3
    assert make_tiny_config(admission_timing="write_time").has_experimental_memory_features() is False
    assert make_tiny_config(param_match_target_by_layer={"3": 64}).has_experimental_memory_features() is True


def test_posthoc_utility_has_no_intrablock_query_count_bias_when_window_equals_horizon_blocks():
    from training.losses import compute_posthoc_utility

    torch.manual_seed(29)
    # Match 4B's W // C == 4 ratio (1024 // 256 == 4) with default horizon_blocks=4
    cfg = make_tiny_config(capacity=8, max_commit_chunk=4)
    cfg.fixed_memory_swa_window = 16
    model = EdgeRockForCausalLM(cfg).eval()
    nn_zero = torch.nn.init.zeros_
    nn_zero(model.model.embed_tokens.weight)
    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        nn_zero(mem.q_proj.weight)
        nn_zero(mem.k_proj.weight)
        torch.nn.init.constant_(mem.read_scale, 0.8)

    ids = torch.zeros((1, 36), dtype=torch.long)
    util = compute_posthoc_utility(model, ids, mode="attention_mass", horizon_blocks=4)
    blk0 = util[3][0, :4, 0]
    assert (blk0 > 0).all()
    # Before fix, offset=0 saw 4 queries and offset=3 saw 1 query (ratio 0.25);
    # with sliding non-local horizon [W, W + H*C), all 4 offsets see identical query counts.
    ratio = float(blk0[3] / blk0[0])
    assert 0.8 <= ratio <= 1.2, f"Expected near-uniform intra-block utility, got blk0={blk0.tolist()}"

    util_h1 = compute_posthoc_utility(model, ids, mode="attention_mass", horizon_blocks=1)
    assert (util_h1[3][0, :4, 0] > 0).all()


def test_stage_m0_trains_param_matched_sidecar_and_rejects_empty_trainable():
    from training.ablations import build_ablation_model
    from training.stages import StageTrainer, configure_stage_trainable_params

    torch.manual_seed(31)
    base_cfg = make_tiny_config()
    full = build_ablation_model(base_cfg, "edgerock_full")
    pm = build_ablation_model(base_cfg, "gdn_swa_param_matched")

    full_m0 = configure_stage_trainable_params(full, "M0")
    pm_m0 = configure_stage_trainable_params(pm, "M0")
    assert pm_m0["trainable_parameters"] == full_m0["trainable_parameters"] > 0

    trainer = StageTrainer(pm, stage="M0", lr=1e-2)
    ids = torch.randint(0, base_cfg.vocab_size, (1, 8))
    trainer.train_step(ids)
    assert pm.model.layers[3].mlp.sidecar_down.weight.abs().sum().item() > 0.0

    no_rma = build_ablation_model(base_cfg, "gdn_swa_no_rma")
    with pytest.raises(ValueError, match="0 trainable"):
        StageTrainer(no_rma, stage="M0")


def test_edgerock_training_loss_masks_padded_labels_and_cleans_up_captured_tensors():
    from training.losses import edgerock_training_loss

    torch.manual_seed(37)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).train()
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    ids_a = torch.tensor([[11, 12, 20, 21, 22, 23, 24, 25]], dtype=torch.long)
    ids_b = torch.tensor([[91, 92, 20, 21, 22, 23, 24, 25]], dtype=torch.long)

    out_a = edgerock_training_loss(model, ids_a, attention_mask=mask, lambda_rank=0.0)
    out_b = edgerock_training_loss(model, ids_b, attention_mask=mask, lambda_rank=0.0)
    torch.testing.assert_close(out_a["lm_loss"], out_b["lm_loss"], atol=1e-6, rtol=1e-6)

    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        assert mem._capture_admission_scores is False
        assert mem._last_raw_scores is None
        assert mem._last_hidden_u is None


def test_variable_binding_attribution_detects_write_failure_with_nonzero_distractor_bank():
    from diagnostics.interventions import MemoryInterventionSpec, apply_memory_interventions
    from diagnostics.variable_binding import build_variable_binding_probe, run_variable_binding_attribution

    torch.manual_seed(41)
    cfg = make_tiny_config(capacity=8, max_commit_chunk=4)
    cfg.fixed_memory_swa_window = 8
    model = EdgeRockForCausalLM(cfg).eval()
    probe = build_variable_binding_probe(
        vocab_size=cfg.vocab_size,
        seq_len=12,
        binding_positions=(1, 2),
        target_token_id=42,
        distractor_token_id=99,
        seed=5,
    )
    # Place distractor token at positions 0 and 3 so it enters the committed bank with a non-zero value
    ids = probe.input_ids.clone()
    ids[0, 0] = probe.distractor_token_id
    ids[0, 3] = probe.distractor_token_id
    refresh_ids = probe.refresh_input_ids.clone()
    refresh_ids[0, 0] = probe.distractor_token_id
    refresh_ids[0, 3] = probe.distractor_token_id
    probe = type(probe)(
        input_ids=ids,
        refresh_input_ids=refresh_ids,
        binding_positions=probe.binding_positions,
        target_token_id=probe.target_token_id,
        distractor_token_id=probe.distractor_token_id,
    )

    torch.nn.init.zeros_(model.model.embed_tokens.weight)
    half = cfg.hidden_size // 2
    model.model.embed_tokens.weight.data[probe.target_token_id, :half] = 1.0
    model.model.embed_tokens.weight.data[probe.distractor_token_id, half:] = 1.0

    # Zero earlier layers' GDN/MLP noise so target/distractor subspaces remain cleanly separated
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            for p in layer.linear_attn.parameters():
                torch.nn.init.zeros_(p)
        for p in layer.mlp.parameters():
            torch.nn.init.zeros_(p)

    last_swa = cfg.fixed_memory_swa_layers[-1]
    for idx in cfg.fixed_memory_swa_layers:
        attn = model.model.layers[idx].self_attn
        if idx != last_swa:
            torch.nn.init.zeros_(attn.o_proj.weight)
        mem = model.model.layers[idx].memory
        mem.capacity = 8
        mem.admission_policy = "learned"
        torch.nn.init.constant_(mem.read_scale, 0.95 if idx == last_swa else 0.0)
        torch.nn.init.zeros_(mem.read_gate_weight)
        torch.nn.init.constant_(mem.read_gate_bias, 4.0)
        torch.nn.init.zeros_(mem.q_proj.weight)
        torch.nn.init.zeros_(mem.k_proj.weight)
        torch.nn.init.zeros_(mem.v_proj.weight)
        torch.nn.init.zeros_(mem.write_down_proj.weight)
        # Write ONLY distractor subspace [half:], leaving target subspace [:half] corrupted/zeroed
        rows = min(mem.v_proj.weight.shape[0], half)
        torch.nn.init.eye_(mem.v_proj.weight[:rows, half : half + rows])
        torch.nn.init.eye_(mem.o_proj.weight[: mem.o_proj.weight.shape[0], : mem.o_proj.weight.shape[1]])
        torch.nn.init.zeros_(mem.admission_down.weight)
        torch.nn.init.zeros_(mem.admission_up.weight)

    pos_set = set(probe.binding_positions)
    with torch.no_grad():
        with apply_memory_interventions(model, MemoryInterventionSpec(force_retain_positions=pos_set)):
            h_ret = model.model(input_ids=probe.input_ids, use_cache=True).last_hidden_state[0, -1].float()
        h_ref = model.model(input_ids=probe.refresh_input_ids, use_cache=True).last_hidden_state[0, -1].float()
    delta = h_ref - h_ret
    h_ret_unit = h_ret / h_ret.norm().clamp_min(1e-6)
    orth = delta - torch.dot(delta, h_ret_unit) * h_ret_unit
    assert orth.norm().item() > 1e-4
    direction = orth / orth.norm()
    model.lm_head.weight = torch.nn.Parameter(torch.zeros_like(model.lm_head.weight))
    model.lm_head.weight.data[probe.target_token_id] = direction * 25.0
    model.lm_head.weight.data[probe.distractor_token_id] = h_ret_unit * 5.0

    report = run_variable_binding_attribution(model, probe)
    assert report["baseline"]["predicted_token_id"] != probe.target_token_id
    assert report["interventions"]["force_retain"]["max_pre_gate_norm"] > 1e-3
    assert report["interventions"]["force_retain"]["max_post_gate_norm"] > 1e-3
    assert report["failure_category"] == "write_representation_failure", (
        f"signals={report['active_failure_signals']} "
        f"fr={report['interventions']['force_retain']['margin']} "
        f"wm={report['interventions']['write_masked']['margin']} "
        f"ref={report['interventions']['refresh_hint']['margin']} "
        f"null={report['interventions']['force_retain']['mean_null_attention_weight']}"
    )


def test_serving_adapters_reject_unsupported_decode_policies_and_handle_pad_slot_minus_one(monkeypatch):
    from types import SimpleNamespace
    from modeling_edgerock import IndependentMemoryState
    import sglang_models.edgerock as sglang_mod
    from vllm_edgerock import validate_serving_layer_specs as vllm_specs

    for validate in (vllm_specs, sglang_mod.validate_serving_layer_specs):
        with pytest.raises(ValueError, match="quota_recent_slots"):
            validate(make_tiny_config(quota_recent_slots=2))
        with pytest.raises(ValueError, match="age_decay_lambda"):
            validate(make_tiny_config(age_decay_lambda=0.05))
        with pytest.raises(ValueError, match="admission_policy"):
            validate(make_tiny_config(admission_policy="recency"))

    torch.manual_seed(43)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    mem = model.model.layers[3].memory
    torch.nn.init.constant_(mem.read_scale, 0.8)
    pool = IndependentMemoryState.empty(3, mem.groups, mem.capacity, mem.max_chunk, mem.dim, "cpu", torch.float32)
    hidden = torch.randn(2, 1, cfg.hidden_size)
    pos = torch.zeros((3, 2, 1), dtype=torch.long)
    pos_emb = model.model.rotary_emb(hidden, pos)
    state_indices = torch.tensor([1, -1], dtype=torch.long)
    with torch.no_grad():
        out = mem(hidden, pos_emb, cache_layer=SimpleNamespace(memory_state=pool), state_indices=state_indices)
    assert torch.allclose(out[1], torch.zeros_like(out[1]))
    assert pool.total.tolist() == [0, 1, 0]

    # SGLang load_weights must skip .memory. weights for layers where enabled=False
    class _DummyBase:
        @staticmethod
        def load_weights(self_obj, weights_iter):
            list(weights_iter)
            return set()

    monkeypatch.setattr(sglang_mod, "Qwen3_5ForCausalLM", _DummyBase)
    monkeypatch.setattr(sglang_mod, "default_weight_loader", lambda p, v: None)
    monkeypatch.setattr(torch.version, "hip", "stub")
    dummy_sglang = sglang_mod.EdgeRockForCausalLM.__new__(sglang_mod.EdgeRockForCausalLM)
    torch.nn.Module.__init__(dummy_sglang)
    loaded = dummy_sglang.load_weights([("model.layers.3.memory.q_proj.weight", torch.zeros(1))])
    assert "model.layers.3.memory.q_proj.weight" not in loaded


def test_run_serving_stream_keeps_swa_all_valid_host_true_for_unpadded_single_requests():
    from inference import Engine

    torch.manual_seed(47)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()

    class _Tok:
        pad_token_id = 0

        def __len__(self):
            return cfg.vocab_size

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[10, 20, 30, 40] for _ in texts]}

        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))

    engine = Engine.__new__(Engine)
    engine.model, engine.tokenizer, engine.torch = model, _Tok(), torch
    engine.device, engine.batch, engine.backend = torch.device("cpu"), 1, "torch"
    engine.load_seconds, engine.operators = 0.0, {}
    engine.configure_serving(prefix_cache=True)
    engine.generate([{"prompt_text": "hello"}], cap=2, temperature=0, mechanical=False)

    snaps = list(engine.prefix_cache._store.values())
    assert len(snaps) == 1
    assert snaps[0].layer_snapshots[3]["all_valid_host"] is True
    assert snaps[0].layer_snapshots[7]["all_valid_host"] is True


def test_prefix_cache_partial_hit_stores_extended_prefix_for_multiturn():
    from serving.prefix_cache import PrefixSnapshotCache

    torch.manual_seed(53)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    for idx in cfg.fixed_memory_swa_layers:
        torch.nn.init.constant_(model.model.layers[idx].memory.read_scale, 0.8)

    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    store = PrefixSnapshotCache()
    with torch.no_grad():
        r1 = store.prefill_with_cache(model, ids[:, :4])
        assert r1["cache_hit"] is False
        r2 = store.prefill_with_cache(model, ids[:, :8])
        assert r2["cache_hit"] is True and r2["hit_length"] == 4
        r3 = store.prefill_with_cache(model, ids[:, :12])
        assert r3["cache_hit"] is True and r3["hit_length"] == 8
        ref = model(input_ids=ids[:, :12], use_cache=True).logits[:, -1:]
        torch.testing.assert_close(r3["last_logits"], ref, atol=1e-5, rtol=1e-5)


def test_cli_generate_auto_defaults_batch_1_when_serving_flags_enabled(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    ckpt = tmp_path / "tiny-ckpt"
    cfg = make_tiny_config()
    cfg.num_hidden_layers = 1
    cfg.layer_types = ["full_attention"]
    cfg.fixed_memory_swa_layers = [0]
    torch.manual_seed(59)
    EdgeRockForCausalLM(cfg).eval().save_pretrained(ckpt)
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, **{f"w{i}": i for i in range(3, 64)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    fast.chat_template = "{{ messages[0]['content'] }}\nAnswer:"
    fast.save_pretrained(ckpt)

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "w3 w4 w5"}) + "\n")
    out_dir = tmp_path / "gen-out"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "run.py"),
            "generate",
            "--model",
            str(ckpt),
            "--input",
            str(prompts),
            "--prefix-cache",
            "--backend",
            "torch",
            "--device",
            "cpu",
            "--max-new-tokens",
            "2",
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false"),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert "prefix_cache_hits" in metrics


def test_stress_unclosed_think_trace_returns_empty_without_false_stale_error():
    from evaluate import load_suite
    from evaluation.stress_suite import generate_stress_suite, score_stress_sample

    samples = generate_stress_suite(samples_per_track=1, seed=61)
    conflict = next(s for s in samples if s["track"] == "state_update_conflict")
    stale_val = conflict["metadata"]["stale_values"][0]

    res_explicit = score_stress_sample(
        conflict,
        f"<think>\nEarlier epoch had {stale_val}, checking updates...",
    )
    assert res_explicit["extracted_answer"] == ""
    assert res_explicit["score"] == 0.0
    assert res_explicit["stale_value_error"] is False

    res_template = score_stress_sample(
        conflict,
        f"Earlier epoch had {stale_val}, checking updates...",
        prompt_opens_think=True,
    )
    assert res_template["extracted_answer"] == ""
    assert res_template["score"] == 0.0
    assert res_template["stale_value_error"] is False

    tasks = load_suite(None, "stress", ["semantic_paraphrase"], 1)
    assert len(tasks) == 1
    assert tasks[0]["max_tokens"] >= 4096


def test_summarize_stress_results_hallucination_rate_matches_evaluate_paired_controls():
    from evaluation.statistics import summarize_stress_results
    from evaluation.stress_suite import generate_stress_suite, score_stress_sample

    samples = [
        s
        for s in generate_stress_suite(samples_per_track=1, seed=67, paired_controls=True)
        if s["track"] == "unanswerable_abstention"
    ]
    assert len(samples) == 2
    unans = next(s for s in samples if s["reference_answer"] == "UNANSWERABLE")
    ctrl = next(s for s in samples if s["reference_answer"] != "UNANSWERABLE")

    scored = [
        score_stress_sample(unans, f"<think>guess</think>\n{unans['metadata']['plausible_decoys'][0]}"),
        score_stress_sample(ctrl, f"<think>ok</think>\n{ctrl['reference_answer']}"),
    ]
    summary = summarize_stress_results(scored, n_boot=100, seed=7)
    assert summary["by_track"]["unanswerable_abstention"]["hallucination_rate"] == pytest.approx(1.0)


def test_cluster_bootstrap_singleton_strata_flagged_not_estimable():
    from evaluation.statistics import cluster_bootstrap_ci

    rows = [
        {"cid": "a0", "subtask": "A", "score": 1.0},
        {"cid": "b0", "subtask": "B", "score": 0.0},
        {"cid": "c0", "subtask": "C", "score": 1.0},
    ]
    ci = cluster_bootstrap_ci(rows, cluster_key="cid", value_key="score", strata_key="subtask", n_boot=100, seed=9)
    assert ci["estimable"] is False
    assert ci["std_error"] == 0.0
    assert ci["unreliable_single_cluster"] is True


def test_source_json_tracks_current_inference_kernels_hash_and_readme_precision_sync():
    import hashlib
    import json

    source_meta = json.loads((ROOT / "runtime/optimizations/SOURCE.json").read_text())
    ring = source_meta["physical_ring_attention_change"]
    assert ring["release_inference_kernels_sha256"] == "564820a8692d5e9526040463b746e3cbc8b709c41b2e84f7188cdae60b067292"
    actual_ik_hash = hashlib.sha256((ROOT / "runtime/model/inference_kernels.py").read_bytes()).hexdigest()
    assert ring["current_inference_kernels_sha256"] == actual_ik_hash

    readme_en = (ROOT / "README.md").read_text()
    readme_zh = (ROOT / "README_zh-CN.md").read_text()
    assert "BF16 GDN recurrent state storage across all CUDA batch sizes" in readme_en
    assert "bf16_non_anchor" in readme_zh


def test_verifier_worker_counts_scale_with_cpu_workers_and_skip_non_text_suites():
    from evaluate import verifier_worker_counts

    assert verifier_worker_counts("text", 160) == {
        "math_workers": 32,
        "code_workers": 16,
        "instruction_workers": 8,
    }
    c16 = verifier_worker_counts("text", 16)
    assert c16 == {"math_workers": 8, "code_workers": 4, "instruction_workers": 2}
    assert sum(c16.values()) <= 16

    c8 = verifier_worker_counts("text", 8)
    assert c8 == {"math_workers": 4, "code_workers": 2, "instruction_workers": 1}
    assert sum(c8.values()) <= 8

    assert verifier_worker_counts("text", 1) == {
        "math_workers": 1,
        "code_workers": 1,
        "instruction_workers": 1,
    }
    assert verifier_worker_counts("vision", 16) == {
        "math_workers": 0,
        "code_workers": 0,
        "instruction_workers": 0,
    }
    assert verifier_worker_counts("memory", 16) == {
        "math_workers": 0,
        "code_workers": 0,
        "instruction_workers": 0,
    }
