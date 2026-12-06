from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from diagnostics.interventions import MemoryInterventionSpec, apply_memory_interventions
from diagnostics.recorder import MemoryDiagnosticsRecorder
from diagnostics.variable_binding import build_variable_binding_probe, run_variable_binding_attribution
from modeling_edgerock import EdgeRockForCausalLM, FixedMemoryHybridDynamicCache
from training.ablations import (
    audit_architecture_and_state,
    build_ablation_config,
    build_ablation_model,
    convert_qwen35_to_edgerock,
)
from training.losses import compute_posthoc_utility, edgerock_training_loss
from training.stages import StageTrainer

ROOT = Path(__file__).resolve().parents[1]


def make_tiny_config(**memory_overrides) -> EdgeRockConfig:
    raw = json.loads((ROOT / "config.json").read_text())
    raw.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=128,
        fixed_memory_swa_layers=[3, 7],
        fixed_memory_swa_window=8,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 2],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        partial_rotary_factor=0.5,
    )
    mem = {
        "admission_rank": 16,
        "capacity": 4,
        "max_commit_chunk": 4,
        "writer_intermediate_size": 64,
    }
    mem.update(memory_overrides)
    raw["independent_memory"] = mem
    return EdgeRockConfig(**raw)


def test_diagnostics_prefill_real_weights_and_decode_precommit_positions():
    torch.manual_seed(11)
    cfg = make_tiny_config(capacity=4, max_commit_chunk=4)
    model = EdgeRockForCausalLM(cfg).eval()
    for idx in (3, 7):
        mem = model.model.layers[idx].memory
        # Zero queries -> all slot logits are 0.0 -> when K=4 slots are full, null weight must be 1/(4+1) = 0.2
        torch.nn.init.zeros_(mem.q_proj.weight)
        torch.nn.init.constant_(mem.read_scale, 0.8)

    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    rec = MemoryDiagnosticsRecorder(track_positions={0, 1, 2, 3, 4, 5, 6, 7})
    with torch.no_grad(), rec.attach(model):
        _ = model(input_ids=ids, use_cache=True)

    summary_prefill = rec.summary()
    read_ev = summary_prefill["layers"][3]["read_events"][-1]
    assert read_ev["mean_null_attention_weight"] == pytest.approx(0.2, abs=1e-5)
    assert read_ev["mean_max_slot_weight"] == pytest.approx(0.2, abs=1e-5)

    # Decode step across commit boundary: step 0..3 commits [0,1,2,3]; step 4..7 reads [0,1,2,3] and at step 7 commits [4,5,6,7]
    # At step 7, position 7 is being written/committed and was NOT in the bank during step 7's read!
    for idx in (3, 7):
        mem = model.model.layers[idx].memory
        torch.nn.init.normal_(mem.admission_up.weight, std=0.1)
    # Force recency so [4,5,6,7] replaces [0,1,2,3] at step 7
    cfg_rec = make_tiny_config(capacity=4, max_commit_chunk=4, admission_policy="recency")
    model_rec = EdgeRockForCausalLM(cfg_rec).eval()
    for idx in (3, 7):
        torch.nn.init.zeros_(model_rec.model.layers[idx].memory.q_proj.weight)
        torch.nn.init.constant_(model_rec.model.layers[idx].memory.read_scale, 0.8)

    rec_dec = MemoryDiagnosticsRecorder(track_positions={0, 7})
    cache = FixedMemoryHybridDynamicCache(cfg_rec)
    with torch.no_grad(), rec_dec.attach(model_rec):
        for t in range(8):
            _ = model_rec(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)

    life = rec_dec.summary()["layers"][3]["tracked_lifecycle"]
    # Position 0 WAS in the bank during steps 4..7 and received 0.2 attention weight at step 7
    assert life[0]["read_at_query"] is True
    assert life[0]["query_attention_weight"] == pytest.approx(0.2, abs=1e-5)
    # Position 7 was just committed at the end of step 7 and could NEVER be read during step 7
    assert life[7]["read_at_query"] is False
    assert life[7]["query_attention_weight"] == pytest.approx(0.0, abs=1e-6)


def test_variable_binding_attribution_distinguishes_zero_gate_from_write_failure():
    torch.manual_seed(22)
    cfg = make_tiny_config(capacity=4, max_commit_chunk=4)
    model = EdgeRockForCausalLM(cfg).eval()
    # Model has default read_scale == 0.0 -> RMA read gate is identically zero!
    probe = build_variable_binding_probe(vocab_size=cfg.vocab_size, seq_len=12, binding_positions=(1, 2))
    res = run_variable_binding_attribution(model, probe)
    # Must NOT falsely blame write_representation_failure when the read gate is closed (0.0)
    assert res["failure_category"] != "write_representation_failure"
    assert res["failure_category"] in {"read_gate_closed", "read_routing_failure", "insufficient_evidence"}
    assert "read_gate_closed" in res["active_failure_signals"]


def test_posthoc_utility_zero_gate_and_padding_invariance_and_cached_training_guard():
    torch.manual_seed(33)
    cfg = make_tiny_config(capacity=4, max_commit_chunk=4)
    model = EdgeRockForCausalLM(cfg).eval()

    ids = torch.randint(5, cfg.vocab_size, (1, 8))
    # 1. With zero read_scale (gate == 0), removing a record does not change logits -> counterfactual_kl must be 0.0
    util_zero = compute_posthoc_utility(model, ids, mode="counterfactual_kl")
    for idx in cfg.fixed_memory_swa_layers:
        assert torch.allclose(util_zero[idx], torch.zeros_like(util_zero[idx]), atol=1e-6)

    # 2. Padding invariance: changing masked-out padding tokens or prepending left-padding must not change valid token utilities
    _ = [torch.nn.init.constant_(model.model.layers[i].memory.read_scale, 0.8) for i in cfg.fixed_memory_swa_layers]
    _ = [torch.nn.init.normal_(model.model.layers[i].memory.write_down_proj.weight, std=0.05) for i in cfg.fixed_memory_swa_layers]

    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    ids_pad_a = ids.clone()
    ids_pad_b = ids.clone()
    ids_pad_a[0, 0], ids_pad_a[0, 1] = 11, 12
    ids_pad_b[0, 0], ids_pad_b[0, 1] = 99, 100

    for mode in ("attention_mass", "value_norm_weighted_attention", "counterfactual_kl"):
        ua = compute_posthoc_utility(model, ids_pad_a, attention_mask=mask, mode=mode)
        ub = compute_posthoc_utility(model, ids_pad_b, attention_mask=mask, mode=mode)
        for idx in cfg.fixed_memory_swa_layers:
            # Padded positions must have zero utility
            assert torch.allclose(ua[idx][:, :2], torch.zeros_like(ua[idx][:, :2]), atol=1e-6)
            # Valid positions must be completely invariant to padded token IDs
            assert torch.allclose(ua[idx][:, 2:], ub[idx][:, 2:], atol=1e-6)

    # 3. Chunked cached training (T > prefill_chunk_size with use_cache=True and grad enabled) must raise a clear ValueError
    model.train()
    old_chunk = model.config.prefill_chunk_size
    model.config.prefill_chunk_size = 4
    try:
        with pytest.raises(ValueError, match="use_cache"):
            _ = model(input_ids=ids, use_cache=True)
    finally:
        model.config.prefill_chunk_size = old_chunk

    # 4. StageTrainer RLVR step responds to verifier reward changes
    trainer = StageTrainer(model, stage="RLVR", lr=1e-2)
    r_pos = trainer.rlvr_step(ids[:, :6], reward_scores=torch.tensor([1.0]))
    r_neg = trainer.rlvr_step(ids[:, :6], reward_scores=torch.tensor([-1.0]))
    assert r_pos["policy_loss"] != pytest.approx(r_neg["policy_loss"])


def test_param_matched_conversion_and_exact_ablation_parameter_ledger():
    torch.manual_seed(44)
    base_cfg = make_tiny_config()
    src_model = build_ablation_model(base_cfg, "gdn_swa_no_rma").eval()

    # 1. Convert source model into gdn_swa_param_matched without 'Unexpected source key'
    pm_cfg = build_ablation_config(base_cfg, "gdn_swa_param_matched")
    pm_model = convert_qwen35_to_edgerock(src_model, pm_cfg).eval()

    ids = torch.randint(0, base_cfg.vocab_size, (1, 10))
    with torch.no_grad():
        out_no_rma = src_model(input_ids=ids, use_cache=False)
        out_pm = pm_model(input_ids=ids, use_cache=False)
        # Because sidecar is zero-initialized, output must match gdn_swa_no_rma exactly
        assert torch.allclose(out_no_rma.logits, out_pm.logits, atol=1e-6)

    # 2. Verify analytical parameter ledger matches actual registered RMA parameters for all ablation combinations
    combos = [
        {"writer_mode": "swiglu", "null_logit_mode": "zero", "two_hop_enabled": False},
        {"writer_mode": "identity", "null_logit_mode": "zero", "two_hop_enabled": False},
        {"writer_mode": "shared_swa_kv", "null_logit_mode": "capacity_aware", "two_hop_enabled": False},
        {
            "writer_mode": "swiglu",
            "null_logit_mode": "capacity_aware",
            "two_hop_enabled": True,
            "two_hop_rank": 16,
            "two_hop_layers": [7],
        },
        {
            "writer_mode": "identity",
            "per_layer_capacities": {
                3: {"window": 8, "capacity": 4, "max_commit_chunk": 4, "enabled": False},
                7: {"window": 8, "capacity": 4, "max_commit_chunk": 4, "enabled": True},
            },
        },
    ]
    for overrides in combos:
        cfg_c = make_tiny_config(**overrides)
        mod_c = EdgeRockForCausalLM(cfg_c)
        actual_rma_params = sum(
            p.numel()
            for idx in cfg_c.fixed_memory_swa_layers
            if hasattr(mod_c.model.layers[idx], "memory")
            for p in mod_c.model.layers[idx].memory.parameters()
        )
        ledger = audit_architecture_and_state(cfg_c)
        assert ledger["rma_parameters"]["total"] == actual_rma_params


def test_rank_loss_and_gradients_use_compact_valid_commit_blocks():
    from training.losses import pairwise_admission_ranking_loss

    scores = torch.tensor([[1., -2., 3., 0., 1., 2.]]).unsqueeze(-1).requires_grad_()
    utility = torch.tensor([[0., 2., 0., 1., 5., 4.]])
    mask = torch.ones_like(utility)
    expected = pairwise_admission_ranking_loss(scores, utility, mask, chunk_size=4)
    grad, = torch.autograd.grad(expected, scores)
    padded = torch.nn.functional.pad(scores.detach(), (0, 0, 2, 0)).requires_grad_()
    actual = pairwise_admission_ranking_loss(
        padded, torch.nn.functional.pad(utility, (2, 0)), torch.nn.functional.pad(mask, (2, 0)),
        chunk_size=4,
    )
    torch.testing.assert_close(actual, expected)
    actual_grad, = torch.autograd.grad(actual, padded)
    torch.testing.assert_close(actual_grad[:, 2:], grad)
    assert not actual_grad[:, :2].any()


def test_nonlocal_targets_use_exact_swa_boundary_and_skip_lm_head():
    torch.manual_seed(51)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 9))
    calls = []
    hook = model.lm_head.register_forward_hook(lambda *args: calls.append(1))
    try:
        for idx in cfg.fixed_memory_swa_layers:
            mem = model.model.layers[idx].memory
            torch.nn.init.zeros_(mem.q_proj.weight)
            torch.nn.init.constant_(mem.read_scale, 0.8)
        local = compute_posthoc_utility(model, ids[:, :-1])
        remote = compute_posthoc_utility(model, ids)
        for idx in local:
            assert not local[idx].any()
            # Query 8 sees eight candidate keys and the null slot; only key zero is remote.
            expected = torch.tanh(torch.tensor(.8)) / 9
            torch.testing.assert_close(remote[idx][0, 0], expected.expand_as(remote[idx][0, 0]))
            assert not remote[idx][0, 1:].any()
        assert not calls
    finally:
        hook.remove()


def test_output_kl_detects_downstream_projection_block():
    torch.manual_seed(54)
    cfg = make_tiny_config(capacity=12)
    model = EdgeRockForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        torch.nn.init.constant_(mem.read_scale, 0.8)
        torch.nn.init.zeros_(mem.o_proj.weight)
    actual = compute_posthoc_utility(model, ids, mode='counterfactual_kl')
    assert all(not values.any() for values in actual.values())
    proxy = compute_posthoc_utility(model, ids, mode='read_vector_sensitivity')
    assert all(values.sum() > 0 for values in proxy.values())


def test_nested_ablation_matches_real_layers_and_reload(tmp_path):
    cfg = make_tiny_config(
        per_layer_capacities={'3': {'enabled': True, 'capacity': 3}, '7': {'enabled': False}},
        two_hop_enabled=True, two_hop_layers=[], two_hop_rank=16,
        writer_mode='shared_swa_kv', null_logit_mode='capacity_aware',
    )
    full = build_ablation_model(cfg)
    matched = build_ablation_model(cfg, 'gdn_swa_param_matched').eval()
    no_rma = build_ablation_model(cfg, 'gdn_swa_no_rma')
    assert not any(hasattr(layer, 'memory') for model in (matched, no_rma) for layer in model.model.layers)
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in matched.parameters())
    matched.save_pretrained(tmp_path)
    reloaded = EdgeRockForCausalLM.from_pretrained(tmp_path).eval()
    ids = torch.tensor([[10, 11, 12]])
    with torch.no_grad():
        torch.testing.assert_close(reloaded(ids).logits, matched(ids).logits)


def test_signed_gates_and_commit_survival_reflect_query_time():
    cfg = make_tiny_config(admission_policy='recency')
    model = EdgeRockForCausalLM(cfg).eval()
    for idx in cfg.fixed_memory_swa_layers:
        model.model.layers[idx].memory.read_scale.data.copy_(torch.tensor([.8, .8, -.8, -.8]))
    probe = build_variable_binding_probe(vocab_size=cfg.vocab_size, seq_len=8, binding_positions=(0, 7))
    report = run_variable_binding_attribution(model, probe)
    assert 'read_gate_closed' not in report['active_failure_signals']
    life = report['baseline']['diagnostics']['layers'][3]['tracked_lifecycle']
    assert life[0]['survived_to_query'] and not life[0]['in_bank_after_commit']
    assert not life[7]['survived_to_query'] and life[7]['in_bank_after_commit']


def test_output_kl_matches_manual_uniform_bank_with_one_record_removed():
    torch.manual_seed(61)
    cfg = make_tiny_config(capacity=12, per_layer_capacities={'3': {'enabled': False}})
    model = EdgeRockForCausalLM(cfg).eval()
    mem = model.model.layers[7].memory
    torch.nn.init.constant_(mem.read_scale, 0.8)
    torch.nn.init.zeros_(mem.q_proj.weight)
    ids = torch.randint(0, cfg.vocab_size, (1, 9))
    # At query 8 the bank has eight keys plus one null. Remove key zero from group 0
    # by analytically reconstructing the uniform read, independent of the slot-mask implementation.
    def manual_read(module, args, output):
        hidden, angles = args[:2]
        u = module.input_norm(hidden)
        flat = u[0, :8]
        _, values = module._write_kv(flat, tuple(x[0, :8] for x in angles))
        normal = values.sum(0) / 9
        without = normal.clone()
        without[0] = values[1:, 0].sum(0) / 8
        heads = without.repeat_interleave(module.heads // module.groups, dim=0)
        replacement = module.o_proj((heads * mem.read_scale.tanh()[:, None]).flatten())
        out = output.clone()
        out[0, 8] = replacement
        return out

    with torch.no_grad():
        baseline = model(ids, use_cache=False).logits[0, 8].double().log_softmax(-1)
        hook = mem.register_forward_hook(manual_read)
        try:
            removed = model(ids, use_cache=False).logits[0, 8].double().log_softmax(-1)
        finally:
            hook.remove()
        expected = (baseline.exp() * (baseline - removed)).sum()
        assert expected.item() > 1e-8
        measured = compute_posthoc_utility(model, ids, mode="true_counterfactual_kl")
        torch.testing.assert_close(measured[7][0, 0, 0].double(), expected, rtol=2e-4, atol=1e-9)


def test_attribution_downstream_projection_and_overlapping_faults():
    torch.manual_seed(68)
    cfg = make_tiny_config(capacity=12)
    model = EdgeRockForCausalLM(cfg).eval()
    probe = build_variable_binding_probe(vocab_size=cfg.vocab_size, seq_len=12)
    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        torch.nn.init.constant_(mem.read_scale, 0.8)
        torch.nn.init.zeros_(mem.o_proj.weight)
    blocked = run_variable_binding_attribution(model, probe)
    assert "downstream_projection_insensitive" in blocked["active_failure_signals"]
    assert blocked["failure_category"] == "insufficient_evidence"

    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        torch.nn.init.zeros_(mem.read_scale)
        mem.null_logit_mode = "capacity_aware"
        mem.null_bias = torch.nn.Parameter(torch.full((mem.heads,), 50.))
    mixed = run_variable_binding_attribution(model, probe)
    assert {"read_gate_closed", "read_unattended_or_null_dominated"} <= set(mixed["active_failure_signals"])
    assert mixed["failure_category"] == "insufficient_evidence"


def test_semantic_probe_tracks_the_copied_value_before_overwrite():
    from runtime.diagnostics.variable_binding import build_semantic_binding_probe
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    # A small, real tokenizer makes the binding positions and next-token labels inspectable.
    backend = Tokenizer(WordLevel({"<unk>": 0, "blue": 1, "red": 2, "source": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    probe = build_semantic_binding_probe(tokenizer, initial_value="red", updated_value="blue")
    assert probe.target_token_id == 1 and probe.distractor_token_id == 2
    assert probe.input_ids[0, list(probe.binding_positions)].tolist() == [1, 3]
    assert (probe.input_ids == 1).sum() == 1 and (probe.refresh_input_ids == 1).sum() == 2


@pytest.mark.parametrize("selected", [[], [7]])
def test_two_hop_selection_matches_parameter_count_in_each_layer(selected):
    cfg = make_tiny_config(two_hop_enabled=True, two_hop_layers=selected, two_hop_rank=16)
    full = build_ablation_model(cfg)
    matched = build_ablation_model(cfg, "gdn_swa_param_matched")
    for idx in cfg.fixed_memory_swa_layers:
        source = full.model.layers[idx]
        sidecar = matched.model.layers[idx]
        assert not hasattr(sidecar, "memory")
        assert sum(p.numel() for p in source.parameters()) == sum(p.numel() for p in sidecar.parameters())


def test_rlvr_reward_direction_under_same_initial_policy():
    from copy import deepcopy

    torch.manual_seed(83)
    model = EdgeRockForCausalLM(make_tiny_config()).eval()
    ids = torch.tensor([[4, 9, 12, 19, 63, 8]])
    response = torch.tensor([[0, 0, 0, 1, 1, 1]])

    @torch.no_grad()
    def mean_log_prob(policy):
        logits = policy(ids, use_cache=False).logits[:, :-1]
        log_probs = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        return log_probs[response[:, 1:].bool()].mean().item()

    baseline = mean_log_prob(model)
    for reward in (1., -1.):
        clone = deepcopy(model)
        trainer = StageTrainer(clone, stage="RLVR", lr=1e-4, weight_decay=0, lambda_rank=0)
        trainer.rlvr_step(ids, torch.tensor([reward]), response_mask=response)
        assert reward * (mean_log_prob(clone) - baseline) > 0
