from __future__ import annotations

from dataclasses import fields
import json
import math
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import EdgeRockForCausalLM, IndependentMemoryState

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
        vocab_size=256,
        fixed_memory_swa_layers=[3, 7],
        fixed_memory_swa_window=16,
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
        "capacity": 8,
        "max_commit_chunk": 4,
        "writer_intermediate_size": 64,
    }
    mem.update(memory_overrides)
    raw["independent_memory"] = mem
    return EdgeRockConfig(**raw)


def test_capacity_aware_null_logit_invariance_and_empty_bank_zero():
    from modeling_edgerock import indexed_gqa_torch

    batch, blocks, chunk, heads, groups, capacity, dim = 1, 1, 2, 4, 2, 16, 16
    query = torch.zeros((batch, blocks, chunk, heads, dim), dtype=torch.float32)
    key = torch.zeros((batch, capacity, groups, dim), dtype=torch.float32)
    value = torch.ones((batch, capacity, groups, dim), dtype=torch.float32)

    # 1. Empty memory (n_g = 0): output must be identically 0 even with non-zero null_bias
    refs_empty = torch.full((batch, blocks, groups, capacity), -1, dtype=torch.long)
    null_bias = torch.tensor([0.5, -0.5, 1.0, -1.0], dtype=torch.float32)
    out_empty = indexed_gqa_torch(query, key, value, refs_empty, null_bias=null_bias)
    assert torch.count_nonzero(out_empty) == 0

    # 2. Scale invariance across n_g in {4, 16} when all valid keys have zero dot product with query:
    # Under capacity_aware with null_bias=0, sum of weights on valid slots is n_g / (n_g + exp(log(n_g))) = 0.5
    zero_bias = torch.zeros(heads, dtype=torch.float32)
    for n_valid in (4, 16):
        refs = torch.full((batch, blocks, groups, capacity), -1, dtype=torch.long)
        refs[:, :, :, :n_valid] = torch.arange(n_valid)[None, None, None, :]
        out_cap = indexed_gqa_torch(query, key, value, refs, null_bias=zero_bias)
        assert torch.allclose(out_cap, torch.full_like(out_cap, 0.5), atol=1e-5)

    # 3. End-to-end model with null_logit_mode="capacity_aware"
    cfg = make_tiny_config(null_logit_mode="capacity_aware")
    model = EdgeRockForCausalLM(cfg).eval()
    mem = model.model.layers[3].memory
    assert hasattr(mem, "null_bias")
    torch.nn.init.constant_(mem.read_scale, 0.8)
    torch.nn.init.normal_(mem.write_down_proj.weight, std=0.05)

    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    out1 = model(input_ids=ids, use_cache=True)
    next_id = ids[:, :1]

    with torch.no_grad():
        mem.null_bias.fill_(-2.0)
        _ = model(input_ids=next_id, past_key_values=out1.past_key_values, use_cache=True)
        null_w_low = float(mem._last_decode_null_weight.mean().item())

        mem.null_bias.fill_(2.0)
        _ = model(input_ids=next_id, past_key_values=out1.past_key_values, use_cache=True)
        null_w_high = float(mem._last_decode_null_weight.mean().item())

    assert null_w_high > null_w_low


def test_static_quota_topk_age_decay_and_feedback_rescoring():
    from modeling_edgerock import select_quota_topk

    # 6 candidates, capacity=4, quota_recent_slots=2
    # Positions 0..5; scores are highest at old positions (0, 1) and lowest at recent positions (4, 5)
    scores = torch.tensor([[[10.0, 9.0, 5.0, 4.0, 1.0, 0.5]]], dtype=torch.float32)
    positions = torch.tensor([[[0, 1, 2, 3, 4, 5]]], dtype=torch.long)
    references = torch.tensor([[[0, 1, 2, 3, 4, 5]]], dtype=torch.long)

    sel_s, sel_p, sel_r = select_quota_topk(scores, positions, references, capacity=4, quota_recent_slots=2)
    chosen_pos = set(sel_p[0, 0].tolist())
    # Must retain the 2 most recent positions (4, 5) AND the 2 highest-scoring remaining positions (0, 1)
    assert chosen_pos == {0, 1, 4, 5}
    assert len(chosen_pos) == 4

    # Backfill check when total valid candidates (3) < capacity (4)
    scores_short = torch.tensor([[[8.0, 2.0, 1.0, -math.inf, -math.inf]]], dtype=torch.float32)
    pos_short = torch.tensor([[[0, 1, 2, -1, -1]]], dtype=torch.long)
    ref_short = torch.tensor([[[0, 1, 2, -1, -1]]], dtype=torch.long)
    _, sel_p_short, _ = select_quota_topk(scores_short, pos_short, ref_short, capacity=4, quota_recent_slots=2)
    valid_chosen = [p for p in sel_p_short[0, 0].tolist() if p >= 0]
    assert set(valid_chosen) == {0, 1, 2}
    assert len(valid_chosen) == 3

    # End-to-end model with quota_recent_slots=2, age_decay_lambda=0.05, feedback_enabled=True
    cfg = make_tiny_config(
        capacity=4,
        max_commit_chunk=4,
        quota_recent_slots=2,
        age_decay_lambda=0.05,
        feedback_enabled=True,
    )
    model = EdgeRockForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    out = model(input_ids=ids, use_cache=True)
    for _ in range(4):
        out = model(input_ids=ids[:, :1], past_key_values=out.past_key_values, use_cache=True)
    state = out.past_key_values.layers[3].memory_state
    # IndependentMemoryState dataclass fields must remain exactly 9
    assert len(fields(IndependentMemoryState)) == 9
    assert hasattr(state, "_feedback_ema")
    # Recent committed tokens from positions 8..15 must occupy at least quota_recent_slots=2 slots
    recent_count = (state.positions[0, 0] >= 8).sum().item()
    assert recent_count >= 2


def test_block_end_contextual_admission():
    cfg = make_tiny_config(admission_timing="block_end", detach_scorer_input=False)
    model = EdgeRockForCausalLM(cfg).train()
    for idx in cfg.fixed_memory_swa_layers:
        torch.nn.init.normal_(model.model.layers[idx].memory.admission_up.weight, std=0.05)

    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    mem = model.model.layers[3].memory
    mem._capture_admission_scores = True
    out = model(input_ids=ids, use_cache=True)
    assert torch.isfinite(out.logits).all()
    assert mem._last_raw_scores is not None
    loss = mem._last_raw_scores.sum()
    loss.backward()
    assert mem.admission_down.weight.grad is not None
    assert torch.count_nonzero(mem.admission_down.weight.grad) > 0


def test_per_layer_heterogeneous_capacities_and_serving_adapters():
    from modeling_edgerock import make_capacity_schedule
    import vllm_edgerock
    from sglang_models import edgerock as sglang_edgerock

    cfg_4b = EdgeRockConfig.from_json_file(str(ROOT / "config.json"))
    for mode in ("uniform", "early_window_late_anchor", "late_window_early_anchor"):
        sched = make_capacity_schedule(cfg_4b, mode=mode)
        assert len(sched) == 8
        total_slots = sum(s["window"] + s["capacity"] + s["max_commit_chunk"] for s in sched.values())
        assert total_slots == 8 * (1024 + 1024 + 256)

    # Heterogeneous per-layer capacities on tiny model
    per_layer = {
        "3": {"window": 12, "capacity": 6, "max_commit_chunk": 4},
        "7": {"window": 20, "capacity": 10, "max_commit_chunk": 4},
    }
    cfg = make_tiny_config(per_layer_capacities=per_layer)
    assert cfg.has_experimental_memory_features() is True
    model = EdgeRockForCausalLM(cfg).eval()

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    assert cache.layers[3].sliding_window == 12
    assert cache.layers[7].sliding_window == 20
    assert cache.layers[3].memory_state.keys.shape[2] == 6
    assert cache.layers[7].memory_state.keys.shape[2] == 10

    dec = model(input_ids=ids[:, :1], past_key_values=cache, use_cache=True)
    assert torch.isfinite(dec.logits).all()

    # Serving adapter validation helpers
    # Uniform window with heterogeneous K_l is valid; heterogeneous W_l raises ValueError for uniform page-table engines
    with pytest.raises(ValueError, match="window"):
        vllm_edgerock.validate_serving_layer_specs(cfg)
    with pytest.raises(ValueError, match="window"):
        sglang_edgerock.validate_serving_layer_specs(cfg)

    cfg_uniform_w = make_tiny_config(
        per_layer_capacities={
            "3": {"window": 16, "capacity": 6, "max_commit_chunk": 4},
            "7": {"window": 16, "capacity": 10, "max_commit_chunk": 4},
        }
    )
    specs_vllm = vllm_edgerock.validate_serving_layer_specs(cfg_uniform_w)
    specs_sglang = sglang_edgerock.validate_serving_layer_specs(cfg_uniform_w)
    assert specs_vllm[3].capacity == 6 and specs_vllm[7].capacity == 10
    assert specs_sglang[3].capacity == 6 and specs_sglang[7].capacity == 10
