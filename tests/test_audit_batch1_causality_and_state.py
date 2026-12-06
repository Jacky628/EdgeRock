from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import (
    EdgeRockForCausalLM,
    FixedMemoryHybridDynamicCache,
    FixedMemorySlidingWindowLayer,
    IndependentMemoryState,
    make_capacity_schedule,
)
from serving.prefix_cache import PrefixCacheKey, PrefixSnapshotCache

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


def _init_nonzero_rma(model: EdgeRockForCausalLM) -> None:
    for idx in model.config.fixed_memory_swa_layers:
        m = model.model.layers[idx].memory
        torch.nn.init.normal_(m.write_down_proj.weight, std=0.08)
        torch.nn.init.normal_(m.admission_up.weight, std=0.25)
        torch.nn.init.constant_(m.read_scale, 0.85)


def test_block_end_admission_no_future_leak_and_chunk_decode_equivalence():
    torch.manual_seed(101)
    cfg = make_tiny_config(capacity=2, max_commit_chunk=4, admission_timing="block_end")
    model = EdgeRockForCausalLM(cfg).eval()
    _init_nonzero_rma(model)

    # 1. Causality test: prefill 3 tokens, then continue with 5 tokens that share the first 2 tokens (positions 3, 4)
    # and differ at positions 5, 6, 7. Outputs at positions 3 and 4 MUST NOT depend on tokens 5, 6, 7.
    prefix_3 = torch.tensor([[10, 20, 30]], dtype=torch.long)
    cont_a = torch.tensor([[40, 50, 61, 62, 63]], dtype=torch.long)
    cont_b = torch.tensor([[40, 50, 91, 92, 93]], dtype=torch.long)

    with torch.no_grad():
        cache_a = FixedMemoryHybridDynamicCache(cfg)
        _ = model(input_ids=prefix_3, past_key_values=cache_a, use_cache=True)
        out_a = model(input_ids=cont_a, past_key_values=cache_a, use_cache=True)

        cache_b = FixedMemoryHybridDynamicCache(cfg)
        _ = model(input_ids=prefix_3, past_key_values=cache_b, use_cache=True)
        out_b = model(input_ids=cont_b, past_key_values=cache_b, use_cache=True)

        assert torch.allclose(out_a.logits[:, :2], out_b.logits[:, :2], atol=1e-6)

        # 2. Chunking & single-token decode equivalence over 12 tokens (3 commit blocks of C=4)
        seq = torch.randint(0, cfg.vocab_size, (1, 12))
        out_full = model(input_ids=seq, use_cache=True)

        cache_chunks = FixedMemoryHybridDynamicCache(cfg)
        chunk_outs = []
        cursor = 0
        for c_len in (3, 5, 2, 2):
            sub = seq[:, cursor : cursor + c_len]
            cursor += c_len
            co = model(input_ids=sub, past_key_values=cache_chunks, use_cache=True)
            chunk_outs.append(co.logits)
        logits_chunks = torch.cat(chunk_outs, dim=1)

        cache_dec = FixedMemoryHybridDynamicCache(cfg)
        dec_outs = []
        for t in range(seq.shape[1]):
            do = model(input_ids=seq[:, t : t + 1], past_key_values=cache_dec, use_cache=True)
            dec_outs.append(do.logits)
        logits_dec = torch.cat(dec_outs, dim=1)

        assert torch.allclose(out_full.logits, logits_chunks, atol=1e-5)
        assert torch.allclose(out_full.logits, logits_dec, atol=1e-5)
        for idx in cfg.fixed_memory_swa_layers:
            s_full = out_full.past_key_values.layers[idx].memory_state
            s_chk = cache_chunks.layers[idx].memory_state
            s_dec = cache_dec.layers[idx].memory_state
            assert torch.equal(s_full.positions, s_chk.positions)
            assert torch.equal(s_full.positions, s_dec.positions)
            assert torch.allclose(s_full.scores, s_chk.scores, atol=1e-5)
            assert torch.allclose(s_full.scores, s_dec.scores, atol=1e-5)


def test_age_decay_and_feedback_chunk_invariance_and_state_ops():
    torch.manual_seed(202)
    # 1. age_decay_lambda chunk invariance across unaligned chunks [3, 5, 2, 6]
    cfg_age = make_tiny_config(capacity=4, max_commit_chunk=4, age_decay_lambda=0.25)
    model_age = EdgeRockForCausalLM(cfg_age).eval()
    _init_nonzero_rma(model_age)

    seq = torch.randint(0, cfg_age.vocab_size, (1, 16))
    with torch.no_grad():
        out_full = model_age(input_ids=seq, use_cache=True)

        cache_chk = FixedMemoryHybridDynamicCache(cfg_age)
        cursor = 0
        chk_logits = []
        for length in (3, 5, 2, 6):
            part = seq[:, cursor : cursor + length]
            cursor += length
            o = model_age(input_ids=part, past_key_values=cache_chk, use_cache=True)
            chk_logits.append(o.logits)
        logits_chk = torch.cat(chk_logits, dim=1)

        cache_dec = FixedMemoryHybridDynamicCache(cfg_age)
        dec_logits = []
        for t in range(16):
            o = model_age(input_ids=seq[:, t : t + 1], past_key_values=cache_dec, use_cache=True)
            dec_logits.append(o.logits)
        logits_dec = torch.cat(dec_logits, dim=1)

        for idx in cfg_age.fixed_memory_swa_layers:
            st_full = out_full.past_key_values.layers[idx].memory_state
            st_chk = cache_chk.layers[idx].memory_state
            st_dec = cache_dec.layers[idx].memory_state
            assert torch.equal(st_full.positions, st_chk.positions)
            assert torch.equal(st_full.positions, st_dec.positions)
            assert torch.allclose(st_full.scores, st_chk.scores, atol=1e-5)
            assert torch.allclose(st_full.scores, st_dec.scores, atol=1e-5)
        assert torch.allclose(out_full.logits, logits_chk, atol=1e-5)
        assert torch.allclose(out_full.logits, logits_dec, atol=1e-5)

    # 2. feedback_enabled chunk & decode equivalence + auxiliary state lifecycle
    cfg_fb = make_tiny_config(
        capacity=2,
        max_commit_chunk=4,
        feedback_enabled=True,
        feedback_alpha=0.6,
        feedback_beta=0.15,
    )
    model_fb = EdgeRockForCausalLM(cfg_fb).eval()
    _init_nonzero_rma(model_fb)

    seq_fb = torch.randint(0, cfg_fb.vocab_size, (1, 12))
    with torch.no_grad():
        fb_full = model_fb(input_ids=seq_fb, use_cache=True)
        fb_dec_cache = FixedMemoryHybridDynamicCache(cfg_fb)
        fb_dec_logits = []
        for t in range(12):
            o = model_fb(input_ids=seq_fb[:, t : t + 1], past_key_values=fb_dec_cache, use_cache=True)
            fb_dec_logits.append(o.logits)
        fb_dec_logits = torch.cat(fb_dec_logits, dim=1)

        for idx in cfg_fb.fixed_memory_swa_layers:
            s_f = fb_full.past_key_values.layers[idx].memory_state
            s_d = fb_dec_cache.layers[idx].memory_state
            assert torch.equal(s_f.positions, s_d.positions)
            assert torch.allclose(s_f.scores, s_d.scores, atol=1e-5)
            assert hasattr(s_f, "_feedback_ema") and hasattr(s_d, "_feedback_ema")
            assert torch.allclose(s_f._feedback_ema, s_d._feedback_ema, atol=1e-5)
        assert torch.allclose(fb_full.logits, fb_dec_logits, atol=1e-5)

        # Verify select / repeat / scatter_ / reset_ preserve and manage _feedback_ema
        st0 = fb_full.past_key_values.layers[3].memory_state
        st0._feedback_ema.fill_(0.42)
        rep = st0.repeat(3)
        assert rep._feedback_ema.shape[0] == 3
        assert torch.allclose(rep._feedback_ema, torch.full_like(rep._feedback_ema, 0.42))
        sel = rep.select(torch.tensor([2, 0]))
        assert sel._feedback_ema.shape[0] == 2
        rep.reset_(torch.tensor([1]))
        assert (rep._feedback_ema[1] == 0.0).all()
        assert (rep._feedback_ema[0] == 0.42).all()


def test_default_forward_does_not_retain_q_unrot_activation():
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        _ = model(input_ids=ids, use_cache=False)
    for idx in cfg.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        assert getattr(mem, "_last_q_unrot", None) is None


def test_prefix_cache_key_mask_weight_and_dtype_isolation():
    torch.manual_seed(303)
    cfg = make_tiny_config()
    model_a = EdgeRockForCausalLM(cfg).eval()
    model_b = EdgeRockForCausalLM(cfg).eval()
    _init_nonzero_rma(model_a)
    _init_nonzero_rma(model_b)

    ids = torch.randint(1, cfg.vocab_size, (1, 8))
    mask_full = torch.ones((1, 8), dtype=torch.long)
    mask_pad3 = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long)

    cache_store = PrefixSnapshotCache(max_snapshots=8, storage_device="cpu")
    with torch.no_grad():
        # 1. Same input_ids but different attention_mask must NOT collide
        res_full = cache_store.prefill_with_cache(model_a, ids, attention_mask=mask_full)
        res_pad3 = cache_store.prefill_with_cache(model_a, ids, attention_mask=mask_pad3)
        assert res_pad3["cache_hit"] is False
        assert int(res_pad3["cache"].layers[3].memory_state.total.item()) == 5
        ref_pad3 = model_a(input_ids=ids, attention_mask=mask_pad3, use_cache=True)
        assert torch.allclose(res_pad3["last_logits"], ref_pad3.logits[:, -1:], atol=1e-5)

        # 2. Different model weights with identical config must NOT hit model_a's cached snapshot
        res_b = cache_store.prefill_with_cache(model_b, ids, attention_mask=mask_full)
        assert res_b["cache_hit"] is False
        ref_b = model_b(input_ids=ids, attention_mask=mask_full, use_cache=True)
        assert torch.allclose(res_b["last_logits"], ref_b.logits[:, -1:], atol=1e-5)

        # 3. Model converted to bfloat16 must not hit float32 snapshot key
        model_a_bf16 = model_a.to(dtype=torch.bfloat16)
        res_bf16 = cache_store.prefill_with_cache(model_a_bf16, ids, attention_mask=mask_full)
        assert res_bf16["cache_hit"] is False


def test_prefix_snapshot_dtype_preservation_physical_ring_w_minus_1_and_hard_max_bytes():
    torch.manual_seed(404)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))

    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        # Ensure GDN recurrent_states is FP32 while weights/SWA are BF16
        out.past_key_values.layers[0].recurrent_states = out.past_key_values.layers[0].recurrent_states.float()
        orig_rec = out.past_key_values.layers[0].recurrent_states.clone()

        # Simulate physical ring of size W=8 on layer 3 where chronological last W-1=7 items are [2..8]
        swa_layer: FixedMemorySlidingWindowLayer = out.past_key_values.layers[3]
        w = swa_layer.sliding_window  # 8
        ring_k = torch.arange(w, dtype=torch.bfloat16).view(1, 1, w, 1).expand(1, 2, w, 16).clone()
        ring_v = ring_k.clone()
        ring_val = torch.ones((1, w), dtype=torch.bool)
        # If ring_index == 2, chronological order is [2, 3, 4, 5, 6, 7, 0, 1], and last W-1=7 items are [3, 4, 5, 6, 7, 0, 1]
        swa_layer.physical_ring_cuda_graph_update = True
        swa_layer._qwen35_swa_physical_ring_keys = ring_k
        swa_layer._qwen35_swa_physical_ring_values = ring_v
        swa_layer._qwen35_swa_physical_ring_valid = ring_val
        swa_layer._qwen35_swa_physical_ring_index = torch.tensor(2, dtype=torch.long)

        cache_store = PrefixSnapshotCache(max_snapshots=4, storage_device="cpu")
        key = PrefixCacheKey.from_tokens(ids[0], config=cfg)
        cache_store.put(key, out.past_key_values, seq_len=8, last_logits=out.logits[:, -1:])

        restored, _ = cache_store.restore(key, cfg, device="cpu", dtype=torch.bfloat16)
        assert restored.layers[0].recurrent_states.dtype == torch.float32
        assert torch.equal(restored.layers[0].recurrent_states, orig_rec)

        rest_swa: FixedMemorySlidingWindowLayer = restored.layers[3]
        assert rest_swa.keys.shape[-2] == w - 1
        expected_chron = torch.tensor([3, 4, 5, 6, 7, 0, 1], dtype=torch.bfloat16)
        assert torch.equal(rest_swa.keys[0, 0, :, 0], expected_chron)

        # Hard max_bytes enforcement: setting max_bytes=1 must not retain a 40KB snapshot
        tiny_budget_store = PrefixSnapshotCache(max_snapshots=4, max_bytes=1, storage_device="cpu")
        tiny_budget_store.put(key, out.past_key_values, seq_len=8)
        assert len(tiny_budget_store) == 0
        assert tiny_budget_store.total_bytes() == 0


def test_decode_torch_fallback_respects_state_indices():
    torch.manual_seed(505)
    cfg = make_tiny_config(capacity=4, max_commit_chunk=4, quota_recent_slots=1)
    model = EdgeRockForCausalLM(cfg).eval()
    _init_nonzero_rma(model)
    mem = model.model.layers[3].memory

    # Pool of 3 sequence slots, but decode batch has B=1 targeting slot index 2
    pool_state = IndependentMemoryState.empty(
        3,
        mem.groups,
        mem.capacity,
        mem.max_chunk,
        mem.dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    hidden = torch.randn(1, 1, cfg.hidden_size)
    cos = torch.ones(1, 1, cfg.head_dim // 2)
    sin = torch.zeros(1, 1, cfg.head_dim // 2)
    cache_layer = FixedMemorySlidingWindowLayer(cfg.fixed_memory_swa_window)
    cache_layer.memory_state = pool_state
    state_indices = torch.tensor([2], dtype=torch.long)

    with torch.no_grad():
        out = mem(hidden, (cos, sin), cache_layer=cache_layer, state_indices=state_indices)
        assert out.shape == (1, 1, cfg.hidden_size)
        assert int(pool_state.total[0].item()) == 0
        assert int(pool_state.total[1].item()) == 0
        assert int(pool_state.total[2].item()) == 1
        assert int(pool_state.count[2].item()) == 1
