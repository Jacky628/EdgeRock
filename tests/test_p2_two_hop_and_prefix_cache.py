from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import EdgeRockForCausalLM, FixedMemoryLinearAttentionLayer, FixedMemorySlidingWindowLayer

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


def test_conditional_two_hop_read_prefill_and_decode():
    torch.manual_seed(42)
    cfg_single = make_tiny_config(two_hop_enabled=False)
    cfg_two_hop = make_tiny_config(
        two_hop_enabled=True,
        two_hop_rank=16,
        two_hop_init_eta=0.5,
        two_hop_init_gamma=0.0,
        two_hop_layers=[7],
    )
    assert cfg_two_hop.get_layer_memory_spec(3).two_hop is False
    assert cfg_two_hop.get_layer_memory_spec(7).two_hop is True

    model_single = EdgeRockForCausalLM(cfg_single).eval()
    for idx in (3, 7):
        m = model_single.model.layers[idx].memory
        torch.nn.init.normal_(m.write_down_proj.weight, std=0.05)
        torch.nn.init.normal_(m.admission_up.weight, std=0.05)
        torch.nn.init.constant_(m.read_scale, 0.8)

    model = EdgeRockForCausalLM(cfg_two_hop).eval()
    model.load_state_dict(model_single.state_dict(), strict=False)
    mem3 = model.model.layers[3].memory
    mem7 = model.model.layers[7].memory
    assert not hasattr(mem3, "two_hop_down")
    assert hasattr(mem7, "two_hop_down") and hasattr(mem7, "two_hop_up")
    torch.nn.init.normal_(mem7.two_hop_down.weight, std=0.08)
    torch.nn.init.normal_(mem7.two_hop_up.weight, std=0.08)

    ids = torch.randint(0, cfg_two_hop.vocab_size, (2, 10))
    with torch.no_grad():
        # 1. With gamma == 0, two-hop must match single-hop exactly
        out_single = model_single(input_ids=ids, use_cache=True)
        out_gamma0 = model(input_ids=ids, use_cache=True)
        assert torch.allclose(out_gamma0.logits, out_single.logits, atol=1e-6)

        # 2. With gamma != 0, two-hop changes output after first commit (t >= 4) and commits once per token
        mem7.two_hop_gamma.fill_(0.6)
        out_seq = model(input_ids=ids, use_cache=True)
        assert torch.isfinite(out_seq.logits).all()
        assert not torch.allclose(out_seq.logits[:, 4:], out_single.logits[:, 4:], atol=1e-4)
        assert (out_seq.past_key_values.layers[7].memory_state.total == 10).all()

        # 3. Sequence prefill must match token-by-token decode across commit boundaries
        step_logits = []
        cache_dec = None
        for t in range(ids.shape[1]):
            step_out = model(input_ids=ids[:, t : t + 1], past_key_values=cache_dec, use_cache=True)
            cache_dec = step_out.past_key_values
            step_logits.append(step_out.logits)
        logits_dec = torch.cat(step_logits, dim=1)
        assert torch.allclose(out_seq.logits, logits_dec, atol=1e-5)
        assert (cache_dec.layers[7].memory_state.total == 10).all()


def test_full_hybrid_prefix_snapshot_cache_bitwise_equivalence_and_boundary_omission():
    from serving.prefix_cache import PrefixCacheKey, PrefixSnapshotCache

    torch.manual_seed(123)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    for idx in cfg.fixed_memory_swa_layers:
        m = model.model.layers[idx].memory
        torch.nn.init.normal_(m.write_down_proj.weight, std=0.05)
        torch.nn.init.normal_(m.admission_up.weight, std=0.05)
        torch.nn.init.constant_(m.read_scale, 0.7)

    # Full sequence of length 12; max_commit_chunk C = 4
    full_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    boundary_lengths = [3, 4, 5, 7, 8, 9]  # C-1, C, C+1, 2C-1, 2C, 2C+1

    with torch.no_grad():
        out_full = model(input_ids=full_ids, use_cache=True)
        next_1 = out_full.logits[:, -1:].argmax(-1)
        dec1_full = model(input_ids=next_1, past_key_values=out_full.past_key_values, use_cache=True)
        next_2 = dec1_full.logits[:, -1:].argmax(-1)
        dec2_full = model(input_ids=next_2, past_key_values=dec1_full.past_key_values, use_cache=True)

        cache_store = PrefixSnapshotCache(max_snapshots=8, storage_device="cpu")
        for prefix_len in boundary_lengths:
            prefix_ids = full_ids[:, :prefix_len]
            suffix_ids = full_ids[:, prefix_len:]
            out_prefix = model(input_ids=prefix_ids, use_cache=True)
            key = PrefixCacheKey.from_tokens(prefix_ids[0].tolist(), config=cfg, model=model)
            snap = cache_store.put(
                key,
                out_prefix.past_key_values,
                seq_len=prefix_len,
                last_logits=out_prefix.logits[:, -1:],
            )
            assert snap.pending_omitted is (prefix_len % 4 == 0)
            assert snap.nbytes() > 0

            restored_cache, meta = cache_store.restore(key, cfg, device=full_ids.device, dtype=torch.float32)
            assert meta["seq_len"] == prefix_len
            out_suffix = model(input_ids=suffix_ids, past_key_values=restored_cache, use_cache=True)
            assert torch.allclose(out_suffix.logits, out_full.logits[:, prefix_len:], atol=1e-5)

            dec1_restored = model(input_ids=next_1, past_key_values=out_suffix.past_key_values, use_cache=True)
            dec2_restored = model(input_ids=next_2, past_key_values=dec1_restored.past_key_values, use_cache=True)
            assert torch.allclose(dec1_restored.logits, dec1_full.logits, atol=1e-5)
            assert torch.allclose(dec2_restored.logits, dec2_full.logits, atol=1e-5)

            # Check state equivalence after full sequence + 2 decode steps
            for layer_full, layer_rest in zip(dec2_full.past_key_values.layers, dec2_restored.past_key_values.layers):
                if isinstance(layer_full, FixedMemoryLinearAttentionLayer):
                    assert torch.allclose(layer_full.conv_states, layer_rest.conv_states, atol=1e-5)
                    assert torch.allclose(layer_full.recurrent_states, layer_rest.recurrent_states, atol=1e-5)
                elif isinstance(layer_full, FixedMemorySlidingWindowLayer):
                    assert torch.allclose(layer_full.keys, layer_rest.keys, atol=1e-5)
                    assert torch.allclose(layer_full.values, layer_rest.values, atol=1e-5)
                    assert torch.equal(layer_full.valid, layer_rest.valid)
                    assert torch.allclose(layer_full.memory_state.keys, layer_rest.memory_state.keys, atol=1e-5)
                    assert torch.allclose(layer_full.memory_state.values, layer_rest.memory_state.values, atol=1e-5)
                    assert torch.equal(layer_full.memory_state.positions, layer_rest.memory_state.positions)
                    assert torch.equal(layer_full.memory_state.count, layer_rest.memory_state.count)
                    assert torch.equal(layer_full.memory_state.total, layer_rest.memory_state.total)

        # Divergent continuations from shared prefix L_p = 8 without mutating cached snapshot
        key8 = PrefixCacheKey.from_tokens(full_ids[0, :8].tolist(), config=cfg, model=model)
        cont_a = torch.randint(0, cfg.vocab_size, (1, 4))
        cont_b = torch.randint(0, cfg.vocab_size, (1, 4))
        cache_a, _ = cache_store.restore(key8, cfg, device=full_ids.device, dtype=torch.float32)
        out_a = model(input_ids=cont_a, past_key_values=cache_a, use_cache=True)
        cache_b, _ = cache_store.restore(key8, cfg, device=full_ids.device, dtype=torch.float32)
        out_b = model(input_ids=cont_b, past_key_values=cache_b, use_cache=True)
        ref_a = model(input_ids=torch.cat([full_ids[:, :8], cont_a], dim=1), use_cache=True)
        ref_b = model(input_ids=torch.cat([full_ids[:, :8], cont_b], dim=1), use_cache=True)
        assert torch.allclose(out_a.logits, ref_a.logits[:, 8:], atol=1e-5)
        assert torch.allclose(out_b.logits, ref_b.logits[:, 8:], atol=1e-5)

        # Exact prefix hit via prefill_with_cache (L == L_p = 8)
        hit_res = cache_store.prefill_with_cache(model, full_ids[:, :8])
        assert hit_res["cache_hit"] is True
        assert hit_res["saved_tokens"] == 8
        assert torch.allclose(hit_res["last_logits"], out_full.logits[:, 7:8], atol=1e-5)

        # 4D MRoPE position_ids snapshot & continuation
        pos_4d = torch.arange(12, dtype=torch.long).view(1, 1, 12).expand(4, 1, 12).contiguous()
        out_full_4d = model(input_ids=full_ids, position_ids=pos_4d, use_cache=True)
        out_pref_4d = model(input_ids=full_ids[:, :8], position_ids=pos_4d[:, :, :8], use_cache=True)
        key_4d = PrefixCacheKey.from_tokens(
            full_ids[0, :8].tolist(),
            config=cfg,
            position_mode="4d_mrope",
            position_ids=pos_4d[:, :, :8],
        )
        cache_store.put(
            key_4d,
            out_pref_4d.past_key_values,
            seq_len=8,
            last_logits=out_pref_4d.logits[:, -1:],
            next_position_ids=pos_4d[:, :, 8:9],
        )
        rest_4d, meta_4d = cache_store.restore(key_4d, cfg, device=full_ids.device, dtype=torch.float32)
        assert meta_4d["next_position_ids"] is not None
        out_suf_4d = model(
            input_ids=full_ids[:, 8:],
            position_ids=pos_4d[:, :, 8:],
            past_key_values=rest_4d,
            use_cache=True,
        )
        assert torch.allclose(out_suf_4d.logits, out_full_4d.logits[:, 8:], atol=1e-5)
