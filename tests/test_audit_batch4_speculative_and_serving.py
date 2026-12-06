from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import EdgeRockForCausalLM
from serving.prefix_cache import PrefixSnapshotCache
from serving.speculative import (
    ModelDraftProposer,
    TransactionalSpeculativeDecoder,
    audit_speculative_draft_support,
)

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
        vocab_size=64,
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


def test_mtp_audit_rejects_dangling_index_key_without_real_shard(tmp_path: Path):
    # Create a fake checkpoint dir with config declaring mtp_num_hidden_layers=1 and an index key pointing to a missing shard
    (tmp_path / "config.json").write_text((ROOT / "config.json").read_text())
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.layers.0.weight": "missing-shard.safetensors"}})
    )
    report = audit_speculative_draft_support(tmp_path)
    assert report["mtp_config_declared"] is True
    assert report["mtp_index_keys_present"] is True
    assert report["mtp_weights_present"] is False
    assert report["usable_builtin_mtp"] is False


def test_speculative_fast_commit_incremental_draft_and_proposed_vs_evaluated_metrics():
    torch.manual_seed(909)
    cfg = make_tiny_config()
    target_model = EdgeRockForCausalLM(cfg).eval()
    prompt_ids = torch.tensor([[2, 4, 6, 8, 10, 12]], dtype=torch.long)

    # 1. Exact self-draft with draft_k=3 over 8 tokens: must use fast_commits >= 1 and incremental draft cache (prefill_calls == 1)
    proposer = ModelDraftProposer(target_model)
    decoder = TransactionalSpeculativeDecoder(target_model, proposer, draft_k=3)
    res = decoder.generate(prompt_ids, max_new_tokens=8, temperature=0.0, presence_penalty=0.5)
    metrics = res["metrics"]
    assert metrics.fast_commits >= 1
    assert proposer.prefill_calls == 1
    assert metrics.proposed_draft_tokens >= metrics.evaluated_draft_tokens
    assert metrics.drafted_tokens == metrics.proposed_draft_tokens


def test_prefix_snapshot_cache_automatic_stride_saving():
    torch.manual_seed(808)
    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    full_ids = torch.randint(1, cfg.vocab_size, (1, 10))

    # With snapshot_stride=4, prefilling a 10-token sequence on miss must automatically save snapshots at 4, 8, and 10
    cache_store = PrefixSnapshotCache(max_snapshots=8, snapshot_stride=4, storage_device="cpu")
    with torch.no_grad():
        miss_res = cache_store.prefill_with_cache(model, full_ids)
        assert miss_res["cache_hit"] is False
        assert len(cache_store) >= 3

        # Now a new 9-token request sharing the first 8 tokens must hit the stride-8 boundary snapshot!
        branch_ids = torch.cat([full_ids[:, :8], torch.tensor([[33]], dtype=torch.long)], dim=1)
        hit_res = cache_store.prefill_with_cache(model, branch_ids)
        assert hit_res["cache_hit"] is True
        assert hit_res["hit_length"] == 8
        assert hit_res["saved_tokens"] == 8

        ref_branch = model(input_ids=branch_ids, use_cache=True)
        assert torch.allclose(hit_res["last_logits"], ref_branch.logits[:, -1:], atol=1e-5)
