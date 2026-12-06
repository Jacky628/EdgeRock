from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from modeling_edgerock import EdgeRockForCausalLM

ROOT = Path(__file__).resolve().parents[1]


def make_tiny_config() -> EdgeRockConfig:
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
        independent_memory={
            "admission_rank": 16,
            "capacity": 4,
            "max_commit_chunk": 4,
            "writer_intermediate_size": 64,
        },
    )
    return EdgeRockConfig(**raw)


def test_memory_diagnostics_recorder_timeseries_and_lifecycle():
    from diagnostics.recorder import MemoryDiagnosticsRecorder

    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    for idx in cfg.fixed_memory_swa_layers:
        torch.nn.init.normal_(model.model.layers[idx].memory.admission_up.weight, std=0.05)
        torch.nn.init.constant_(model.model.layers[idx].memory.read_scale, 0.5)

    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    recorder = MemoryDiagnosticsRecorder(track_positions={1, 2, 5, 9})
    with recorder.attach(model):
        out = model(input_ids=input_ids, use_cache=True)
        next_tok = out.logits[:, -1:].argmax(-1)
        for _ in range(4):
            out = model(input_ids=next_tok, past_key_values=out.past_key_values, use_cache=True)

    summary = recorder.summary()
    assert set(summary["layers"].keys()) == {3, 7}
    for layer_idx in (3, 7):
        layer_data = summary["layers"][layer_idx]
        assert len(layer_data["commit_events"]) >= 1
        ev = layer_data["commit_events"][0]
        assert "threshold_tau" in ev
        assert "entry_rate" in ev
        assert "mean_anchor_age" in ev
        assert "group_jaccard_overlap" in ev

        assert len(layer_data["read_events"]) >= 1
        rv = layer_data["read_events"][-1]
        assert 0.0 <= rv["mean_null_attention_weight"] <= 1.0
        assert rv["pre_gate_norm"] >= 0.0
        assert rv["post_gate_norm"] >= 0.0

        lifecycle = layer_data["tracked_lifecycle"]
        assert 1 in lifecycle and 5 in lifecycle
        assert lifecycle[1]["entered_pending"] is True


def test_causal_interventions_and_variable_binding_attribution():
    from diagnostics.interventions import (
        MemoryInterventionSpec,
        apply_memory_interventions,
        format_binding_refresh_hint,
    )
    from diagnostics.variable_binding import (
        build_variable_binding_probe,
        run_variable_binding_attribution,
    )

    cfg = make_tiny_config()
    model = EdgeRockForCausalLM(cfg).eval()
    for idx in cfg.fixed_memory_swa_layers:
        torch.nn.init.normal_(model.model.layers[idx].memory.admission_up.weight, std=0.05)
        torch.nn.init.normal_(model.model.layers[idx].memory.write_down_proj.weight, std=0.05)
        torch.nn.init.constant_(model.model.layers[idx].memory.read_scale, 0.8)

    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))

    # 1. Force retain positions (oracle diagnostic)
    spec_retain = MemoryInterventionSpec(force_retain_positions={1, 2})
    assert spec_retain.is_oracle_diagnostic is True
    with apply_memory_interventions(model, spec_retain):
        out_retain = model(input_ids=input_ids, use_cache=True)
    state_retain = out_retain.past_key_values.layers[3].memory_state
    assert (state_retain.positions == 1).any()
    assert (state_retain.positions == 2).any()

    # 2. Mask source positions
    spec_mask = MemoryInterventionSpec(force_retain_positions={1, 2}, mask_source_positions={1, 2})
    with apply_memory_interventions(model, spec_mask):
        out_mask = model(input_ids=input_ids, use_cache=True)
    state_mask = out_mask.past_key_values.layers[3].memory_state
    pos1_slots = state_mask.positions == 1
    assert pos1_slots.any()
    assert torch.allclose(state_mask.keys[pos1_slots], torch.zeros_like(state_mask.keys[pos1_slots]))

    # 3. Read ablation (zero RMA output)
    spec_ablate = MemoryInterventionSpec(ablate_layers={3, 7})
    with apply_memory_interventions(model, spec_ablate):
        out_ablate = model(input_ids=input_ids, use_cache=False)
    assert torch.isfinite(out_ablate.logits).all()

    # 4. Refresh hint formatting
    hint = format_binding_refresh_hint({"x_0": "17", "y_0": "23"})
    assert "x_0 = 17" in hint and "y_0 = 23" in hint

    # 5. End-to-end variable binding probe and attribution matrix
    probe = build_variable_binding_probe(
        vocab_size=cfg.vocab_size,
        seq_len=16,
        binding_positions=(1, 2),
        target_token_id=42,
    )
    report = run_variable_binding_attribution(model, probe)
    assert report["failure_category"] in {
        "admission_failure",
        "write_representation_failure",
        "read_routing_failure",
        "read_gate_closed",
        "reasoning_utilization_failure",
        "insufficient_evidence",
        "correct",
    }
    assert report["interventions"]["force_retain"]["is_oracle_diagnostic"] is True


def test_benchmark_workloads_and_usage_md_alignment():
    from benchmark_workloads import build_benchmark_workload

    for mode in ("fixed_shared", "unique_prompts", "natural_stop", "mixed_length"):
        workload = build_benchmark_workload(
            mode=mode,
            batch_size=4,
            prefill_length=64,
            max_new_tokens=32,
            vocab_size=256,
            eos_token_ids=(248044, 248046),
            seed=123,
        )
        assert workload["mode"] == mode
        assert workload["input_ids"].shape[0] == 4
        assert workload["attention_mask"].shape == workload["input_ids"].shape
        if mode == "unique_prompts":
            assert not torch.equal(workload["input_ids"][0], workload["input_ids"][1])
        if mode == "natural_stop":
            assert len(workload["eos_token_ids"]) > 0
        if mode == "mixed_length":
            lengths = workload["attention_mask"].sum(dim=1).tolist()
            assert len(set(lengths)) > 1

    usage_text = (ROOT / "USAGE.md").read_text()
    assert "bf16_non_anchor" in usage_text
    assert "71.97 MiB" in usage_text or "71.96875 MiB" in usage_text
    assert "97.76 MiB" in usage_text
    assert "72.00 MiB" in usage_text or "72 MiB" in usage_text
