from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from configuration_edgerock import EdgeRockConfig
from diagnostics.variable_binding import (
    build_variable_binding_probe,
    run_variable_binding_attribution,
    verify_attribution_under_injected_faults,
)
from modeling_edgerock import EdgeRockForCausalLM
import sglang_models.edgerock as sglang_edgerock
import vllm_edgerock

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


def test_variable_binding_four_injected_faults_attribution():
    torch.manual_seed(77)
    cfg = make_tiny_config(capacity=2, max_commit_chunk=4)
    model = EdgeRockForCausalLM(cfg).eval()
    probe = build_variable_binding_probe(
        vocab_size=cfg.vocab_size,
        seq_len=12,
        binding_positions=(1, 2),
        target_token_id=42,
        distractor_token_id=99,
    )
    fault_report = verify_attribution_under_injected_faults(model, probe)
    assert fault_report["admission_drop_fault"]["failure_category"] == "admission_failure"
    assert fault_report["zero_gate_fault"]["failure_category"] == "read_gate_closed"
    assert fault_report["kv_corruption_fault"]["failure_category"] == "write_representation_failure"
    assert fault_report["read_routing_fault"]["failure_category"] == "read_routing_failure"


def test_evaluate_and_score_stress_suite_end_to_end(tmp_path: Path):
    from evaluate import load_suite, score

    tasks = load_suite(ROOT, "stress", sources=["multi_fact_density", "unanswerable_abstention"], limit=2)
    assert len(tasks) == 4

    out_dir = tmp_path / "stress_eval"
    rank_dir = out_dir / "generated" / "rank-0"
    rank_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "suite": "stress",
        "expected": len(tasks),
        "sources": {"multi_fact_density": 2, "unanswerable_abstention": 2},
    }
    (out_dir / "PROTOCOL.json").write_text(json.dumps(protocol))

    # Write synthetic generated responses (1 correct and 1 prompt-echo per track)
    rows = []
    for idx, t in enumerate(tasks):
        if idx % 2 == 0:
            resp = f"</think>\n{t['reference_answer']}"
        else:
            resp = f"</think>\n{t['prompt']}"
        rows.append(
            {
                "attempt_id": t["attempt_id"],
                "source": t["source"],
                "sample_id": t["sample_id"],
                "context_id": t["context_id"],
                "track": t["track"],
                "prompt": t["prompt"],
                "reference_answer": t["reference_answer"],
                "metadata_json": json.dumps(t["metadata"]),
                "response_text": resp,
                "generated_tokens": 12,
                "cap_hit": False,
                "finished_by_eos": True,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), rank_dir / "part-00000.parquet")

    args = SimpleNamespace(model=ROOT, output=out_dir, suite="stress", sources=None, cpu_workers=2)
    score(args)

    res_file = out_dir / "RESULTS.json"
    assert res_file.exists()
    res = json.loads(res_file.read_text())
    assert res["status"] == "COMPLETE"
    assert res["suite"] == "stress"
    assert res["sources"]["multi_fact_density"]["score"] == pytest.approx(0.5)
    assert res["sources"]["unanswerable_abstention"]["score"] == pytest.approx(0.5)
    assert "confidence_interval" in res["sources"]["multi_fact_density"]


def test_serving_adapter_rejects_unsupported_experimental_combinations():
    cfg_block_end = make_tiny_config(admission_timing="block_end")
    with pytest.raises(ValueError, match="admission_timing"):
        vllm_edgerock.validate_serving_layer_specs(cfg_block_end)
    with pytest.raises(ValueError, match="admission_timing"):
        sglang_edgerock.validate_serving_layer_specs(cfg_block_end)

    cfg_feedback = make_tiny_config(feedback_enabled=True)
    with pytest.raises(ValueError, match="feedback_enabled"):
        vllm_edgerock.validate_serving_layer_specs(cfg_feedback)
    with pytest.raises(ValueError, match="feedback_enabled"):
        sglang_edgerock.validate_serving_layer_specs(cfg_feedback)
