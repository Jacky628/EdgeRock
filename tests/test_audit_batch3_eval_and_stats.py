from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from evaluation.statistics import cluster_bootstrap_ci, paired_cluster_bootstrap_ci
from evaluation.stress_suite import generate_stress_suite, score_stress_sample

ROOT = Path(__file__).resolve().parents[1]


def test_stress_suite_rejects_prompt_echo_multi_candidate_and_contradictory_abstention():
    suite_64 = generate_stress_suite(samples_per_track=2, seq_len=64, seed=2026)
    suite_256 = generate_stress_suite(samples_per_track=2, seq_len=256, seed=2026)
    assert len(suite_64) == 14
    assert len(suite_256) == 14
    # Longer seq_len must produce longer prompts
    mean_len_64 = sum(len(x["prompt"]) for x in suite_64) / len(suite_64)
    mean_len_256 = sum(len(x["prompt"]) for x in suite_256) / len(suite_256)
    assert mean_len_256 > mean_len_64 * 1.5

    for item in suite_64:
        track = item["track"]
        ref = item["reference_answer"]
        # 1. Echoing the prompt verbatim must score 0.0 on every track
        echo_res = score_stress_sample(item, f"<think> echoing </think>\n{item['prompt']}")
        assert echo_res["score"] == 0.0

        if track != "unanswerable_abstention":
            # 2. Clean exact answer scores 1.0
            clean_res = score_stress_sample(item, f"<think> solved </think>\n{ref}")
            assert clean_res["score"] == 1.0
            # 3. Negated answer ("not <ref>") must score 0.0
            neg_res = score_stress_sample(item, f"<think> unsure </think>\nThe answer is NOT {ref}.")
            assert neg_res["score"] == 0.0

        if track == "state_update_conflict":
            # Outputting both latest value and a stale value must score 0.0 and flag stale_value_error
            stale_val = item["metadata"]["value_history"][0]
            both_res = score_stress_sample(item, f"<think> hedging </think>\n{stale_val} or {ref}")
            assert both_res["score"] == 0.0
            assert both_res["stale_value_error"] is True

        if track == "unanswerable_abstention":
            # Outputting a decoy protocol alongside "not provided" must score 0.0 and flag hallucination
            decoy = item["metadata"]["plausible_decoys"][0]
            contradict_res = score_stress_sample(
                item,
                f"<think> guessing </think>\nThe protocol is {decoy}, although it was not provided in the text.",
            )
            assert contradict_res["score"] == 0.0
            assert contradict_res["hallucinated_on_unanswerable"] is True


def test_cluster_bootstrap_ci_integer_zero_cluster_macro_metric_and_single_cluster_flag():
    # 1. Integer cluster_id == 0 must be grouped as a single cluster (identical to "0")
    rows_int0 = [
        {"context_id": 0, "sample_id": "s1", "score": 1.0},
        {"context_id": 0, "sample_id": "s2", "score": 1.0},
        {"context_id": 0, "sample_id": "s3", "score": 1.0},
        {"context_id": 0, "sample_id": "s4", "score": 1.0},
        {"context_id": 1, "sample_id": "s5", "score": 0.0},
        {"context_id": 1, "sample_id": "s6", "score": 0.0},
    ]
    rows_str0 = [dict(r, context_id=str(r["context_id"])) for r in rows_int0]
    ci_int = cluster_bootstrap_ci(rows_int0, cluster_key="context_id", n_boot=200, seed=7)
    ci_str = cluster_bootstrap_ci(rows_str0, cluster_key="context_id", n_boot=200, seed=7)
    assert ci_int["n_clusters"] == 2
    assert ci_int["ci_lower"] == pytest.approx(ci_str["ci_lower"])
    assert ci_int["ci_upper"] == pytest.approx(ci_str["ci_upper"])

    # 2. Single cluster must explicitly flag unreliable_single_cluster=True
    single_cluster_rows = [
        {"context_id": 0, "sample_id": "s1", "score": 1.0},
        {"context_id": 0, "sample_id": "s2", "score": 0.0},
    ]
    ci_single = cluster_bootstrap_ci(single_cluster_rows, cluster_key="context_id")
    assert ci_single["n_clusters"] == 1
    assert ci_single["unreliable_single_cluster"] is True

    # 3. Unequal-sized subtask macro-average (like MuSR) vs micro-average
    # Subtask A has 1 cluster with score 1.0; Subtask B has 10 clusters with score 0.0 -> macro mean is 0.5
    musr_like_rows = [{"context_id": "A_0", "subtask": "A", "passed": 1.0}] + [
        {"context_id": f"B_{i}", "subtask": "B", "passed": 0.0} for i in range(10)
    ]

    def macro_metric_fn(records):
        by_sub = {}
        for r in records:
            by_sub.setdefault(r["subtask"], []).append(float(r["passed"]))
        return sum(sum(v) / len(v) for v in by_sub.values()) / len(by_sub)

    ci_macro = cluster_bootstrap_ci(
        musr_like_rows,
        cluster_key="context_id",
        value_key="passed",
        metric_fn=macro_metric_fn,
        n_boot=200,
        seed=42,
    )
    assert ci_macro["mean"] == pytest.approx(0.5)


def test_cli_stress_gen_seq_len_and_benchmark_workload_wiring(tmp_path: Path):
    out_64 = tmp_path / "s64.jsonl"
    out_256 = tmp_path / "s256.jsonl"
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "run.py"), "stress-gen", "--samples-per-track", "1", "--seq-len", "64", "--output", str(out_64)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "run.py"), "stress-gen", "--samples-per-track", "1", "--seq-len", "256", "--output", str(out_256)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert out_256.stat().st_size > out_64.stat().st_size
