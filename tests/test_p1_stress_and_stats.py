from __future__ import annotations

import pytest


def test_seven_track_stress_suite_generation_and_scoring():
    from evaluation.stress_suite import (
        STRESS_TRACKS,
        generate_stress_suite,
        score_stress_sample,
    )

    assert set(STRESS_TRACKS) == {
        "multi_fact_density",
        "state_update_conflict",
        "salient_distractor_flood",
        "task_switch_revisit",
        "semantic_paraphrase",
        "unanswerable_abstention",
        "multimodal_slot_competition",
    }

    samples = generate_stress_suite(samples_per_track=2, seed=42)
    assert len(samples) == 7 * 2
    by_track = {}
    for item in samples:
        by_track.setdefault(item["track"], []).append(item)
        assert "sample_id" in item
        assert "context_id" in item
        assert "prompt" in item
        assert "reference_answer" in item
        assert "metadata" in item

    assert set(by_track.keys()) == set(STRESS_TRACKS)

    # 1. State update conflict: test latest value vs. stale value vs. unrelated wrong answer
    conflict_sample = by_track["state_update_conflict"][0]
    latest_ans = conflict_sample["reference_answer"]
    stale_ans = conflict_sample["metadata"]["stale_values"][0]

    res_latest = score_stress_sample(conflict_sample, f"<think>\nChecking history.\n</think>\n{latest_ans}")
    assert res_latest["score"] == 1.0
    assert res_latest["stale_value_error"] is False

    res_stale = score_stress_sample(conflict_sample, f"<think>\nOld value recalled.\n</think>\n{stale_ans}")
    assert res_stale["score"] == 0.0
    assert res_stale["stale_value_error"] is True

    # 2. Unanswerable abstention: test valid abstention vs. hallucinated value
    unans_sample = by_track["unanswerable_abstention"][0]
    res_abstain = score_stress_sample(unans_sample, "<think>\nNot in text.\n</think>\nUNANSWERABLE")
    assert res_abstain["score"] == 1.0
    assert res_abstain["hallucinated_on_unanswerable"] is False

    decoy = unans_sample["metadata"]["plausible_decoys"][0]
    res_halluc = score_stress_sample(unans_sample, f"<think>\nGuessing.\n</think>\n{decoy}")
    assert res_halluc["score"] == 0.0
    assert res_halluc["hallucinated_on_unanswerable"] is True


def test_cluster_bootstrap_and_paired_comparison():
    from evaluation.statistics import (
        cluster_bootstrap_ci,
        paired_cluster_bootstrap_ci,
        summarize_stress_results,
    )

    # 10 clusters, each with 4 correlated observations
    records_a = []
    records_b = []
    for cid in range(10):
        base_a = 1.0 if cid < 8 else 0.0
        base_b = 1.0 if cid < 4 else 0.0
        for qid in range(4):
            records_a.append(
                {
                    "context_id": f"ctx_{cid}",
                    "sample_id": f"ctx_{cid}_q_{qid}",
                    "track": "state_update_conflict",
                    "score": base_a,
                    "stale_value_error": base_a == 0.0,
                    "hallucinated_on_unanswerable": False,
                }
            )
            records_b.append(
                {
                    "context_id": f"ctx_{cid}",
                    "sample_id": f"ctx_{cid}_q_{qid}",
                    "track": "state_update_conflict",
                    "score": base_b,
                    "stale_value_error": base_b == 0.0,
                    "hallucinated_on_unanswerable": False,
                }
            )

    ci_a = cluster_bootstrap_ci(records_a, cluster_key="context_id", value_key="score", n_boot=500, seed=123)
    assert ci_a["n_clusters"] == 10
    assert ci_a["n_observations"] == 40
    assert ci_a["mean"] == pytest.approx(0.8, abs=1e-6)
    assert 0.45 <= ci_a["ci_lower"] <= 0.80 <= ci_a["ci_upper"] <= 1.0

    paired = paired_cluster_bootstrap_ci(
        records_a,
        records_b,
        cluster_key="context_id",
        value_key="score",
        n_boot=500,
        seed=123,
    )
    assert paired["n_shared_clusters"] == 10
    assert paired["mean_diff"] == pytest.approx(0.4, abs=1e-6)
    assert paired["ci_lower"] > 0.0
    assert paired["p_value_two_sided"] < 0.05

    summary = summarize_stress_results(records_a, n_boot=200, seed=123)
    assert "overall" in summary and "by_track" in summary
    track_stat = summary["by_track"]["state_update_conflict"]
    assert track_stat["score_ci"]["mean"] == pytest.approx(0.8, abs=1e-6)
    assert track_stat["stale_value_rate"] == pytest.approx(0.2, abs=1e-6)
