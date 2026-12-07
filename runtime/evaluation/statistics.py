from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Any, Callable, Mapping, Sequence


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _resolve_cluster_id(row: Mapping[str, Any], cluster_key: str, fallback_idx: int) -> str:
    for key in (cluster_key, "question_id", "context_id", "sample_id"):
        val = row.get(key)
        if val is not None and val != "":
            return str(val)
    return f"row_{fallback_idx}"


def _resolve_numeric_value(row: Mapping[str, Any], value_key: str) -> float:
    if value_key in row and row[value_key] is not None:
        return float(row[value_key])
    for candidate in ("score", "passed", "correct", "strict_prompt_accuracy", "loose_prompt_accuracy"):
        if candidate in row and row[candidate] is not None:
            return float(row[candidate])
    raise KeyError(f"Record missing numeric value key {value_key!r}: {list(row.keys())}")


def cluster_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    *,
    cluster_key: str = "context_id",
    value_key: str = "score",
    strata_key: str | None = None,
    metric_fn: Callable[[Sequence[Mapping[str, Any]]], float] | None = None,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 20260923,
) -> dict[str, Any]:
    """Compute non-parametric cluster-level bootstrap confidence intervals.

    Resamples with replacement over clusters (`context_id` or `question_id`) so correlated
    sub-questions or repeated generation attempts within the same cluster are resampled together.
    If `metric_fn` is provided, both the point estimate and every bootstrap replicate evaluate
    `metric_fn(resampled_records)`, guaranteeing exact consistency with macro/micro benchmark metrics.
    """
    description = {"cluster_key": cluster_key, "weighting": "metric_callback" if metric_fn else "observation",
                   "point_metric": getattr(metric_fn, "__name__", value_key), "strata_key": strata_key}
    if not records:
        return {**description, "estimable": False,
            "mean": None,
            "std_error": None,
            "ci_lower": None,
            "ci_upper": None,
            "n_clusters": 0,
            "n_observations": 0,
            "unreliable_single_cluster": True,
        }

    cluster_rows: dict[str, list[Mapping[str, Any]]] = {}
    clusters: dict[str, list[float]] = {}
    all_values: list[float] = []
    for idx, row in enumerate(records):
        cid = _resolve_cluster_id(row, cluster_key, idx)
        cluster_rows.setdefault(cid, []).append(row)
        if metric_fn is None:
            val = _resolve_numeric_value(row, value_key)
            clusters.setdefault(cid, []).append(val)
            all_values.append(val)

    cluster_ids = sorted(cluster_rows.keys())
    n_clusters = len(cluster_ids)
    n_obs = len(records)
    point_mean = float(metric_fn(records)) if metric_fn is not None else float(sum(all_values) / max(1, n_obs))

    if n_clusters <= 1 or n_boot <= 0:
        return {**description, "estimable": False,
            "mean": point_mean,
            "std_error": 0.0,
            "ci_lower": point_mean,
            "ci_upper": point_mean,
            "n_clusters": n_clusters,
            "n_observations": n_obs,
            "unreliable_single_cluster": n_clusters <= 1,
        }

    rng = random.Random(int(seed))
    boot_means: list[float] = []

    strata = defaultdict(list)
    for cid in cluster_ids:
        part = cluster_rows[cid]
        if strata_key and any(r[strata_key] != part[0][strata_key] for r in part):
            raise ValueError("A resampling cluster spans multiple strata")
        strata[part[0][strata_key] if strata_key else None].append(cid)
    if all(len(ids) <= 1 for ids in strata.values()):
        return {**description, "estimable": False,
            "mean": point_mean,
            "std_error": 0.0,
            "ci_lower": point_mean,
            "ci_upper": point_mean,
            "n_clusters": n_clusters,
            "n_observations": n_obs,
            "unreliable_single_cluster": True,
        }
    cluster_sums = {cid: sum(vals) for cid, vals in clusters.items()}
    for _ in range(int(n_boot)):
        sampled = [cid for ids in strata.values() for cid in rng.choices(ids, k=len(ids))]
        if metric_fn is None:
            boot_means.append(sum(cluster_sums[cid] for cid in sampled) /
                              sum(len(cluster_rows[cid]) for cid in sampled))
        else:
            boot_means.append(float(metric_fn([row for cid in sampled for row in cluster_rows[cid]])))

    boot_means.sort()
    alpha = 1.0 - float(ci)
    ci_lower = _quantile(boot_means, alpha / 2.0)
    ci_upper = _quantile(boot_means, 1.0 - alpha / 2.0)
    boot_avg = sum(boot_means) / len(boot_means)
    std_err = math.sqrt(sum((x - boot_avg) ** 2 for x in boot_means) / max(1, len(boot_means) - 1))

    return {**description, "estimable": True,
        "mean": point_mean,
        "std_error": float(std_err),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "n_clusters": n_clusters,
        "n_observations": n_obs,
        "unreliable_single_cluster": False,
    }


def paired_cluster_bootstrap_ci(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    cluster_key: str = "context_id",
    value_key: str = "score",
    strata_key: str | None = None,
    metric_fn: Callable[[Sequence[Mapping[str, Any]]], float] | None = None,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 20260923,
) -> dict[str, Any]:
    """Apply the same metric to each system and draw identical clusters for both."""
    def index(rows):
        groups = defaultdict(list)
        identities = Counter()
        for row in rows:
            cid = row.get(cluster_key)
            if cid is None or cid == "":
                raise ValueError(f"Paired comparisons require a stable {cluster_key}")
            groups[cid].append(row)
            identity = tuple(row.get(k) for k in ("source", "question_id", "source_sample_id", "sample_id",
                                                   "variant", "sample_index"))
            identities[(cid, identity)] += 1
        return groups, identities

    a, ids_a = index(records_a)
    b, ids_b = index(records_b)
    shared = a.keys() & b.keys()
    matched = (ids_a & ids_b).total()
    union = (ids_a | ids_b).total()
    coverage = matched / union if union else 0.0
    result = dict(cluster_key=cluster_key, strata_key=strata_key, weighting="metric_callback" if metric_fn else "observation",
                  point_metric=getattr(metric_fn, "__name__", value_key), n_shared_clusters=len(shared),
                  n_clusters_a=len(a), n_clusters_b=len(b), n_observations_a=len(records_a),
                  n_observations_b=len(records_b), n_matched_observations=matched, pair_coverage=coverage,
                  unreliable_single_cluster=len(shared)<=1, estimable=False,
                  mean_diff=None, std_error=None, ci_lower=None, ci_upper=None, p_value_two_sided=None)
    if coverage != 1:
        return dict(result, reason="incomplete_pair_coverage")
    def metric(rows):
        if metric_fn is not None:
            return float(metric_fn(rows))
        return sum(_resolve_numeric_value(row, value_key) for row in rows) / len(rows)
    point = metric(records_a) - metric(records_b)
    result["mean_diff"] = point
    if len(shared) <= 1 or n_boot <= 0:
        return dict(result, reason="insufficient_clusters_or_draws")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for key in sorted(shared, key=str):
        rows = a[key] + b[key]
        if strata_key and any(row[strata_key] != rows[0][strata_key] for row in rows):
            raise ValueError("A paired cluster spans multiple strata")
        strata[rows[0][strata_key] if strata_key else None].append(key)
    if all(len(ids) <= 1 for ids in strata.values()):
        return dict(result, reason="no_within_stratum_variation", unreliable_single_cluster=True)
    draws = []
    for _ in range(n_boot):
        sampled = [cid for ids in strata.values() for cid in rng.choices(ids, k=len(ids))]
        draws.append(metric([row for key in sampled for row in a[key]])
                     - metric([row for key in sampled for row in b[key]]))
    draws.sort()
    alpha = (1 - ci) / 2
    avg = sum(draws) / len(draws)
    return dict(result, estimable=True, ci_lower=_quantile(draws, alpha), ci_upper=_quantile(draws, 1-alpha),
                std_error=math.sqrt(sum((d-avg)**2 for d in draws) / max(1, len(draws)-1)),
                p_value_two_sided=min(1.0, 2*min(sum(d <= 0 for d in draws), sum(d >= 0 for d in draws))/len(draws)))


def summarize_stress_results(
    records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 20260923,
) -> dict[str, Any]:
    """Aggregate stress-suite results overall and per track with cluster-bootstrap CIs."""
    overall_ci = cluster_bootstrap_ci(records, cluster_key="context_id", value_key="score", n_boot=n_boot, seed=seed)
    by_track_rows: dict[str, list[Mapping[str, Any]]] = {}
    for row in records:
        by_track_rows.setdefault(str(row.get("track", "unknown")), []).append(row)

    by_track: dict[str, Any] = {}
    for track, rows in sorted(by_track_rows.items()):
        score_ci = cluster_bootstrap_ci(rows, cluster_key="context_id", value_key="score", n_boot=n_boot, seed=seed)
        stale_rate = sum(1.0 if r.get("stale_value_error") else 0.0 for r in rows) / max(1, len(rows))
        if any("answerable" in r or "reference_answer" in r for r in rows):
            unans = [
                r
                for r in rows
                if (r.get("answerable") is False) or (str(r.get("reference_answer", "")) == "UNANSWERABLE")
            ]
            halluc_rate: float | None = (
                sum(1.0 if r.get("hallucinated_on_unanswerable") else 0.0 for r in unans) / len(unans)
                if unans
                else None
            )
        else:
            halluc_rate = sum(1.0 if r.get("hallucinated_on_unanswerable") else 0.0 for r in rows) / max(1, len(rows))
        by_track[track] = {
            "score_ci": score_ci,
            "stale_value_rate": float(stale_rate),
            "hallucination_rate": None if halluc_rate is None else float(halluc_rate),
            "n_samples": len(rows),
        }

    return {
        "overall": overall_ci,
        "by_track": by_track,
    }
