"""Paired cluster bootstrap for multi-seed binary classification comparisons.

Zero-dependency pure-Python implementation using precomputed per-cluster confusion
counts so resampling scales in O(replicates * n_clusters) while remaining exact to
machine precision for both pooled instance-level and unweighted cluster-level
binary Macro-F1.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import random
import statistics
from typing import Any


def _validate_binary_int_sequence(values: Sequence[int], *, field: str) -> list[int]:
    out: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or item not in (0, 1):
            raise ValueError(f"{field} must contain binary integers 0 or 1")
        out.append(item)
    return out


def _macro_f1_from_counts(tn: int, fp: int, fn: int, tp: int) -> float:
    """Compute binary Macro-F1 across both classes {0, 1} with zero_division=0."""
    denom_pos = 2 * tp + fp + fn
    f1_pos = (2.0 * tp / denom_pos) if denom_pos > 0 else 0.0
    denom_neg = 2 * tn + fn + fp
    f1_neg = (2.0 * tn / denom_neg) if denom_neg > 0 else 0.0
    return 0.5 * (f1_neg + f1_pos)


def _confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[int, int, int, int]:
    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1:
            if yp == 1:
                tp += 1
            else:
                fn += 1
        else:
            if yp == 1:
                fp += 1
            else:
                tn += 1
    return tn, fp, fn, tp


def _linear_quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile matching numpy.quantile(..., method='linear')."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Binary Macro-F1 with both classes {0, 1} included even if one is absent."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must have the same nonzero length")
    yt = _validate_binary_int_sequence(y_true, field="y_true")
    yp = _validate_binary_int_sequence(y_pred, field="y_pred")
    tn, fp, fn, tp = _confusion_counts(yt, yp)
    return _macro_f1_from_counts(tn, fp, fn, tp)


def cluster_mean_macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    cluster_ids: Sequence[str],
) -> float:
    """Unweighted mean of per-cluster binary Macro-F1, retaining single-class clusters.

    Both binary classes are scored for every cluster; if a cluster has no examples
    of one class, that class receives F1 = 0.0.
    """
    if len(y_true) != len(y_pred) or len(y_true) != len(cluster_ids) or len(y_true) == 0:
        raise ValueError("y_true, y_pred, and cluster_ids must have the same nonzero length")
    yt = _validate_binary_int_sequence(y_true, field="y_true")
    yp = _validate_binary_int_sequence(y_pred, field="y_pred")

    rows_by_cluster: dict[str, list[int]] = defaultdict(list)
    for idx, cluster in enumerate(cluster_ids):
        rows_by_cluster[str(cluster)].append(idx)

    scores: list[float] = []
    for indices in rows_by_cluster.values():
        tn = fp = fn = tp = 0
        for idx in indices:
            if yt[idx] == 1:
                if yp[idx] == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                if yp[idx] == 1:
                    fp += 1
                else:
                    tn += 1
        scores.append(_macro_f1_from_counts(tn, fp, fn, tp))
    return float(sum(scores) / len(scores))


def paired_cluster_bootstrap(
    y_true: Sequence[int],
    cluster_ids: Sequence[str],
    predictions_by_seed: Mapping[str, Mapping[str, Sequence[int]]],
    *,
    row_ids: Sequence[str],
    prediction_row_ids_by_seed: Mapping[str, Mapping[str, Sequence[str]]],
    comparisons: Sequence[tuple[str, str]],
    replicates: int = 2_000,
    seed: int = 20261108,
) -> dict[str, Any]:
    """Estimate pooled instance-level and unweighted cluster-level condition deltas.

    In each bootstrap replicate, one multiset of clusters is sampled with replacement
    and shared across every training seed and experimental condition (paired design):

    - ``instance_level``: pools all rows in the resampled cluster multiset before
      computing binary Macro-F1.
    - ``cluster_level``: computes Macro-F1 per resampled cluster (e.g., per process
      model) and takes the unweighted mean across clusters.

    Condition deltas are averaged across training seeds within each replicate before
    computing percentile 95% confidence intervals.
    """
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if len(y_true) != len(cluster_ids) or len(y_true) == 0:
        raise ValueError("y_true and cluster_ids must have the same nonzero length")
    if len(row_ids) != len(y_true) or any(not isinstance(val, str) or not val for val in row_ids):
        raise ValueError("row_ids must be nonempty strings aligned with y_true")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("row_ids must be unique")
    if not predictions_by_seed:
        raise ValueError("at least one training seed is required")
    if not comparisons:
        raise ValueError("at least one condition comparison is required")
    if set(prediction_row_ids_by_seed) != set(predictions_by_seed):
        raise ValueError("prediction_row_ids_by_seed keys must match predictions_by_seed")

    y = _validate_binary_int_sequence(y_true, field="y_true")
    ref_row_ids = list(row_ids)

    conditions: set[str] | None = None
    preds: dict[str, dict[str, list[int]]] = {}
    for run_seed, cond_map in predictions_by_seed.items():
        names = set(cond_map)
        if not names:
            raise ValueError(f"at least one condition is required for seed {run_seed}")
        row_ids_by_cond = prediction_row_ids_by_seed[run_seed]
        if set(row_ids_by_cond) != names:
            raise ValueError(f"row IDs must be supplied for every condition in seed {run_seed}")
        if conditions is None:
            conditions = names
        elif names != conditions:
            raise ValueError("every seed must contain the same set of conditions")

        preds[run_seed] = {}
        for cond, values in cond_map.items():
            if list(row_ids_by_cond[cond]) != ref_row_ids:
                raise ValueError(f"prediction row order does not match row_ids for {run_seed}/{cond}")
            arr = _validate_binary_int_sequence(values, field=f"predictions[{run_seed}][{cond}]")
            if len(arr) != len(y):
                raise ValueError(f"prediction length mismatch for {run_seed}/{cond}")
            preds[run_seed][cond] = arr

    assert conditions is not None
    if any(left == right for left, right in comparisons):
        raise ValueError("a condition cannot be compared with itself")
    if len(set(comparisons)) != len(comparisons):
        raise ValueError("comparisons must be unique")
    for left, right in comparisons:
        if left not in conditions or right not in conditions:
            raise ValueError(f"unknown condition in comparison: ({left!r}, {right!r})")

    rows_by_cluster: dict[str, list[int]] = defaultdict(list)
    for idx, cluster in enumerate(cluster_ids):
        rows_by_cluster[str(cluster)].append(idx)
    sorted_clusters = sorted(rows_by_cluster)
    n_clusters = len(sorted_clusters)
    if n_clusters < 2:
        raise ValueError("at least two distinct clusters are required")

    # Precompute per-cluster confusion counts and per-cluster Macro-F1 for every (seed, condition).
    cluster_counts: dict[str, dict[str, list[tuple[int, int, int, int]]]] = {}
    cluster_f1s: dict[str, dict[str, list[float]]] = {}
    point_scores: dict[str, dict[str, dict[str, float]]] = {}

    for run_seed, cond_map in preds.items():
        cluster_counts[run_seed] = {}
        cluster_f1s[run_seed] = {}
        point_scores[run_seed] = {}
        for cond, pred in cond_map.items():
            counts_list: list[tuple[int, int, int, int]] = []
            f1_list: list[float] = []
            tot_tn = tot_fp = tot_fn = tot_tp = 0
            for cname in sorted_clusters:
                tn = fp = fn = tp = 0
                for idx in rows_by_cluster[cname]:
                    if y[idx] == 1:
                        if pred[idx] == 1:
                            tp += 1
                        else:
                            fn += 1
                    else:
                        if pred[idx] == 1:
                            fp += 1
                        else:
                            tn += 1
                counts_list.append((tn, fp, fn, tp))
                f1_list.append(_macro_f1_from_counts(tn, fp, fn, tp))
                tot_tn += tn
                tot_fp += fp
                tot_fn += fn
                tot_tp += tp
            cluster_counts[run_seed][cond] = counts_list
            cluster_f1s[run_seed][cond] = f1_list
            point_scores[run_seed][cond] = {
                "instance_level": _macro_f1_from_counts(tot_tn, tot_fp, tot_fn, tot_tp),
                "cluster_level": float(sum(f1_list) / n_clusters),
            }

    estimands = ("instance_level", "cluster_level")
    seed_keys = list(preds.keys())
    n_seeds = len(seed_keys)

    point_deltas: dict[str, dict[str, float]] = {
        est: {
            f"{left}-{right}": float(
                sum(
                    point_scores[s][left][est] - point_scores[s][right][est]
                    for s in seed_keys
                )
                / n_seeds
            )
            for left, right in comparisons
        }
        for est in estimands
    }

    delta_samples: dict[str, dict[str, list[float]]] = {
        est: {f"{left}-{right}": [] for left, right in comparisons}
        for est in estimands
    }

    rng = random.Random(seed)
    cond_list = sorted(conditions)
    for _ in range(replicates):
        sampled = [rng.randrange(n_clusters) for _ in range(n_clusters)]
        rep_sums: dict[str, dict[str, float]] = {
            est: {f"{left}-{right}": 0.0 for left, right in comparisons}
            for est in estimands
        }
        for run_seed in seed_keys:
            inst_scores: dict[str, float] = {}
            clust_scores: dict[str, float] = {}
            for cond in cond_list:
                counts_arr = cluster_counts[run_seed][cond]
                f1_arr = cluster_f1s[run_seed][cond]
                tn = fp = fn = tp = 0
                f1_sum = 0.0
                for c_idx in sampled:
                    ctn, cfp, cfn, ctp = counts_arr[c_idx]
                    tn += ctn
                    fp += cfp
                    fn += cfn
                    tp += ctp
                    f1_sum += f1_arr[c_idx]
                inst_scores[cond] = _macro_f1_from_counts(tn, fp, fn, tp)
                clust_scores[cond] = f1_sum / n_clusters

            for left, right in comparisons:
                name = f"{left}-{right}"
                rep_sums["instance_level"][name] += inst_scores[left] - inst_scores[right]
                rep_sums["cluster_level"][name] += clust_scores[left] - clust_scores[right]

        for est in estimands:
            for left, right in comparisons:
                name = f"{left}-{right}"
                delta_samples[est][name].append(rep_sums[est][name] / n_seeds)

    results: dict[str, Any] = {}
    for est in estimands:
        intervals: dict[str, Any] = {}
        for name, samples in delta_samples[est].items():
            ordered = sorted(samples)
            intervals[name] = {
                "estimate": point_deltas[est][name],
                "ci_95": [
                    _linear_quantile(ordered, 0.025),
                    _linear_quantile(ordered, 0.975),
                ],
                "replicates": replicates,
                "bootstrap_seed": seed,
            }

        seed_summary: dict[str, Any] = {}
        for cond in cond_list:
            vals = [point_scores[s][cond][est] for s in seed_keys]
            seed_summary[cond] = {
                "mean": float(sum(vals) / len(vals)),
                "sd": float(statistics.stdev(vals)) if len(vals) > 1 else None,
                "by_seed": {s: point_scores[s][cond][est] for s in seed_keys},
            }

        delta_seed_summary: dict[str, Any] = {}
        for left, right in comparisons:
            name = f"{left}-{right}"
            by_seed = {
                s: point_scores[s][left][est] - point_scores[s][right][est]
                for s in seed_keys
            }
            vals = list(by_seed.values())
            delta_seed_summary[name] = {
                "mean": float(sum(vals) / len(vals)),
                "sd": float(statistics.stdev(vals)) if len(vals) > 1 else None,
                "by_seed": by_seed,
            }

        results[est] = {
            "conditions": seed_summary,
            "deltas": intervals,
            "delta_by_seed": delta_seed_summary,
        }

    single_class_clusters = sum(
        1
        for cname in sorted_clusters
        if len({y[idx] for idx in rows_by_cluster[cname]}) < 2
    )

    return {
        "primary_estimand": "instance_level",
        "estimand_definitions": {
            "instance_level": "Binary Macro-F1 pooled over all rows in the resampled cluster multiset",
            "cluster_level": (
                "Unweighted mean of per-cluster binary Macro-F1; absent class in a cluster receives F1=0"
            ),
        },
        "cluster_count": n_clusters,
        "single_class_cluster_count": single_class_clusters,
        "row_ids_sha256": hashlib.sha256(
            json.dumps(ref_row_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "training_seeds": seed_keys,
        "estimands": results,
    }
