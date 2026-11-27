"""Multi-seed collapse, probability-ranking, and paired-arm diagnostics.

Separates three diagnostic dimensions that should never be conflated when auditing
fine-tuned multilingual classifiers across random seeds:

1. Prediction concentration (``near_single_class``) vs. probability ranking
   (``AUROC``: ``inverted_ranking``, ``near_random_ranking``, ``above_chance_ranking``).
2. Training-curve diagnostic ``flat_train_loss`` (whether every completed epoch stays
   within a tight tolerance of ``ln 2``), reported strictly separately from validation
   output diagnostics.
3. Paired-seed accounting that retains asymmetric complete pairs (e.g., baseline
   collapsed while treatment learned) in the main summary table and separates
   discovery/exploratory seeds from confirmatory replication seeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import statistics
from typing import Any

DEFAULT_CONDITIONS: tuple[str, ...] = ("C0", "C1", "C3")
NEAR_SINGLE_CLASS_SHARE: float = 0.99
NEAR_CONSTANT_F1_TOLERANCE: float = 0.01
FLAT_TRAIN_LOSS_TOLERANCE: float = 0.005
AUROC_RANDOM_HALF_WIDTH: float = 0.05
BALANCED_BINARY_CONSTANT_F1: float = 1.0 / 3.0


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def compute_predicted_class_entropy_bits(share_class_one: float) -> float:
    """Binary Shannon entropy in bits for a predicted class share in [0, 1]."""
    p = max(0.0, min(1.0, float(share_class_one)))
    return float(-sum(q * math.log2(q) for q in (p, 1.0 - p) if q > 0.0))


def compute_flat_train_loss(
    epochs: Sequence[Mapping[str, Any]] | None,
    *,
    tolerance: float = FLAT_TRAIN_LOSS_TOLERANCE,
) -> bool | None:
    """Return True iff every completed epoch has ``|train_loss - ln(2)| < tolerance``."""
    if not epochs:
        return None
    ln2 = math.log(2.0)
    values: list[float] = []
    for ep in epochs:
        if not isinstance(ep, Mapping) or not _is_finite_number(ep.get("train_loss")):
            return None
        values.append(float(ep["train_loss"]))
    return all(abs(v - ln2) < tolerance for v in values)


def classify_cell_output(
    *,
    macro_f1: float,
    predicted_majority_share: float,
    auroc: float | None,
    constant_baseline_macro_f1: float = BALANCED_BINARY_CONSTANT_F1,
    accuracy: float | None = None,
    predicted_class_entropy_bits: float | None = None,
    near_single_class_share: float = NEAR_SINGLE_CLASS_SHARE,
    constant_f1_tolerance: float = NEAR_CONSTANT_F1_TOLERANCE,
    auroc_random_half_width: float = AUROC_RANDOM_HALF_WIDTH,
) -> dict[str, Any]:
    """Classify one evaluation cell along orthogonal concentration and ranking axes."""
    if not _is_finite_number(macro_f1) or not _is_finite_number(predicted_majority_share):
        raise ValueError("macro_f1 and predicted_majority_share must be finite numbers")
    if not (0.0 <= float(predicted_majority_share) <= 1.0):
        raise ValueError(f"predicted_majority_share must be in [0, 1], got {predicted_majority_share!r}")
    if not (0.0 < auroc_random_half_width < 0.5):
        raise ValueError(f"auroc_random_half_width must be in (0, 0.5), got {auroc_random_half_width!r}")

    f1 = float(macro_f1)
    maj = float(predicted_majority_share)
    const_f1 = float(constant_baseline_macro_f1)
    is_near_single_class = (maj >= near_single_class_share) and ((f1 - const_f1) <= constant_f1_tolerance)
    output_concentration = "near_single_class" if is_near_single_class else "not_near_single_class"

    auroc_val: float | None = float(auroc) if _is_finite_number(auroc) else None
    low_bound = 0.5 - auroc_random_half_width
    high_bound = 0.5 + auroc_random_half_width

    if auroc_val is None:
        ranking_behavior = "missing_auroc"
    elif auroc_val < low_bound:
        ranking_behavior = "inverted_ranking"
    elif auroc_val <= high_bound:
        ranking_behavior = "near_random_ranking"
    else:
        ranking_behavior = "above_chance_ranking"

    if ranking_behavior == "inverted_ranking":
        cell_status = "inverted_ranking"
    elif ranking_behavior == "missing_auroc":
        cell_status = "unclassified_missing_auroc"
    elif is_near_single_class and ranking_behavior == "near_random_ranking":
        cell_status = "near_single_class_near_random"
    elif is_near_single_class and ranking_behavior == "above_chance_ranking":
        cell_status = "near_single_class_above_chance_ranking"
    elif not is_near_single_class and ranking_behavior == "near_random_ranking":
        cell_status = "near_random_ranking"
    else:
        cell_status = "learned_signal"

    return {
        "continuous_metrics": {
            "macro_f1": f1,
            "constant_baseline_macro_f1": const_f1,
            "macro_f1_above_constant": f1 - const_f1,
            "accuracy": float(accuracy) if _is_finite_number(accuracy) else None,
            "predicted_majority_share": maj,
            "predicted_class_entropy_bits": (
                float(predicted_class_entropy_bits)
                if _is_finite_number(predicted_class_entropy_bits)
                else None
            ),
            "auroc": auroc_val,
        },
        "output_concentration": output_concentration,
        "ranking_behavior": ranking_behavior,
        "cell_output_status": cell_status,
    }


def summarize_arm_diagnostics(
    *,
    arm: str,
    cells_by_condition: Mapping[str, Mapping[str, Any]] | None,
    epochs: Sequence[Mapping[str, Any]] | None = None,
    technical_failure_reason: str | None = None,
    required_conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> dict[str, Any]:
    """Summarize one arm across conditions separately from training-loss flatness."""
    flat_loss = compute_flat_train_loss(epochs)
    final_train_loss = None
    epochs_completed = len(epochs) if epochs is not None else 0
    if epochs and isinstance(epochs[-1], Mapping) and _is_finite_number(epochs[-1].get("train_loss")):
        final_train_loss = float(epochs[-1]["train_loss"])

    if technical_failure_reason is not None or not isinstance(cells_by_condition, Mapping):
        return {
            "arm": arm,
            "arm_output_summary": "missing_or_technical_failure",
            "technical_failure_reason": technical_failure_reason or "missing_arm_outputs",
            "per_condition_status": {c: "missing" for c in required_conditions},
            "learned_conditions": [],
            "non_learning_conditions": [],
            "has_inverted_ranking": False,
            "cells": {},
            "training_diagnostics": {
                "flat_train_loss": flat_loss,
                "epochs_completed": epochs_completed,
                "final_train_loss": final_train_loss,
            },
        }

    missing_conds = [c for c in required_conditions if c not in cells_by_condition]
    if missing_conds:
        return {
            "arm": arm,
            "arm_output_summary": "missing_or_technical_failure",
            "technical_failure_reason": f"missing_conditions:{','.join(missing_conds)}",
            "per_condition_status": {
                c: (str(cells_by_condition[c]["cell_output_status"]) if c in cells_by_condition else "missing")
                for c in required_conditions
            },
            "learned_conditions": [
                c
                for c in required_conditions
                if c in cells_by_condition and cells_by_condition[c]["cell_output_status"] == "learned_signal"
            ],
            "non_learning_conditions": [
                c
                for c in required_conditions
                if c in cells_by_condition and cells_by_condition[c]["cell_output_status"] != "learned_signal"
            ],
            "has_inverted_ranking": any(
                cells_by_condition[c]["cell_output_status"] == "inverted_ranking"
                for c in required_conditions
                if c in cells_by_condition
            ),
            "cells": {c: dict(cells_by_condition[c]) for c in required_conditions if c in cells_by_condition},
            "training_diagnostics": {
                "flat_train_loss": flat_loss,
                "epochs_completed": epochs_completed,
                "final_train_loss": final_train_loss,
            },
        }

    per_cond = {c: str(cells_by_condition[c]["cell_output_status"]) for c in required_conditions}
    learned = [c for c in required_conditions if per_cond[c] == "learned_signal"]
    non_learning = [c for c in required_conditions if per_cond[c] != "learned_signal"]
    has_inverted = any(per_cond[c] == "inverted_ranking" for c in required_conditions)

    if len(learned) == len(required_conditions):
        arm_summary = "all_conditions_learned"
    elif not learned:
        arm_summary = "all_conditions_non_learning"
    else:
        arm_summary = "condition_specific_non_learning"

    return {
        "arm": arm,
        "arm_output_summary": arm_summary,
        "technical_failure_reason": None,
        "per_condition_status": per_cond,
        "learned_conditions": learned,
        "non_learning_conditions": non_learning,
        "has_inverted_ranking": has_inverted,
        "cells": {c: dict(cells_by_condition[c]) for c in required_conditions},
        "training_diagnostics": {
            "flat_train_loss": flat_loss,
            "epochs_completed": epochs_completed,
            "final_train_loss": final_train_loss,
        },
    }


def summarize_seed_pair(
    *,
    seed: int,
    control_arm: Mapping[str, Any],
    treatment_arm: Mapping[str, Any],
    primary_condition: str = "C1",
    role: str | None = None,
    exploratory_seeds: Sequence[int] = (),
    deltas_by_condition: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    """Summarize one paired seed (control vs. treatment) without dropping asymmetric pairs."""
    resolved_role = role if role is not None else ("exploratory" if seed in exploratory_seeds else "confirmatory")
    c_sum = control_arm["arm_output_summary"]
    t_sum = treatment_arm["arm_output_summary"]

    if c_sum == "missing_or_technical_failure" or t_sum == "missing_or_technical_failure":
        pair_status = "incomplete_technical_failure"
        is_complete = False
    else:
        is_complete = True
        c_primary = control_arm["per_condition_status"].get(primary_condition)
        t_primary = treatment_arm["per_condition_status"].get(primary_condition)
        if c_sum == "all_conditions_non_learning" and t_sum == "all_conditions_non_learning":
            pair_status = "complete_both_non_learning"
        elif c_primary == "learned_signal" and t_primary == "learned_signal" and c_sum == t_sum == "all_conditions_learned":
            pair_status = "complete_both_learned"
        else:
            pair_status = "complete_asymmetric_pair"

    deltas = dict(deltas_by_condition or {})
    return {
        "seed": seed,
        "role": resolved_role,
        "pair_status": pair_status,
        "is_complete_pair": is_complete,
        "include_in_main_table": True,
        "deltas_by_condition": {
            k: (float(v) if is_complete and _is_finite_number(v) else None)
            for k, v in deltas.items()
        },
        "control": dict(control_arm),
        "treatment": dict(treatment_arm),
    }


def _aggregate_series(records: Sequence[Mapping[str, Any]], condition: str) -> dict[str, Any]:
    vals = [
        float(r["deltas_by_condition"][condition])
        for r in records
        if r["is_complete_pair"] and _is_finite_number(r["deltas_by_condition"].get(condition))
    ]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "sd": statistics.stdev(vals) if len(vals) >= 2 else None,
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
    }


def summarize_multiseed_table(
    pair_records: Sequence[Mapping[str, Any]],
    *,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> dict[str, Any]:
    """Aggregate paired multi-seed records while separating exploratory vs. confirmatory seeds."""
    status_counts: dict[str, int] = {}
    for rec in pair_records:
        st = str(rec["pair_status"])
        status_counts[st] = status_counts.get(st, 0) + 1

    exploratory = [r for r in pair_records if r.get("role") == "exploratory"]
    confirmatory = [r for r in pair_records if r.get("role") != "exploratory"]

    def _group_block(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "seeds": [r["seed"] for r in group],
            "planned_pairs": len(group),
            "complete_pairs": sum(1 for r in group if r["is_complete_pair"]),
            "incomplete_pairs": sum(1 for r in group if not r["is_complete_pair"]),
            "deltas": {cond: _aggregate_series(group, cond) for cond in conditions},
        }

    return {
        "planned_pairs": len(pair_records),
        "complete_pairs": sum(1 for r in pair_records if r["is_complete_pair"]),
        "incomplete_pairs": sum(1 for r in pair_records if not r["is_complete_pair"]),
        "pair_status_counts": status_counts,
        "main_table_rows": list(pair_records),
        "exploratory_only": _group_block(exploratory),
        "confirmatory_only": _group_block(confirmatory),
        "all_seeds_combined": _group_block(pair_records),
    }
