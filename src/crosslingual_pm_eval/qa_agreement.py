"""Multi-rater QA agreement (Cohen's kappa, Jaccard) and finite-population stratified estimation.

Pure standard-library implementation designed for human translation quality audits
and rubric-based NLP evaluation without leaking raw item text into aggregate outputs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import math
from typing import Any


def compute_cohen_kappa(ys_a: Sequence[str], ys_b: Sequence[str]) -> dict[str, Any]:
    """Compute raw agreement and Cohen's kappa with explicit zero-variation handling.

    When either rater assigns a single constant category across all evaluated items,
    chance-corrected kappa is reported as ``None`` (``undefined``) rather than silently
    substituting ``0.0``, while still exposing ``kappa_raw_formula`` whenever
    ``1 - p_e > 0`` for full transparency.
    """
    if len(ys_a) != len(ys_b):
        raise ValueError("Rater rating sequences must have the same length")
    n = len(ys_a)
    if n == 0:
        return {
            "n_evaluated": 0,
            "raw_agreement": None,
            "expected_agreement": None,
            "kappa": None,
            "kappa_raw_formula": None,
            "kappa_status": "undefined_empty",
            "kappa_display": "undefined",
        }

    agree = sum(1 for a, b in zip(ys_a, ys_b) if a == b)
    po = agree / n
    ca = Counter(ys_a)
    cb = Counter(ys_b)
    labels = sorted(set(ca) | set(cb))
    pe = sum((ca[k] / n) * (cb[k] / n) for k in labels)

    a_const = len(ca) <= 1
    b_const = len(cb) <= 1
    denom = 1.0 - pe

    if abs(denom) < 1e-12:
        return {
            "n_evaluated": n,
            "raw_agreement": po,
            "expected_agreement": pe,
            "kappa": None,
            "kappa_raw_formula": None,
            "kappa_status": "undefined_both_constant",
            "kappa_display": "undefined",
        }

    k_raw = (po - pe) / denom
    if a_const or b_const:
        return {
            "n_evaluated": n,
            "raw_agreement": po,
            "expected_agreement": pe,
            "kappa": None,
            "kappa_raw_formula": k_raw,
            "kappa_status": "undefined_one_rater_constant",
            "kappa_display": "undefined",
        }

    return {
        "n_evaluated": n,
        "raw_agreement": po,
        "expected_agreement": pe,
        "kappa": k_raw,
        "kappa_raw_formula": k_raw,
        "kappa_status": "defined",
        "kappa_display": f"{k_raw:.4f}",
    }


def evaluate_rater_agreement(
    rows_a: Mapping[str, Mapping[str, str]],
    rows_b: Mapping[str, Mapping[str, str]],
    *,
    binary_fields: Sequence[str],
    tristate_na_fields: Sequence[str] = (),
    error_tag_fields: Sequence[str] = (),
    primary_field: str | None = None,
) -> dict[str, Any]:
    """Compute aggregate inter-rater reliability across aligned item dictionaries.

    Parameters
    ----------
    rows_a, rows_b:
        Mappings ``item_id -> record`` containing string labels (``"0"``, ``"1"``,
        and ``"NA"`` for ``tristate_na_fields``). Raw item text is never included
        in the returned aggregate report.
    binary_fields:
        Fields expected to hold ``"0"`` or ``"1"``.
    tristate_na_fields:
        Fields expected to hold ``"0"``, ``"1"``, or ``"NA"``. Evaluated under three
        complementary views: conditional binary on shared non-NA items, three-class
        ``{0, 1, NA}``, and all-items binary error flag (``"1"`` vs ``{"0", "NA"}``).
    error_tag_fields:
        Subset of fields (where ``"1"`` denotes an error tag) used for multi-label
        Jaccard similarity across all items and across items with >= 1 error tag.
    primary_field:
        Optional primary decision field for top-level disagreement reporting.
    """
    ids_a = set(rows_a)
    ids_b = set(rows_b)
    if not ids_a:
        raise ValueError("Rater maps must be non-empty")
    if ids_a != ids_b:
        raise ValueError("Item ID sets differ between rater A and rater B")

    aligned_ids = sorted(ids_a)
    all_fields = [*binary_fields, *tristate_na_fields]
    if not all_fields:
        raise ValueError("At least one binary or tristate field is required")

    for iid in aligned_ids:
        for col in binary_fields:
            va = str(rows_a[iid][col]).strip()
            vb = str(rows_b[iid][col]).strip()
            if va not in ("0", "1") or vb not in ("0", "1"):
                raise ValueError(f"Binary field {col!r} for item {iid!r} must be '0' or '1'")
        for col in tristate_na_fields:
            va = str(rows_a[iid][col]).strip()
            vb = str(rows_b[iid][col]).strip()
            if va not in ("0", "1", "NA") or vb not in ("0", "1", "NA"):
                raise ValueError(f"Tristate field {col!r} for item {iid!r} must be '0', '1', or 'NA'")

    metrics: dict[str, Any] = {}
    for col in binary_fields:
        ya = [str(rows_a[iid][col]).strip() for iid in aligned_ids]
        yb = [str(rows_b[iid][col]).strip() for iid in aligned_ids]
        res = compute_cohen_kappa(ya, yb)
        a_pos = sum(1 for v in ya if v == "1")
        b_pos = sum(1 for v in yb if v == "1")
        res.update(
            {
                "a_positive_count": a_pos,
                "a_positive_rate": a_pos / len(aligned_ids),
                "b_positive_count": b_pos,
                "b_positive_rate": b_pos / len(aligned_ids),
                "joint_counts": {
                    f"A={ka},B={kb}": cnt for (ka, kb), cnt in sorted(Counter(zip(ya, yb)).items())
                },
            }
        )
        metrics[col] = res

    for col in tristate_na_fields:
        ya = [str(rows_a[iid][col]).strip() for iid in aligned_ids]
        yb = [str(rows_b[iid][col]).strip() for iid in aligned_ids]
        shared_a = [a for a, b in zip(ya, yb) if a != "NA" and b != "NA"]
        shared_b = [b for a, b in zip(ya, yb) if a != "NA" and b != "NA"]
        cond_res = compute_cohen_kappa(shared_a, shared_b)
        cond_res.update(
            {
                "a_positive_count": sum(1 for v in shared_a if v == "1"),
                "b_positive_count": sum(1 for v in shared_b if v == "1"),
            }
        )
        three_res = compute_cohen_kappa(ya, yb)
        ya_bin = ["1" if v == "1" else "0" for v in ya]
        yb_bin = ["1" if v == "1" else "0" for v in yb]
        bin_res = compute_cohen_kappa(ya_bin, yb_bin)
        bin_res.update(
            {
                "a_positive_count": sum(1 for v in ya_bin if v == "1"),
                "a_positive_rate": sum(1 for v in ya_bin if v == "1") / len(aligned_ids),
                "b_positive_count": sum(1 for v in yb_bin if v == "1"),
                "b_positive_rate": sum(1 for v in yb_bin if v == "1") / len(aligned_ids),
            }
        )
        metrics[col] = {
            "a_counts": dict(sorted(Counter(ya).items())),
            "b_counts": dict(sorted(Counter(yb).items())),
            "joint_counts": {
                f"A={ka},B={kb}": cnt for (ka, kb), cnt in sorted(Counter(zip(ya, yb)).items())
            },
            "conditional_applicable_binary": cond_res,
            "three_class_0_1_NA": three_res,
            "all_items_error_flag_1_vs_not1": bin_res,
        }

    any_diff_count = 0
    primary_diff_count = 0
    jaccard_all: list[float] = []
    jaccard_nonempty: list[float] = []

    for iid in aligned_ids:
        ra, rb = rows_a[iid], rows_b[iid]
        if any(str(ra[c]).strip() != str(rb[c]).strip() for c in all_fields):
            any_diff_count += 1
        if primary_field is not None and str(ra[primary_field]).strip() != str(rb[primary_field]).strip():
            primary_diff_count += 1
        if error_tag_fields:
            sa = {c for c in error_tag_fields if str(ra[c]).strip() == "1"}
            sb = {c for c in error_tag_fields if str(rb[c]).strip() == "1"}
            if not sa and not sb:
                jaccard_all.append(1.0)
            else:
                j = len(sa & sb) / len(sa | sb)
                jaccard_all.append(j)
                jaccard_nonempty.append(j)

    disagreements: dict[str, Any] = {
        "any_field_count": any_diff_count,
        "any_field_rate": any_diff_count / len(aligned_ids),
    }
    if primary_field is not None:
        disagreements[f"{primary_field}_count"] = primary_diff_count
        disagreements[f"{primary_field}_rate"] = primary_diff_count / len(aligned_ids)

    report: dict[str, Any] = {
        "n_items": len(aligned_ids),
        "contains_row_text": False,
        "disagreements": disagreements,
        "metrics": metrics,
    }
    if error_tag_fields:
        report["multilabel_jaccard"] = {
            "mean_all_items_empty_eq_1": sum(jaccard_all) / len(jaccard_all),
            "mean_items_with_any_error": (
                sum(jaccard_nonempty) / len(jaccard_nonempty) if jaccard_nonempty else None
            ),
            "n_items_with_any_error": len(jaccard_nonempty),
        }
    return report


def stratified_binary_estimate(
    per_stratum_flags: Mapping[str, Sequence[int]],
    strata_population: Mapping[str, int],
    *,
    z_score: float = 1.96,
) -> dict[str, Any]:
    """Compute unweighted sample rate and finite-population-corrected (FPC) stratified estimate.

    Handles complete stratum censuses (``n_h == N_h`` -> zero sampling variance)
    and flags unestimable variance whenever a non-census stratum has ``n_h == 1``.
    """
    if not strata_population:
        raise ValueError("strata_population must be non-empty")
    if set(per_stratum_flags) != set(strata_population):
        raise ValueError("per_stratum_flags keys must match strata_population keys")
    if any(n_pop <= 0 for n_pop in strata_population.values()):
        raise ValueError("All stratum population sizes N_h must be positive")

    total_pop = sum(strata_population.values())
    total_n = 0
    total_pos = 0
    weighted_mean = 0.0
    var_sum = 0.0
    se_estimable = True
    unestimable_strata: list[str] = []
    per_stratum_out: dict[str, Any] = {}

    for stratum, n_pop in sorted(strata_population.items()):
        flags = list(per_stratum_flags[stratum])
        if any(isinstance(v, bool) or v not in (0, 1) for v in flags):
            raise ValueError(f"Stratum {stratum!r} flags must contain binary integers 0 or 1")
        n_h = len(flags)
        if n_h == 0 or n_h > n_pop:
            raise ValueError(f"Invalid sample count n_h={n_h} for stratum {stratum!r} with N_h={n_pop}")

        pos_h = sum(flags)
        total_n += n_h
        total_pos += pos_h
        p_h = pos_h / n_h
        w_h = n_pop / total_pop
        weighted_mean += w_h * p_h

        var_h: float | None
        if n_h == n_pop:
            var_h = 0.0
        elif n_h == 1:
            se_estimable = False
            unestimable_strata.append(stratum)
            var_h = None
        else:
            fpc = 1.0 - (n_h / n_pop)
            s2_h = (n_h / (n_h - 1)) * p_h * (1.0 - p_h)
            var_h = (w_h ** 2) * fpc * (s2_h / n_h)
            var_sum += var_h

        per_stratum_out[stratum] = {
            "N_population": n_pop,
            "n_sample": n_h,
            "weight": w_h,
            "positive_count": pos_h,
            "sample_rate": p_h,
            "variance_contribution": var_h,
        }

    se = math.sqrt(var_sum) if se_estimable else None
    ci_95 = (
        [max(0.0, weighted_mean - z_score * se), min(1.0, weighted_mean + z_score * se)]
        if se is not None
        else None
    )
    return {
        "frame_size": total_pop,
        "unweighted_positive_count": total_pos,
        "unweighted_sample_size": total_n,
        "unweighted_rate": total_pos / total_n,
        "weighted_rate": weighted_mean,
        "weighted_fpc_se": se,
        "weighted_normal_ci": ci_95,
        "se_estimable": se_estimable,
        "unestimable_strata": unestimable_strata,
        "per_stratum": per_stratum_out,
    }
