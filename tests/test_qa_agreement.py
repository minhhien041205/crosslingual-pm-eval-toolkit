"""Unit tests for multi-rater QA agreement and FPC stratified binary estimation."""

from __future__ import annotations

import math
import unittest

from crosslingual_pm_eval.qa_agreement import (
    compute_cohen_kappa,
    evaluate_rater_agreement,
    stratified_binary_estimate,
)


class QAAgreementTests(unittest.TestCase):
    def test_cohen_kappa_defined_and_exact(self) -> None:
        # Synthetic 2x2 counts: (1,1)=40, (1,0)=5, (0,1)=10, (0,0)=45 -> n=100
        # p_o = 0.85, p_e = 0.45*0.50 + 0.55*0.50 = 0.50 -> kappa = 0.70 exactly.
        ya = ["1"] * 40 + ["1"] * 5 + ["0"] * 10 + ["0"] * 45
        yb = ["1"] * 40 + ["0"] * 5 + ["1"] * 10 + ["0"] * 45
        res = compute_cohen_kappa(ya, yb)
        self.assertEqual(res["kappa_status"], "defined")
        self.assertAlmostEqual(res["raw_agreement"], 0.85, places=8)
        self.assertAlmostEqual(res["expected_agreement"], 0.50, places=8)
        self.assertAlmostEqual(res["kappa"], 0.70, places=8)

    def test_cohen_kappa_constant_rater_returns_undefined_not_zero(self) -> None:
        both_const = compute_cohen_kappa(["0", "0", "0"], ["0", "0", "0"])
        self.assertIsNone(both_const["kappa"])
        self.assertEqual(both_const["kappa_status"], "undefined_both_constant")

        one_const = compute_cohen_kappa(["0", "0", "0", "0"], ["0", "0", "1", "0"])
        self.assertIsNone(one_const["kappa"])
        self.assertEqual(one_const["kappa_status"], "undefined_one_rater_constant")
        self.assertAlmostEqual(one_const["kappa_raw_formula"], 0.0)

    def test_evaluate_rater_agreement_tristate_and_jaccard(self) -> None:
        rows_a = {
            "i1": {"ok": "1", "e1": "0", "e4": "NA"},
            "i2": {"ok": "0", "e1": "1", "e4": "1"},
            "i3": {"ok": "0", "e1": "1", "e4": "0"},
            "i4": {"ok": "1", "e1": "0", "e4": "0"},
        }
        rows_b = {
            "i1": {"ok": "1", "e1": "0", "e4": "NA"},
            "i2": {"ok": "0", "e1": "1", "e4": "1"},
            "i3": {"ok": "0", "e1": "0", "e4": "1"},
            "i4": {"ok": "1", "e1": "0", "e4": "0"},
        }
        report = evaluate_rater_agreement(
            rows_a,
            rows_b,
            binary_fields=("ok", "e1"),
            tristate_na_fields=("e4",),
            error_tag_fields=("e1", "e4"),
            primary_field="ok",
        )
        self.assertFalse(report["contains_row_text"])
        self.assertEqual(report["disagreements"]["ok_count"], 0)
        self.assertEqual(report["disagreements"]["any_field_count"], 1)
        # Shared non-NA items for e4: i2, i3, i4 -> n=3
        self.assertEqual(report["metrics"]["e4"]["conditional_applicable_binary"]["n_evaluated"], 3)
        # Jaccard: i1 (empty/empty -> 1.0), i2 ({e1,e4}/{e1,e4} -> 1.0), i3 ({e1}/{e4} -> 0.0), i4 (1.0)
        self.assertAlmostEqual(report["multilabel_jaccard"]["mean_all_items_empty_eq_1"], 0.75)
        self.assertAlmostEqual(report["multilabel_jaccard"]["mean_items_with_any_error"], 0.5)

    def test_stratified_binary_estimate_census_and_fpc(self) -> None:
        # Stratum A: complete census n=N=10 -> var=0
        # Stratum B: n=20, N=100, p=0.5 -> s2 = (20/19)*0.25, fpc=0.8
        est = stratified_binary_estimate(
            {"A": [1] * 10, "B": [1] * 10 + [0] * 10},
            {"A": 10, "B": 100},
        )
        self.assertTrue(est["se_estimable"])
        self.assertEqual(est["per_stratum"]["A"]["variance_contribution"], 0.0)
        expected_mean = (10 / 110) * 1.0 + (100 / 110) * 0.5
        self.assertAlmostEqual(est["weighted_rate"], expected_mean, places=8)
        expected_var_b = ((100 / 110) ** 2) * (1 - 20 / 100) * ((20 / 19) * 0.25 / 20)
        self.assertAlmostEqual(est["weighted_fpc_se"], math.sqrt(expected_var_b), places=8)

    def test_stratified_binary_estimate_flags_unestimable_single_unit(self) -> None:
        est = stratified_binary_estimate(
            {"tiny": [1], "large": [1, 0, 1, 0]},
            {"tiny": 5, "large": 50},
        )
        self.assertFalse(est["se_estimable"])
        self.assertIsNone(est["weighted_fpc_se"])
        self.assertEqual(est["unestimable_strata"], ["tiny"])


if __name__ == "__main__":
    unittest.main()
