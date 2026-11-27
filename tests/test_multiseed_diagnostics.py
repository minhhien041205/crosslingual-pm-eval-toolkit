"""Unit tests for multi-seed collapse, ranking, and paired-arm diagnostics."""

from __future__ import annotations

import math
import unittest

from crosslingual_pm_eval.multiseed_diagnostics import (
    classify_cell_output,
    compute_flat_train_loss,
    compute_predicted_class_entropy_bits,
    summarize_arm_diagnostics,
    summarize_multiseed_table,
    summarize_seed_pair,
)


class MultiseedDiagnosticsTests(unittest.TestCase):
    def test_entropy_and_flat_train_loss(self) -> None:
        self.assertAlmostEqual(compute_predicted_class_entropy_bits(0.5), 1.0)
        self.assertAlmostEqual(compute_predicted_class_entropy_bits(1.0), 0.0)
        self.assertTrue(compute_flat_train_loss([{"train_loss": math.log(2.0) + 0.001}]))
        self.assertFalse(compute_flat_train_loss([{"train_loss": 0.693}, {"train_loss": 0.41}]))
        self.assertIsNone(compute_flat_train_loss([]))

    def test_inverted_ranking_never_misclassified_as_near_random(self) -> None:
        cell = classify_cell_output(macro_f1=0.333, predicted_majority_share=1.0, auroc=0.31)
        self.assertEqual(cell["ranking_behavior"], "inverted_ranking")
        self.assertEqual(cell["cell_output_status"], "inverted_ranking")

        learned = classify_cell_output(macro_f1=0.82, predicted_majority_share=0.52, auroc=0.90)
        self.assertEqual(learned["cell_output_status"], "learned_signal")

        collapsed = classify_cell_output(macro_f1=0.334, predicted_majority_share=0.995, auroc=0.51)
        self.assertEqual(collapsed["cell_output_status"], "near_single_class_near_random")

    def test_asymmetric_seed_pair_retained_and_grouped_by_role(self) -> None:
        collapsed_cells = {
            c: classify_cell_output(macro_f1=0.333, predicted_majority_share=1.0, auroc=0.50)
            for c in ("C0", "C1", "C3")
        }
        learned_cells = {
            c: classify_cell_output(macro_f1=0.80, predicted_majority_share=0.51, auroc=0.88)
            for c in ("C0", "C1", "C3")
        }
        arm_c_fail = summarize_arm_diagnostics(arm="control", cells_by_condition=collapsed_cells)
        arm_t_ok = summarize_arm_diagnostics(arm="treatment", cells_by_condition=learned_cells)
        arm_c_ok = summarize_arm_diagnostics(arm="control", cells_by_condition=learned_cells)

        p_exp = summarize_seed_pair(
            seed=7,
            control_arm=arm_c_fail,
            treatment_arm=arm_t_ok,
            exploratory_seeds=(7,),
            deltas_by_condition={"C0": 0.467, "C1": 0.467, "C3": 0.467},
        )
        p_conf = summarize_seed_pair(
            seed=123,
            control_arm=arm_c_ok,
            treatment_arm=arm_t_ok,
            exploratory_seeds=(7,),
            deltas_by_condition={"C0": 0.0, "C1": 0.13, "C3": 0.01},
        )
        self.assertEqual(p_exp["pair_status"], "complete_asymmetric_pair")
        self.assertTrue(p_exp["is_complete_pair"])
        self.assertEqual(p_conf["pair_status"], "complete_both_learned")

        table = summarize_multiseed_table([p_exp, p_conf])
        self.assertEqual(table["complete_pairs"], 2)
        self.assertEqual(table["exploratory_only"]["seeds"], [7])
        self.assertEqual(table["confirmatory_only"]["seeds"], [123])
        self.assertAlmostEqual(table["confirmatory_only"]["deltas"]["C1"]["mean"], 0.13)


if __name__ == "__main__":
    unittest.main()
