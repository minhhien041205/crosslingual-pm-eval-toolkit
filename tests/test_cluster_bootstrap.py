"""Unit tests for paired cluster bootstrap."""

from __future__ import annotations

import unittest

from crosslingual_pm_eval.cluster_bootstrap import (
    cluster_mean_macro_f1,
    macro_f1,
    paired_cluster_bootstrap,
)


class ClusterBootstrapTests(unittest.TestCase):
    def test_macro_f1_single_class_present(self) -> None:
        # Only class 1 present and predicted perfectly -> F1_1 = 1.0, F1_0 = 0.0 -> Macro-F1 = 0.5
        self.assertAlmostEqual(macro_f1([1, 1, 1], [1, 1, 1]), 0.5)
        self.assertAlmostEqual(macro_f1([0, 1, 0, 1], [0, 1, 0, 1]), 1.0)
        self.assertAlmostEqual(macro_f1([0, 0, 1, 1], [1, 1, 0, 0]), 0.0)

    def test_macro_f1_rejects_booleans_and_non_binary(self) -> None:
        with self.assertRaises(ValueError):
            macro_f1([True, False], [1, 0])
        with self.assertRaises(ValueError):
            macro_f1([0, 2], [0, 1])

    def test_cluster_mean_macro_f1_equal_weight_per_cluster(self) -> None:
        # Cluster A (4 rows): perfect on both classes -> 1.0
        # Cluster B (2 rows): all class 1, predicted 1 -> 0.5
        y_true = [0, 0, 1, 1, 1, 1]
        y_pred = [0, 0, 1, 1, 1, 1]
        clusters = ["A", "A", "A", "A", "B", "B"]
        self.assertAlmostEqual(cluster_mean_macro_f1(y_true, y_pred, clusters), 0.75)

    def test_paired_cluster_bootstrap_deterministic_and_ci_bounds(self) -> None:
        y_true = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        clusters = ["m1", "m1", "m2", "m2", "m3", "m3", "m4", "m4", "m5", "m5", "m6", "m6"]
        row_ids = [f"row_{i}" for i in range(len(y_true))]

        preds = {
            "s1": {
                "C0": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                "C1": [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1],
            },
            "s2": {
                "C0": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                "C1": [0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1],
            },
        }
        pred_ids = {
            "s1": {"C0": list(row_ids), "C1": list(row_ids)},
            "s2": {"C0": list(row_ids), "C1": list(row_ids)},
        }

        res1 = paired_cluster_bootstrap(
            y_true,
            clusters,
            preds,
            row_ids=row_ids,
            prediction_row_ids_by_seed=pred_ids,
            comparisons=[("C1", "C0")],
            replicates=300,
            seed=12345,
        )
        res2 = paired_cluster_bootstrap(
            y_true,
            clusters,
            preds,
            row_ids=row_ids,
            prediction_row_ids_by_seed=pred_ids,
            comparisons=[("C1", "C0")],
            replicates=300,
            seed=12345,
        )
        self.assertEqual(res1, res2)
        self.assertEqual(res1["cluster_count"], 6)
        self.assertEqual(res1["single_class_cluster_count"], 0)

        for est in ("instance_level", "cluster_level"):
            delta = res1["estimands"][est]["deltas"]["C1-C0"]
            lo, hi = delta["ci_95"]
            self.assertLessEqual(lo, delta["estimate"])
            self.assertLessEqual(delta["estimate"], hi)
            self.assertLess(delta["estimate"], 0.0)

    def test_rejects_mismatched_row_order(self) -> None:
        y_true = [0, 1, 0, 1]
        clusters = ["m1", "m1", "m2", "m2"]
        row_ids = ["r1", "r2", "r3", "r4"]
        preds = {"s1": {"C0": [0, 1, 0, 1], "C1": [0, 1, 0, 1]}}
        pred_ids = {"s1": {"C0": row_ids, "C1": ["r2", "r1", "r3", "r4"]}}
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(
                y_true,
                clusters,
                preds,
                row_ids=row_ids,
                prediction_row_ids_by_seed=pred_ids,
                comparisons=[("C1", "C0")],
                replicates=50,
            )


if __name__ == "__main__":
    unittest.main()
