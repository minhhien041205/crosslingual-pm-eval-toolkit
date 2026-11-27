"""End-to-end CLI smoke tests."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from crosslingual_pm_eval.cli import main, run_synthetic_demo


class CLITests(unittest.TestCase):
    def test_synthetic_demo_succeeds(self) -> None:
        out = run_synthetic_demo()
        self.assertEqual(out["cluster_bootstrap"]["cluster_count"], 30)
        self.assertEqual(out["protocol_lock"]["tamper_detected_code"], "E_LOCK_CODE_CHANGED")
        self.assertGreater(out["qa_agreement"]["meaning_preserved_kappa"], 0.8)
        self.assertTrue(out["multiseed_diagnostics"]["control_flat_train_loss"])
        self.assertFalse(out["multiseed_diagnostics"]["treatment_flat_train_loss"])

    def test_cli_demo_json_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["demo"], "synthetic_end_to_end")


if __name__ == "__main__":
    unittest.main()
