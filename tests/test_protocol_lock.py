"""Unit tests for fail-closed SHA-256 pre-registration protocol locks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from crosslingual_pm_eval.protocol_lock import (
    EXPLORATORY_KIND,
    ProtocolLockError,
    create_protocol_lock,
    resolve_repo_file,
    verify_protocol_lock,
)


class ProtocolLockTests(unittest.TestCase):
    def _build_temp_repo(self, root: Path) -> Path:
        (root / "configs").mkdir()
        (root / "decisions").mkdir()
        (root / "splits").mkdir()
        (root / "src").mkdir()
        (root / "configs" / "run.json").write_text('{"epochs": 3}\n', encoding="utf-8")
        (root / "decisions" / "D1.md").write_text("Primary metric locked.\n", encoding="utf-8")
        (root / "decisions" / "directive.md").write_text("Exploratory directive.\n", encoding="utf-8")
        (root / "splits" / "MANIFEST.json").write_text('{"train": 100, "val": 20}\n', encoding="utf-8")
        (root / "src" / "train.py").write_text("x = 1\n", encoding="utf-8")
        return root

    def test_create_and_verify_two_approvers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._build_temp_repo(Path(tmp))
            lock = create_protocol_lock(
                repo_root=repo,
                protocol_id="PROTO-1",
                protocol_version="v2.0",
                purpose="main_train",
                task="binary_classification",
                config_relpath="configs/run.json",
                decision_records=[("D1", "decisions/D1.md")],
                split_manifest_path=repo / "splits" / "MANIFEST.json",
                code_relpaths=["src/train.py"],
                seeds=[101, 202, 303],
                approved_by=["Alice", "Bob"],
            )
            lock_path = repo / "lock.json"
            lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")

            res = verify_protocol_lock(
                lock_path,
                repo_root=repo,
                task="binary_classification",
                purpose="main_train",
                split_dir=repo / "splits",
                required_decisions=("D1",),
            )
            self.assertEqual(res["authorization"]["mode"], "two_approvers")
            self.assertEqual(res["seeds"], [101, 202, 303])

    def test_detects_tampered_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._build_temp_repo(Path(tmp))
            lock = create_protocol_lock(
                repo_root=repo,
                protocol_id="PROTO-1",
                protocol_version="v2.0",
                purpose="main_train",
                task="A-SAD",
                config_relpath="configs/run.json",
                decision_records=[("D1", "decisions/D1.md")],
                split_manifest_path=repo / "splits" / "MANIFEST.json",
                code_relpaths=["src/train.py"],
                seeds=[123],
                approved_by=["Alice", "Bob"],
            )
            lock_path = repo / "lock.json"
            lock_path.write_text(json.dumps(lock), encoding="utf-8")

            (repo / "src" / "train.py").write_text("x = 2\n", encoding="utf-8")
            with self.assertRaises(ProtocolLockError) as ctx:
                verify_protocol_lock(
                    lock_path,
                    repo_root=repo,
                    task="A-SAD",
                    purpose="main_train",
                    split_dir=repo / "splits",
                )
            self.assertEqual(ctx.exception.code, "E_LOCK_CODE_CHANGED")

    def test_exploratory_directive_allowed_for_pilot_blocked_for_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._build_temp_repo(Path(tmp))
            lock = create_protocol_lock(
                repo_root=repo,
                protocol_id="PROTO-EXP",
                protocol_version="v1.0",
                purpose="pilot_train",
                task="A-SAD",
                config_relpath="configs/run.json",
                decision_records=[("D1", "decisions/D1.md")],
                split_manifest_path=repo / "splits" / "MANIFEST.json",
                code_relpaths=["src/train.py"],
                seeds=[42],
                approved_by=["Alice"],
                exploratory_authorization={
                    "kind": EXPLORATORY_KIND,
                    "directed_by": "PI",
                    "date": "2026-11-28",
                    "directive_relpath": "decisions/directive.md",
                },
            )
            lock_path = repo / "pilot.lock.json"
            lock_path.write_text(json.dumps(lock), encoding="utf-8")

            res = verify_protocol_lock(
                lock_path,
                repo_root=repo,
                task="A-SAD",
                purpose="pilot_train",
                split_dir=repo / "splits",
            )
            self.assertEqual(res["authorization"]["mode"], "exploratory_user_directive")

            # Change purpose to main_train -> exploratory directive must be rejected
            lock["purpose"] = "main_train"
            main_lock = repo / "main.lock.json"
            main_lock.write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaises(ProtocolLockError) as ctx:
                verify_protocol_lock(
                    main_lock,
                    repo_root=repo,
                    task="A-SAD",
                    purpose="main_train",
                    split_dir=repo / "splits",
                )
            self.assertEqual(ctx.exception.code, "E_LOCK_APPROVERS")

    def test_rejects_unsafe_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for bad in ("../escape.txt", "/etc/passwd", "a\\b.py", ""):
                with self.assertRaises(ProtocolLockError) as ctx:
                    resolve_repo_file(repo, bad)
                self.assertEqual(ctx.exception.code, "E_LOCK_PATH")


if __name__ == "__main__":
    unittest.main()
