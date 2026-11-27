"""Command-line interface for crosslingual-pm-eval-toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import tempfile
from typing import Any

from .cluster_bootstrap import paired_cluster_bootstrap
from .multiseed_diagnostics import (
    classify_cell_output,
    summarize_arm_diagnostics,
    summarize_multiseed_table,
    summarize_seed_pair,
)
from .protocol_lock import ProtocolLockError, create_protocol_lock, verify_protocol_lock
from .qa_agreement import compute_cohen_kappa, evaluate_rater_agreement, stratified_binary_estimate


def run_synthetic_demo() -> dict[str, Any]:
    """Run an end-to-end synthetic demonstration of all four evaluation modules."""
    rng = random.Random(2026)

    # 1. Paired cluster bootstrap on 30 synthetic process-model clusters (6 rows each = 180 rows)
    row_ids: list[str] = []
    cluster_ids: list[str] = []
    y_true: list[int] = []
    for c in range(30):
        for r in range(6):
            row_ids.append(f"M{c:02d}_R{r}")
            cluster_ids.append(f"model_{c:02d}")
            y_true.append((c + r) % 2)

    preds_by_seed: dict[str, dict[str, list[int]]] = {}
    row_ids_by_seed: dict[str, dict[str, list[str]]] = {}
    for seed_name in ("seed_101", "seed_202"):
        c0_pred = [y if rng.random() < 0.88 else 1 - y for y in y_true]
        c1_ctrl = [y if rng.random() < 0.72 else 1 - y for y in y_true]
        c1_bi = [y if rng.random() < 0.85 else 1 - y for y in y_true]
        preds_by_seed[seed_name] = {"C0": c0_pred, "C1_ctrl": c1_ctrl, "C1_bi": c1_bi}
        row_ids_by_seed[seed_name] = {
            "C0": list(row_ids),
            "C1_ctrl": list(row_ids),
            "C1_bi": list(row_ids),
        }

    boot = paired_cluster_bootstrap(
        y_true,
        cluster_ids,
        preds_by_seed,
        row_ids=row_ids,
        prediction_row_ids_by_seed=row_ids_by_seed,
        comparisons=[("C1_bi", "C1_ctrl"), ("C1_ctrl", "C0")],
        replicates=400,
        seed=42,
    )

    # 2. Fail-closed pre-registration protocol lock create + verify + tamper detection
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        (repo / "configs").mkdir()
        (repo / "decisions").mkdir()
        (repo / "splits").mkdir()
        (repo / "src").mkdir()
        (repo / "configs" / "run.json").write_text('{"lr": 2e-5}\n', encoding="utf-8")
        (repo / "decisions" / "D1.md").write_text("Pre-registered threshold decision.\n", encoding="utf-8")
        (repo / "splits" / "MANIFEST.json").write_text('{"split": "synthetic_v1"}\n', encoding="utf-8")
        (repo / "src" / "eval.py").write_text("print('eval')\n", encoding="utf-8")

        lock_payload = create_protocol_lock(
            repo_root=repo,
            protocol_id="SYNTH-DEMO",
            protocol_version="v1.0",
            purpose="confirm_eval",
            task="binary_anomaly_detection",
            config_relpath="configs/run.json",
            decision_records=[("D1", "decisions/D1.md")],
            split_manifest_path=repo / "splits" / "MANIFEST.json",
            code_relpaths=["src/eval.py"],
            seeds=[101, 202],
            approved_by=["Researcher A", "Researcher B"],
        )
        lock_file = repo / "protocol.lock.json"
        lock_file.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")
        verified = verify_protocol_lock(
            lock_file,
            repo_root=repo,
            task="binary_anomaly_detection",
            purpose="confirm_eval",
            split_dir=repo / "splits",
            required_decisions=("D1",),
        )
        # Tamper test
        (repo / "src" / "eval.py").write_text("print('tampered')\n", encoding="utf-8")
        tamper_code = None
        try:
            verify_protocol_lock(
                lock_file,
                repo_root=repo,
                task="binary_anomaly_detection",
                purpose="confirm_eval",
                split_dir=repo / "splits",
                required_decisions=("D1",),
            )
        except ProtocolLockError as exc:
            tamper_code = exc.code

    # 3. Multi-rater QA agreement + finite-population stratified estimate
    rows_a = {
        f"item_{i:02d}": {
            "meaning_preserved": "1" if i % 4 != 0 else "0",
            "terminology_error": "1" if i % 5 == 0 else "0",
            "order_relation_error": "NA" if i % 3 == 0 else ("1" if i % 7 == 0 else "0"),
        }
        for i in range(40)
    }
    rows_b = {
        iid: {
            "meaning_preserved": rec["meaning_preserved"] if idx != 3 else "0",
            "terminology_error": rec["terminology_error"] if idx != 10 else "0",
            "order_relation_error": rec["order_relation_error"],
        }
        for idx, (iid, rec) in enumerate(rows_a.items())
    }
    qa_report = evaluate_rater_agreement(
        rows_a,
        rows_b,
        binary_fields=("meaning_preserved", "terminology_error"),
        tristate_na_fields=("order_relation_error",),
        error_tag_fields=("terminology_error", "order_relation_error"),
        primary_field="meaning_preserved",
    )
    strat = stratified_binary_estimate(
        {"stratum_small": [1, 1, 0, 1], "stratum_large": [1, 1, 1, 0, 1, 1, 0, 1]},
        {"stratum_small": 4, "stratum_large": 100},
    )

    # 4. Multi-seed collapse diagnostics
    ctrl_cells = {
        c: classify_cell_output(macro_f1=0.333, predicted_majority_share=1.0, auroc=0.51)
        for c in ("C0", "C1", "C3")
    }
    treat_cells = {
        c: classify_cell_output(macro_f1=0.81, predicted_majority_share=0.53, auroc=0.89)
        for c in ("C0", "C1", "C3")
    }
    arm_ctrl = summarize_arm_diagnostics(
        arm="control", cells_by_condition=ctrl_cells, epochs=[{"train_loss": 0.693}, {"train_loss": 0.694}]
    )
    arm_treat = summarize_arm_diagnostics(
        arm="treatment", cells_by_condition=treat_cells, epochs=[{"train_loss": 0.58}, {"train_loss": 0.34}]
    )
    pair = summarize_seed_pair(
        seed=101,
        control_arm=arm_ctrl,
        treatment_arm=arm_treat,
        exploratory_seeds=(101,),
        deltas_by_condition={"C0": 0.477, "C1": 0.477, "C3": 0.477},
    )
    multiseed = summarize_multiseed_table([pair])

    return {
        "demo": "synthetic_end_to_end",
        "cluster_bootstrap": {
            "cluster_count": boot["cluster_count"],
            "instance_level_deltas": boot["estimands"]["instance_level"]["deltas"],
            "cluster_level_deltas": boot["estimands"]["cluster_level"]["deltas"],
        },
        "protocol_lock": {
            "verified_protocol_id": verified["protocol_id"],
            "authorization_mode": verified["authorization"]["mode"],
            "tamper_detected_code": tamper_code,
        },
        "qa_agreement": {
            "meaning_preserved_kappa": qa_report["metrics"]["meaning_preserved"]["kappa"],
            "stratified_weighted_rate": strat["weighted_rate"],
            "stratified_fpc_se": strat["weighted_fpc_se"],
        },
        "multiseed_diagnostics": {
            "pair_status": pair["pair_status"],
            "control_flat_train_loss": arm_ctrl["training_diagnostics"]["flat_train_loss"],
            "treatment_flat_train_loss": arm_treat["training_diagnostics"]["flat_train_loss"],
            "complete_pairs": multiseed["complete_pairs"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crosslingual-pm-eval",
        description="Zero-dependency scientific evaluation toolkit for cross-lingual & clustered NLP benchmarks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run a synthetic end-to-end verification demo across all 4 modules.")

    p_lock = sub.add_parser("verify-lock", help="Verify a scientific-protocol-lock JSON file.")
    p_lock.add_argument("--lock", type=Path, required=True)
    p_lock.add_argument("--repo-root", type=Path, required=True)
    p_lock.add_argument("--task", type=str, required=True)
    p_lock.add_argument("--purpose", type=str, required=True)
    p_lock.add_argument("--split-dir", type=Path, default=None)
    p_lock.add_argument("--split-manifest-sha256", type=str, default=None)
    p_lock.add_argument("--require-decision", action="append", default=[])

    p_kappa = sub.add_parser("kappa", help="Compute Cohen's kappa from a JSON file with rater_a and rater_b lists.")
    p_kappa.add_argument("--input", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "demo":
        output = run_synthetic_demo()
    elif args.command == "verify-lock":
        output = verify_protocol_lock(
            args.lock,
            repo_root=args.repo_root,
            task=args.task,
            purpose=args.purpose,
            split_dir=args.split_dir,
            split_manifest_sha256=args.split_manifest_sha256,
            required_decisions=tuple(args.require_decision),
        )
    elif args.command == "kappa":
        data = json.loads(args.input.read_text(encoding="utf-8"))
        output = compute_cohen_kappa([str(x) for x in data["rater_a"]], [str(x) for x in data["rater_b"]])
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(output, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
