# crosslingual-pm-eval-toolkit

[![CI](https://github.com/minhhien041205/crosslingual-pm-eval-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/minhhien041205/crosslingual-pm-eval-toolkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

A **zero-dependency, dataset-agnostic Python toolkit** for statistically sound, tamper-evident evaluation of cross-lingual NLP and semantics-aware process mining experiments.

Built alongside undergraduate research on cross-lingual robustness of multilingual encoders under machine-translated process labels at the Faculty of Information Systems, University of Information Technology (UIT), VNU-HCM.

---

## Why This Toolkit Exists

Evaluating fine-tuned multilingual classifiers on clustered benchmarks (such as process models containing multiple activity pairs or traces per model) exposes four recurring methodological traps:

1. **Cluster correlation in confidence intervals:** Row-level bootstrapping underestimates variance when multiple evaluation instances share the same underlying process model.
2. **Post-hoc protocol drift:** Informal flags like `{"locked": true}` do not verify that a confirmatory run executed the exact pre-registered hyperparameters, frozen dataset split, and source code.
3. **Degenerate inter-rater & stratified QA statistics:** Naive Cohen's $\kappa$ implementations silently return `0.0` on rare error categories with zero variation, and unweighted audit rates ignore stratified sampling frames.
4. **Conflating optimization collapse with ranking failure:** Reporting only Macro-F1 across random seeds obscures whether a degraded seed collapsed to a single class, suffered inverted probability ranking (`AUROC < 0.45`), or stayed stuck near $\ln 2$ training loss — and dropping collapsed baseline seeds creates selection bias.

This repository packages four pure standard-library modules that address each trap with strict fail-closed validation.

---

## Modules

| Module | Core Capabilities |
|---|---|
| `crosslingual_pm_eval.cluster_bootstrap` | Paired cluster-level bootstrap for multi-seed binary classification comparisons, reporting both pooled `instance_level` and unweighted `cluster_level` Macro-F1 with precomputed per-cluster confusion counts ($O(\text{replicates} \times N_{\text{clusters}})$), strict `row_ids` order verification, and deterministic seeding. |
| `crosslingual_pm_eval.protocol_lock` | Fail-closed SHA-256 pre-registration lock generator (`create_protocol_lock`) and verifier (`verify_protocol_lock`) binding config files, decision records, frozen split manifests, optional subsets, source code hashes, seeds, and dual-approver / exploratory-directive governance with stable `E_LOCK_*` error codes. |
| `crosslingual_pm_eval.qa_agreement` | Inter-rater Cohen's $\kappa$ with explicit zero-variation handling (`undefined_both_constant`, `undefined_one_rater_constant`), tri-state (`0`/`1`/`NA`) conditional & 3-class metrics, multi-label error-tag Jaccard similarity, and finite-population-corrected (FPC) stratified binary proportion & SE estimation. |
| `crosslingual_pm_eval.multiseed_diagnostics` | Orthogonal classification of prediction concentration (`near_single_class`) vs. probability ranking (`inverted_ranking` / `near_random_ranking` / `above_chance_ranking`), separate `flat_train_loss` ($\approx \ln 2$) tracking, retention of asymmetric complete seed pairs, and exploratory vs. confirmatory seed aggregation. |

---

## Quickstart

Requires **Python 3.10+** and uses only the Python standard library (zero external runtime dependencies).

```bash
git clone https://github.com/minhhien041205/crosslingual-pm-eval-toolkit.git
cd crosslingual-pm-eval-toolkit
pip install -e .
```

Run the built-in synthetic verification demo across all four modules:

```bash
crosslingual-pm-eval demo
# or without installing:
PYTHONPATH=src python -m crosslingual_pm_eval demo
```

Run the full unit test suite:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Usage Examples

### 1. Paired Cluster Bootstrap

```python
from crosslingual_pm_eval import paired_cluster_bootstrap

result = paired_cluster_bootstrap(
    y_true=[0, 1, 0, 1, 0, 1],
    cluster_ids=["m1", "m1", "m2", "m2", "m3", "m3"],
    predictions_by_seed={
        "s1": {"C0": [0, 1, 0, 1, 0, 1], "C1": [0, 0, 0, 1, 0, 1]},
        "s2": {"C0": [0, 1, 0, 1, 0, 1], "C1": [0, 1, 1, 1, 0, 1]},
    },
    row_ids=["r1", "r2", "r3", "r4", "r5", "r6"],
    prediction_row_ids_by_seed={
        "s1": {"C0": ["r1", "r2", "r3", "r4", "r5", "r6"], "C1": ["r1", "r2", "r3", "r4", "r5", "r6"]},
        "s2": {"C0": ["r1", "r2", "r3", "r4", "r5", "r6"], "C1": ["r1", "r2", "r3", "r4", "r5", "r6"]},
    },
    comparisons=[("C1", "C0")],
    replicates=2000,
    seed=20261108,
)
print(result["estimands"]["instance_level"]["deltas"]["C1-C0"])
```

### 2. Fail-Closed Pre-Registration Protocol Lock

```python
import json
from pathlib import Path
from crosslingual_pm_eval import create_protocol_lock, verify_protocol_lock

lock = create_protocol_lock(
    repo_root=".",
    protocol_id="EXP-2026-V2",
    protocol_version="v2.0",
    purpose="confirm_eval",
    task="anomaly_detection",
    config_relpath="configs/experiment.json",
    decision_records=[("D1", "docs/preregistration.md")],
    split_manifest_path="splits/MANIFEST.json",
    code_relpaths=["src/evaluate.py"],
    seeds=[123, 2024, 999],
    approved_by=["Reviewer A", "Reviewer B"],
)
Path("protocol.lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")

provenance = verify_protocol_lock(
    "protocol.lock.json",
    repo_root=".",
    task="anomaly_detection",
    purpose="confirm_eval",
    split_dir="splits",
    required_decisions=("D1",),
)
```

### 3. Multi-Rater QA Agreement & FPC Stratified Estimation

```python
from crosslingual_pm_eval import compute_cohen_kappa, stratified_binary_estimate

kappa_res = compute_cohen_kappa(["1", "1", "0", "0", "1"], ["1", "0", "0", "0", "1"])
strat_res = stratified_binary_estimate(
    per_stratum_flags={"rare": [1, 0, 1], "common": [1, 1, 1, 0, 1, 1]},
    strata_population={"rare": 3, "common": 120},
)
```

---

## Data & Licensing Notice

This repository contains **evaluation software and synthetic unit tests only**. No third-party or restricted benchmark datasets, proprietary process model corpora, translated labels, or unpublished manuscript files are distributed here.

Licensed under the [MIT License](LICENSE).

## Author

**Nguyen Minh Hien**
Faculty of Information Systems, University of Information Technology (UIT), VNU-HCM
ORCID: [0009-0002-1199-2132](https://orcid.org/0009-0002-1199-2132)
