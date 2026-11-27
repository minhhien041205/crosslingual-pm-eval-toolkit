"""Dataset-agnostic scientific evaluation toolkit for cross-lingual & clustered NLP benchmarks."""

from .cluster_bootstrap import (
    cluster_mean_macro_f1,
    macro_f1,
    paired_cluster_bootstrap,
)
from .multiseed_diagnostics import (
    classify_cell_output,
    compute_flat_train_loss,
    compute_predicted_class_entropy_bits,
    summarize_arm_diagnostics,
    summarize_multiseed_table,
    summarize_seed_pair,
)
from .protocol_lock import (
    LOCK_KIND,
    ProtocolLockError,
    create_protocol_lock,
    resolve_repo_file,
    sha256_file,
    verify_protocol_lock,
)
from .qa_agreement import (
    compute_cohen_kappa,
    evaluate_rater_agreement,
    stratified_binary_estimate,
)

__version__ = "0.1.0"

__all__ = [
    "LOCK_KIND",
    "ProtocolLockError",
    "__version__",
    "classify_cell_output",
    "cluster_mean_macro_f1",
    "compute_cohen_kappa",
    "compute_flat_train_loss",
    "compute_predicted_class_entropy_bits",
    "create_protocol_lock",
    "evaluate_rater_agreement",
    "macro_f1",
    "paired_cluster_bootstrap",
    "resolve_repo_file",
    "sha256_file",
    "stratified_binary_estimate",
    "summarize_arm_diagnostics",
    "summarize_multiseed_table",
    "summarize_seed_pair",
    "verify_protocol_lock",
]
