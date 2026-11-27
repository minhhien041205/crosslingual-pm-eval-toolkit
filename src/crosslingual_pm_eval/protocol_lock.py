"""Fail-closed SHA-256 pre-registration protocol locks for scientific experiments.

A self-declared boolean such as ``{"locked": true}`` does not prove that a run
executed the pre-registered configuration, dataset split, and source code.
This module generates and verifies tamper-evident lock files binding:

- experiment configuration file (repo-relative path + SHA-256),
- pre-registration decision records (ID + path + SHA-256),
- frozen dataset split manifest SHA-256 (and optional subset hashes),
- exact source files executed (repo-relative path -> SHA-256),
- explicit seed list,
- authorization by two distinct approvers (or a hashed exploratory directive for
  explicitly permitted pilot/dev stages).

Any missing field, modified file, foreign split, path traversal, or protocol drift
raises ``ProtocolLockError`` with a stable ``E_LOCK_*`` error code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any

LOCK_KIND = "scientific-protocol-lock"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DATE_YYYY_MM_DD = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SUBSET_POLICIES = ("match", "record")
EXPLORATORY_KIND = "user_directed_exploratory_pilot"
DEFAULT_EXPLORATORY_PURPOSES: tuple[str, ...] = ("pilot_train", "dev_eval", "dev_full_train")


class ProtocolLockError(ValueError):
    """Raised when a protocol lock fails schema, hash, path, or governance checks."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def sha256_file(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_repo_file(repo_root: str | Path, relative: object, *, code: str = "E_LOCK_PATH") -> Path:
    """Resolve a safe repo-relative POSIX path inside ``repo_root``.

    Rejects empty paths, absolute paths, Windows drive prefixes, ``..`` segments,
    backslashes, symlinks escaping ``repo_root``, and non-file targets.
    """
    if not isinstance(relative, str) or not relative:
        raise ProtocolLockError(code, "path must be a non-empty repo-relative string")
    candidate = Path(relative)
    if candidate.is_absolute() or candidate.drive or ".." in candidate.parts or "\\" in relative:
        raise ProtocolLockError(code, f"unsafe path: {relative!r}")
    root = Path(repo_root).resolve()
    resolved = (root / candidate).resolve()
    if root != resolved and root not in resolved.parents:
        raise ProtocolLockError(code, f"path escapes repository root: {relative!r}")
    if not resolved.is_file():
        raise ProtocolLockError(code, f"file not found: {relative!r}")
    return resolved


def _validate_hex64(value: object, code: str, label: str) -> str:
    if not isinstance(value, str) or not HEX64.match(value):
        raise ProtocolLockError(code, f"{label} must be a lowercase 64-hex SHA-256")
    return value


def _verify_hashed_file(repo_root: Path, entry: object, code: str, label: str) -> dict[str, str]:
    if not isinstance(entry, dict):
        raise ProtocolLockError(code, f"{label} must be an object with path and sha256")
    resolved = resolve_repo_file(repo_root, entry.get("path"), code="E_LOCK_PATH")
    expected = _validate_hex64(entry.get("sha256"), code, f"{label} sha256")
    if sha256_file(resolved) != expected:
        raise ProtocolLockError(code, f"{label} modified since lock: {entry.get('path')}")
    return {"path": str(entry["path"]), "sha256": expected}


def _verify_exploratory_authorization(
    root: Path,
    entry: object,
    purpose: str,
    exploratory_purposes: Sequence[str],
) -> dict[str, Any]:
    if entry is None:
        raise ProtocolLockError("E_LOCK_APPROVERS", "approved_by must list at least two distinct people")
    if purpose not in exploratory_purposes:
        raise ProtocolLockError(
            "E_LOCK_APPROVERS",
            f"exploratory directive cannot authorize purpose {purpose!r}; two approvers required",
        )
    if not isinstance(entry, dict) or entry.get("kind") != EXPLORATORY_KIND:
        raise ProtocolLockError(
            "E_LOCK_EXPLORATORY",
            f"exploratory_authorization.kind must be {EXPLORATORY_KIND!r}",
        )
    directed_by = entry.get("directed_by")
    if not isinstance(directed_by, str) or not directed_by.strip():
        raise ProtocolLockError("E_LOCK_EXPLORATORY", "directed_by must be a non-empty string")
    date_val = entry.get("date")
    if not isinstance(date_val, str) or not DATE_YYYY_MM_DD.fullmatch(date_val):
        raise ProtocolLockError("E_LOCK_EXPLORATORY", "date must be formatted as YYYY-MM-DD")
    directive = _verify_hashed_file(root, entry.get("directive"), "E_LOCK_DIRECTIVE_HASH", "directive record")
    return {
        "mode": "exploratory_user_directive",
        "kind": EXPLORATORY_KIND,
        "directed_by": directed_by,
        "date": date_val,
        "directive": directive,
    }


def create_protocol_lock(
    *,
    repo_root: str | Path,
    protocol_id: str,
    protocol_version: str,
    purpose: str,
    task: str,
    config_relpath: str,
    decision_records: Sequence[tuple[str, str]],
    split_manifest_path: str | Path,
    code_relpaths: Sequence[str],
    seeds: Sequence[int],
    approved_by: Sequence[str],
    train_subset: Mapping[str, str] | None = None,
    exploratory_authorization: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema_version 1 protocol lock payload by hashing files in ``repo_root``."""
    root = Path(repo_root).resolve()
    cfg_path = resolve_repo_file(root, config_relpath)
    dec_entries = []
    for dec_id, relpath in decision_records:
        dec_path = resolve_repo_file(root, relpath)
        dec_entries.append({"id": dec_id, "path": relpath, "sha256": sha256_file(dec_path)})

    split_path = Path(split_manifest_path)
    if not split_path.is_file():
        raise ProtocolLockError("E_LOCK_SPLIT", f"split manifest not found: {split_path}")

    code_hashes: dict[str, str] = {}
    for relpath in sorted(set(code_relpaths)):
        resolved = resolve_repo_file(root, relpath)
        code_hashes[relpath] = sha256_file(resolved)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": LOCK_KIND,
        "protocol_id": protocol_id,
        "protocol_version": protocol_version,
        "purpose": purpose,
        "task": task,
        "config": {"path": config_relpath, "sha256": sha256_file(cfg_path)},
        "decision_records": dec_entries,
        "split_manifest_sha256": sha256_file(split_path),
        "train_subset": dict(train_subset) if train_subset is not None else None,
        "code": {"files": code_hashes},
        "seeds": list(seeds),
        "approved_by": list(approved_by),
    }
    if exploratory_authorization is not None:
        exp = dict(exploratory_authorization)
        if "directive_relpath" in exp:
            d_rel = str(exp.pop("directive_relpath"))
            d_path = resolve_repo_file(root, d_rel)
            exp["directive"] = {"path": d_rel, "sha256": sha256_file(d_path)}
        payload["exploratory_authorization"] = exp
    return payload


def verify_protocol_lock(
    lock_path: str | Path,
    *,
    repo_root: str | Path,
    task: str,
    purpose: str,
    split_dir: str | Path | None = None,
    split_manifest_sha256: str | None = None,
    train_subset: Mapping[str, object] | None = None,
    expected_protocol_version: str | None = None,
    required_decisions: Sequence[str] = (),
    exploratory_purposes: Sequence[str] = DEFAULT_EXPLORATORY_PURPOSES,
    subset_policy: str = "match",
) -> dict[str, Any]:
    """Verify a protocol lock file fail-closed and return audited provenance."""
    if subset_policy not in SUBSET_POLICIES:
        raise ValueError(f"unknown subset_policy {subset_policy!r}")

    lock_file = Path(lock_path)
    if not lock_file.is_file():
        raise ProtocolLockError("E_LOCK_MISSING", f"protocol lock not found: {lock_file}")
    try:
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolLockError("E_LOCK_UNREADABLE", "protocol lock is not valid UTF-8 JSON") from exc

    if not isinstance(lock, dict) or lock.get("schema_version") != 1 or lock.get("kind") != LOCK_KIND:
        raise ProtocolLockError("E_LOCK_SCHEMA", f"not a schema_version 1 {LOCK_KIND}")
    if lock.get("purpose") != purpose:
        raise ProtocolLockError("E_LOCK_PURPOSE", f"lock purpose {lock.get('purpose')!r} != {purpose!r}")
    if lock.get("task") != task:
        raise ProtocolLockError("E_LOCK_TASK", f"lock task {lock.get('task')!r} != {task!r}")

    for field in ("protocol_id", "protocol_version"):
        if not isinstance(lock.get(field), str) or not lock[field].strip():
            raise ProtocolLockError("E_LOCK_SCHEMA", f"{field} must be a non-empty string")
    if expected_protocol_version is not None and lock["protocol_version"] != expected_protocol_version:
        raise ProtocolLockError(
            "E_LOCK_PROTOCOL_CHANGED",
            f"lock protocol_version {lock['protocol_version']!r} != {expected_protocol_version!r}",
        )

    root = Path(repo_root)
    config = _verify_hashed_file(root, lock.get("config"), "E_LOCK_CONFIG_HASH", "config")

    records = lock.get("decision_records")
    if not isinstance(records, list) or not records:
        raise ProtocolLockError("E_LOCK_DECISIONS", "decision_records must be a non-empty list")
    verified_records: list[dict[str, str]] = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"].strip():
            raise ProtocolLockError("E_LOCK_DECISIONS", "each decision record must declare a non-empty id")
        verified = _verify_hashed_file(
            root, record, "E_LOCK_DECISION_HASH", f"decision record {record['id']}"
        )
        verified_records.append({"id": record["id"], **verified})

    missing = set(required_decisions) - {r["id"] for r in verified_records}
    if missing:
        raise ProtocolLockError("E_LOCK_DECISIONS", f"lock does not cite required decisions {sorted(missing)}")

    if split_dir is not None:
        split_manifest = Path(split_dir) / "MANIFEST.json"
        if not split_manifest.is_file():
            raise ProtocolLockError("E_LOCK_SPLIT", f"MANIFEST.json not found in {split_dir}")
        actual_split = sha256_file(split_manifest)
    elif isinstance(split_manifest_sha256, str) and HEX64.match(split_manifest_sha256):
        actual_split = split_manifest_sha256
    else:
        raise ProtocolLockError("E_LOCK_SPLIT", "split_dir or valid split_manifest_sha256 is required")

    if _validate_hex64(lock.get("split_manifest_sha256"), "E_LOCK_SPLIT", "split_manifest_sha256") != actual_split:
        raise ProtocolLockError("E_LOCK_SPLIT", "lock targets a different split manifest")

    locked_subset = lock.get("train_subset")
    if locked_subset is not None:
        if not isinstance(locked_subset, dict):
            raise ProtocolLockError("E_LOCK_SUBSET", "train_subset must be null or an object")
        for key in ("list_sha256", "manifest_sha256"):
            _validate_hex64(locked_subset.get(key), "E_LOCK_SUBSET", f"train_subset.{key}")

    actual_subset = (
        None
        if train_subset is None
        else {
            "list_sha256": train_subset.get("list_sha256"),
            "manifest_sha256": train_subset.get("manifest_sha256"),
        }
    )
    if subset_policy == "match" and (locked_subset is not None or actual_subset is not None):
        locked_pair = (
            None
            if locked_subset is None
            else {k: locked_subset.get(k) for k in ("list_sha256", "manifest_sha256")}
        )
        if locked_pair != actual_subset:
            raise ProtocolLockError("E_LOCK_SUBSET", "train_subset differs from locked subset")

    seeds = lock.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ProtocolLockError("E_LOCK_SEEDS", "seeds must be a non-empty list of distinct integers")

    code = lock.get("code")
    files = code.get("files") if isinstance(code, dict) else None
    if not isinstance(files, dict) or not files:
        raise ProtocolLockError("E_LOCK_CODE", "code.files must map repo-relative paths to SHA-256 digests")
    for relpath, expected in sorted(files.items()):
        resolved = resolve_repo_file(root, relpath, code="E_LOCK_PATH")
        expected_hex = _validate_hex64(expected, "E_LOCK_CODE", f"code hash for {relpath}")
        if sha256_file(resolved) != expected_hex:
            raise ProtocolLockError("E_LOCK_CODE_CHANGED", f"source file modified since lock: {relpath}")

    approvers = lock.get("approved_by")
    if not isinstance(approvers, list) or any(not isinstance(a, str) or not a.strip() for a in approvers):
        raise ProtocolLockError("E_LOCK_APPROVERS", "approved_by must be a list of non-empty names")

    authorization: dict[str, Any] = {"mode": "two_approvers"}
    if len({a.strip().casefold() for a in approvers}) < 2:
        authorization = _verify_exploratory_authorization(
            root, lock.get("exploratory_authorization"), purpose, exploratory_purposes
        )

    return {
        "authorization": authorization,
        "protocol_lock_sha256": sha256_file(lock_file),
        "protocol_id": lock["protocol_id"],
        "protocol_version": lock["protocol_version"],
        "purpose": purpose,
        "task": task,
        "config": config,
        "decision_records": verified_records,
        "split_manifest_sha256": lock["split_manifest_sha256"],
        "train_subset": locked_subset,
        "code_files": dict(sorted(files.items())),
        "seeds": seeds,
        "approved_by": approvers,
    }
