"""Atomic checkpoint save/load, schema validation, and trusted resume support (TRAIN-03, TRAIN-05)."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHECKPOINT_SCHEMA_VERSION = 1

REQUIRED_CHECKPOINT_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "model_key",
        "model_config",
        "resolved_config",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "early_stopping_state",
        "rng_state",
        "epoch",
        "val_loss",
        "val_accuracy",
        "best_metric",
        "dataset_version",
        "split_digest_sha256",
        "mapping_ref",
        "seed",
        "source_commit",
        "saved_at",
    }
)


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for checkpoint tensor serialization, but torch is not installed"
        ) from exc


def checkpoint_paths(checkpoint_root: str | Path, run_id: str) -> dict[str, Path]:
    """Resolve isolated best/last checkpoint paths for a specific run_id."""
    clean_id = str(run_id).strip()
    if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
        raise ValueError(f"Invalid run_id for checkpoint directory: {run_id!r}")
    run_dir = Path(checkpoint_root) / clean_id
    return {
        "dir": run_dir,
        "best": run_dir / "best.pt",
        "last": run_dir / "last.pt",
    }


def validate_checkpoint_payload(
    payload: Mapping[str, Any],
    *,
    expected_model_key: str | None = None,
    expected_dataset_version: str | None = None,
    expected_run_id: str | None = None,
    expected_seed: int | None = None,
    expected_split_digest: str | None = None,
    expected_mapping_ref: str | None = None,
) -> Mapping[str, Any]:
    """Validate checkpoint schema version, required keys, and provenance compatibility."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Checkpoint payload must be a mapping, got {type(payload).__name__}")

    missing = sorted(REQUIRED_CHECKPOINT_KEYS - set(payload.keys()))
    if missing:
        raise ValueError(f"Checkpoint is missing required field(s): {missing}")

    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported checkpoint schema_version={payload['schema_version']!r}; "
            f"expected {CHECKPOINT_SCHEMA_VERSION}"
        )

    if expected_model_key is not None and payload["model_key"] != expected_model_key:
        raise ValueError(
            f"Checkpoint model_key mismatch: expected {expected_model_key!r}, "
            f"got {payload['model_key']!r}"
        )
    if (
        expected_dataset_version is not None
        and payload["dataset_version"] != expected_dataset_version
    ):
        raise ValueError(
            f"Checkpoint dataset_version mismatch: expected {expected_dataset_version!r}, "
            f"got {payload['dataset_version']!r}"
        )
    if expected_run_id is not None and payload["run_id"] != expected_run_id:
        raise ValueError(
            f"Checkpoint run_id mismatch: expected {expected_run_id!r}, got {payload['run_id']!r}"
        )
    if expected_seed is not None and payload["seed"] != expected_seed:
        raise ValueError(
            f"Checkpoint seed mismatch: expected {expected_seed!r}, got {payload['seed']!r}"
        )
    if (
        expected_split_digest is not None
        and payload.get("split_digest_sha256") is not None
        and payload["split_digest_sha256"] != expected_split_digest
    ):
        raise ValueError(
            "Checkpoint split_digest_sha256 mismatch: "
            f"expected {expected_split_digest!r}, got {payload['split_digest_sha256']!r}"
        )
    if expected_mapping_ref is not None and payload["mapping_ref"] != expected_mapping_ref:
        raise ValueError(
            f"Checkpoint mapping_ref mismatch: expected {expected_mapping_ref!r}, "
            f"got {payload['mapping_ref']!r}"
        )
    return payload


def _atomic_torch_save(payload: Mapping[str, Any], target_path: Path) -> Path:
    torch_mod = _require_torch()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        torch_mod.save(dict(payload), tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def save_checkpoint(
    *,
    checkpoint_root: str | Path,
    run_id: str,
    model: Any,
    optimizer: Any,
    scheduler: Any | None,
    early_stopping_state: Mapping[str, Any] | None,
    epoch: int,
    val_loss: float,
    val_accuracy: float | None,
    best_metric: float,
    is_best: bool,
    model_key: str,
    model_config: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
    dataset_version: str,
    split_digest_sha256: str | None,
    mapping_ref: str,
    seed: int,
    save_last: bool = True,
    save_best: bool = True,
    rng_state: Mapping[str, Any] | None = None,
    source_commit: str | None = None,
) -> dict[str, Path]:
    """Atomically write last.pt and (when improved) best.pt under '<checkpoint_root>/<run_id>/'."""
    paths = checkpoint_paths(checkpoint_root, run_id)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_id": run_id,
        "model_key": model_key,
        "model_config": dict(model_config),
        "resolved_config": dict(resolved_config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "early_stopping_state": dict(early_stopping_state) if early_stopping_state else None,
        "rng_state": dict(rng_state) if rng_state else None,
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy) if val_accuracy is not None else None,
        "best_metric": float(best_metric),
        "dataset_version": dataset_version,
        "split_digest_sha256": split_digest_sha256,
        "mapping_ref": mapping_ref,
        "seed": int(seed),
        "source_commit": source_commit,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    written: dict[str, Path] = {}
    if save_last:
        written["last"] = _atomic_torch_save(payload, paths["last"])
    if save_best and is_best:
        written["best"] = _atomic_torch_save(payload, paths["best"])
    return written


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    map_location: str | Any = "cpu",
    trusted: bool = True,
    expected_model_key: str | None = None,
    expected_dataset_version: str | None = None,
    expected_run_id: str | None = None,
    expected_seed: int | None = None,
    expected_split_digest: str | None = None,
    expected_mapping_ref: str | None = None,
) -> dict[str, Any]:
    """Load and validate a trusted checkpoint file with explicit map_location."""
    if not trusted:
        raise ValueError(
            "Refusing to deserialize untrusted checkpoint; pass trusted=True only for verified artifacts"
        )
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")

    torch_mod = _require_torch()
    payload = torch_mod.load(path, map_location=map_location, weights_only=False)
    validate_checkpoint_payload(
        payload,
        expected_model_key=expected_model_key,
        expected_dataset_version=expected_dataset_version,
        expected_run_id=expected_run_id,
        expected_seed=expected_seed,
        expected_split_digest=expected_split_digest,
        expected_mapping_ref=expected_mapping_ref,
    )
    return dict(payload)


def restore_checkpoint_into(
    payload: Mapping[str, Any],
    *,
    model: Any,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
) -> None:
    """Restore model, optimizer, and optional scheduler states with contextual mismatch errors."""
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to restore model_state_dict for model_key={payload.get('model_key')!r}: {exc}"
        ) from exc

    if optimizer is not None:
        try:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        except Exception as exc:
            raise RuntimeError(f"Failed to restore optimizer_state_dict: {exc}") from exc

    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        try:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        except Exception as exc:
            raise RuntimeError(f"Failed to restore scheduler_state_dict: {exc}") from exc
