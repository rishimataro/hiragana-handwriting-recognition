"""Shared run ID generation, CSV training history, and metadata logging (TRAIN-04, TRAIN-05)."""

from __future__ import annotations

import csv
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "learning_rate",
    "epoch_seconds",
)

_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_run_token(value: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("-", value.strip()).strip("-")
    return cleaned or "unknown"


def generate_run_id(
    model_name: str,
    dataset_version: str,
    *,
    variant: str = "baseline",
    seed: int = 42,
    timestamp: datetime | None = None,
    existing_roots: Sequence[str | Path] = (),
) -> str:
    """Create a collision-safe run ID following '<model>_<dataset>_<variant>_s<seed>_<YYYYMMDD-HHMM>'."""
    ts = timestamp or datetime.now().astimezone()
    base_id = (
        f"{_sanitize_run_token(model_name)}_"
        f"{_sanitize_run_token(dataset_version)}_"
        f"{_sanitize_run_token(variant)}_"
        f"s{seed}_"
        f"{ts.strftime('%Y%m%d-%H%M')}"
    )
    roots = [Path(root) for root in existing_roots]
    if not any((root / base_id).exists() for root in roots):
        return base_id

    suffix = 2
    while True:
        candidate = f"{base_id}-r{suffix:02d}"
        if not any((root / candidate).exists() for root in roots):
            return candidate
        suffix += 1


class HistoryCSVWriter:
    """Append-only CSV history writer with strict resume continuity checks."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read_rows(self) -> list[dict[str, str]]:
        """Read existing history rows if present, returning an empty list otherwise."""
        if not self.path.is_file():
            return []
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = tuple(reader.fieldnames or ())
            if fieldnames != HISTORY_COLUMNS:
                raise ValueError(
                    f"Invalid history header in {self.path}: expected {HISTORY_COLUMNS}, got {fieldnames}"
                )
            return list(reader)

    def validate_existing_history(self, *, expected_last_epoch: int) -> list[dict[str, str]]:
        """Verify existing history.csv covers sequential epochs 1..expected_last_epoch cleanly."""
        if expected_last_epoch < 0:
            raise ValueError(f"expected_last_epoch must be >= 0, got {expected_last_epoch!r}")
        if not self.path.is_file():
            if expected_last_epoch == 0:
                return []
            raise FileNotFoundError(
                f"Cannot resume at epoch {expected_last_epoch}: history file not found at {self.path}"
            )

        rows = self.read_rows()
        epochs = [int(row["epoch"]) for row in rows]
        expected_epochs = list(range(1, expected_last_epoch + 1))
        if epochs != expected_epochs:
            raise ValueError(
                f"History epoch sequence mismatch in {self.path}: "
                f"expected {expected_epochs}, got {epochs}"
            )
        return rows

    def append_epoch(
        self,
        *,
        epoch: int,
        train_loss: float,
        train_accuracy: float,
        val_loss: float,
        val_accuracy: float,
        learning_rate: float,
        epoch_seconds: float,
    ) -> Path:
        """Append a single completed epoch record to history.csv."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.is_file() or self.path.stat().st_size == 0
        if not write_header:
            existing = self.read_rows()
            if any(int(row["epoch"]) == epoch for row in existing):
                raise ValueError(f"Duplicate epoch {epoch} already recorded in {self.path}")

        row = {
            "epoch": str(epoch),
            "train_loss": f"{train_loss:.6f}",
            "train_accuracy": f"{train_accuracy:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_accuracy": f"{val_accuracy:.6f}",
            "learning_rate": f"{learning_rate:.8g}",
            "epoch_seconds": f"{epoch_seconds:.4f}",
        }
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
        return self.path


class RunLogger:
    """Structured run logger writing train.log and run_metadata.json without secrets."""

    def __init__(self, *, run_id: str, log_dir: str | Path) -> None:
        self.run_id = run_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "train.log"
        self.metadata_file = self.log_dir / "run_metadata.json"

        logger_name = f"hiragana.train.{run_id}"
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        if not self.logger.handlers:
            formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
            file_handler = logging.FileHandler(self.log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            self.logger.addHandler(stream_handler)

    def _flush_handlers(self) -> None:
        for handler in self.logger.handlers:
            handler.flush()

    def info(self, message: str) -> None:
        """Log an informational message to the run log file and stdout."""
        self.logger.info(message)
        self._flush_handlers()

    def error(self, message: str) -> None:
        """Log an error message to the run log file and stdout."""
        self.logger.error(message)
        self._flush_handlers()

    def write_metadata(self, metadata: Mapping[str, Any]) -> Path:
        """Persist run provenance metadata to run_metadata.json."""
        payload = dict(metadata)
        payload.setdefault("run_id", self.run_id)
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return self.metadata_file

    def close(self) -> None:
        """Flush and detach file handlers so temporary directories can be cleaned safely."""
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)
