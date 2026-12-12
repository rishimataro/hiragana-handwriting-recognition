"""PyTorch-compatible Dataset and manifest validation for Hiragana 46-class images (DATA-07).

Reads frozen split manifests produced by DATA-05, enforces path containment under
``data_root`` and label range ``0..45``, applies deterministic DATA-04 preprocessing
(plus optional train-only image transforms), and returns CHW float tensors/lists and
int64 labels.
"""

from __future__ import annotations

import csv
import importlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from PIL import Image

from src.data.label_mapping import LabelMapping, load_label_mapping
from src.data.preprocessing import (
    PreprocessingConfig,
    image_to_chw_floats,
    preprocess_to_rgb_image,
    validate_preprocessing_config,
)
from src.data.split import SPLIT_FIELDS, SPLIT_NAMES

if TYPE_CHECKING:
    pass

SplitName = Literal["train", "validation", "test"]


def _optional_torch() -> Any | None:
    """Import PyTorch lazily when installed, returning None in lightweight CI environments."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


_TORCH = _optional_torch()
_DatasetBase: type[Any] = _TORCH.utils.data.Dataset if _TORCH is not None else object


@dataclass(frozen=True)
class ManifestRecord:
    """Single validated row from a split manifest CSV."""

    sample_id: str
    image_path: str
    label: int
    writer_id: str
    source_record_id: str
    resolved_path: Path


@dataclass(frozen=True)
class DatasetConfig:
    """Immutable dataset configuration adhering to the 46-class BCHW contract."""

    split: SplitName = "train"
    num_classes: int = 46
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    return_metadata: bool = False
    as_torch: bool | None = None
    cache_preprocessed: bool = False


def validate_dataset_config(config: DatasetConfig) -> DatasetConfig:
    """Validate split name, class count, and shared preprocessing configuration."""
    if config.split not in SPLIT_NAMES:
        raise ValueError(f"Unsupported split {config.split!r}; expected one of {SPLIT_NAMES}")
    if config.num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {config.num_classes!r}")
    validate_preprocessing_config(config.preprocessing)
    return config


def _resolve_manifest_image_path(
    raw_path: str,
    root_resolved: Path,
    *,
    sample_id: str,
    row_number: int,
) -> tuple[str, Path]:
    """Validate a relative POSIX manifest path and ensure it cannot escape data_root."""
    posix = raw_path.strip()
    pure = PurePosixPath(posix)
    if not posix or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(
            f"Row {row_number} (sample_id={sample_id!r}) has invalid relative image_path={raw_path!r}"
        )
    candidate = (root_resolved / Path(*pure.parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_number} (sample_id={sample_id!r}) image_path={raw_path!r} "
            f"escapes data_root {root_resolved}"
        ) from exc
    return posix, candidate


def _parse_manifest_label(
    raw_label: str,
    *,
    num_classes: int,
    sample_id: str,
    image_path: str,
    row_number: int,
) -> int:
    """Parse an integer class index and validate it falls within [0, num_classes)."""
    text = raw_label.strip()
    try:
        label = int(text)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_number} (sample_id={sample_id!r}, image_path={image_path!r}) "
            f"has non-integer label={raw_label!r}"
        ) from exc
    if label < 0 or label >= num_classes:
        raise ValueError(
            f"Row {row_number} (sample_id={sample_id!r}, image_path={image_path!r}) "
            f"has out-of-range label={label}; expected 0..{num_classes - 1}"
        )
    return label


def load_split_manifest(
    manifest_path: str | Path,
    data_root: str | Path,
    *,
    num_classes: int = 46,
    label_mapping: str | Path | LabelMapping | None = None,
) -> tuple[ManifestRecord, ...]:
    """Load and strictly validate a split manifest CSV against data_root and label bounds."""
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {manifest_file}")
    root_dir = Path(data_root)
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root_dir}")
    root_resolved = root_dir.resolve()

    if label_mapping is not None:
        mapping = (
            label_mapping
            if isinstance(label_mapping, LabelMapping)
            else load_label_mapping(label_mapping, expected_num_classes=num_classes)
        )
        if mapping.num_classes != num_classes:
            raise ValueError(
                f"LabelMapping class count ({mapping.num_classes}) != num_classes ({num_classes})"
            )

    records: list[ManifestRecord] = []
    seen_sample_ids: set[str] = set()
    with manifest_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        if fieldnames != SPLIT_FIELDS:
            raise ValueError(
                f"Invalid manifest columns in {manifest_file}: expected {SPLIT_FIELDS}, got {fieldnames}"
            )
        for row_number, row in enumerate(reader, start=2):
            sample_id = (row.get("sample_id") or "").strip()
            raw_image_path = row.get("image_path") or ""
            if not sample_id:
                raise ValueError(
                    f"Row {row_number} in {manifest_file} is missing sample_id "
                    f"(image_path={raw_image_path!r})"
                )
            if sample_id in seen_sample_ids:
                raise ValueError(
                    f"Duplicate sample_id={sample_id!r} at row {row_number} in {manifest_file}"
                )
            seen_sample_ids.add(sample_id)

            image_path, resolved_path = _resolve_manifest_image_path(
                raw_image_path,
                root_resolved,
                sample_id=sample_id,
                row_number=row_number,
            )
            label = _parse_manifest_label(
                row.get("label") or "",
                num_classes=num_classes,
                sample_id=sample_id,
                image_path=image_path,
                row_number=row_number,
            )
            records.append(
                ManifestRecord(
                    sample_id=sample_id,
                    image_path=image_path,
                    label=label,
                    writer_id=(row.get("writer_id") or "").strip(),
                    source_record_id=(row.get("source_record_id") or "").strip(),
                    resolved_path=resolved_path,
                )
            )

    if not records:
        raise ValueError(f"Split manifest is empty: {manifest_file}")
    return tuple(records)


def _ensure_finite_chw(
    chw: list[list[list[float]]],
    *,
    sample_id: str,
    image_path: str,
) -> None:
    """Ensure every normalized pixel value is finite (no NaN or Inf)."""
    for channel in chw:
        for row in channel:
            for value in row:
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite pixel value produced for sample_id={sample_id!r}, "
                        f"image_path={image_path!r}"
                    )


class HiraganaManifestDataset(_DatasetBase):
    """Manifest-backed dataset producing (image, label[, metadata]) items per split."""

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        *,
        split: SplitName = "train",
        config: DatasetConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        label_mapping: str | Path | LabelMapping | None = None,
        image_transform: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        resolved_cfg = (
            config
            if config is not None
            else DatasetConfig(
                split=split,
                preprocessing=preprocessing_config or PreprocessingConfig(),
            )
        )
        if config is not None and split != config.split:
            raise ValueError(
                f"Conflicting split arguments: split={split!r} vs config.split={config.split!r}"
            )
        self.config = validate_dataset_config(resolved_cfg)
        self.split: SplitName = self.config.split

        if image_transform is not None and self.split != "train":
            raise ValueError(
                "image_transform is restricted to split='train' only to avoid evaluation leakage"
            )
        self.image_transform = image_transform

        torch_mod = _optional_torch()
        if self.config.as_torch is True and torch_mod is None:
            raise RuntimeError(
                "PyTorch is required when as_torch=True; install torch or pass as_torch=False"
            )
        self._use_torch = (
            (torch_mod is not None) if self.config.as_torch is None else self.config.as_torch
        )
        self._epoch = 0
        self._rgb_cache: dict[int, tuple[tuple[int, int], bytes]] = {}
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.records = load_split_manifest(
            self.manifest_path,
            self.data_root,
            num_classes=self.config.num_classes,
            label_mapping=label_mapping,
        )

    def set_epoch(self, epoch: int) -> None:
        """Record the active epoch for external deterministic transforms."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch!r}")
        self._epoch = epoch

    def get_record(self, index: int) -> ManifestRecord:
        """Return the raw validated ManifestRecord for provenance and error tracking."""
        return self.records[index]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Any:
        if index < 0:
            index += len(self.records)
        if index < 0 or index >= len(self.records):
            raise IndexError(
                f"Dataset index {index} out of range for split={self.split!r} "
                f"(len={len(self.records)})"
            )

        record = self.records[index]
        try:
            cached = self._rgb_cache.get(index) if self.config.cache_preprocessed else None
            if cached is not None:
                rgb_image = Image.frombytes("RGB", cached[0], cached[1])
            else:
                rgb_image = preprocess_to_rgb_image(record.resolved_path, self.config.preprocessing)
                if self.config.cache_preprocessed:
                    self._rgb_cache[index] = (rgb_image.size, rgb_image.tobytes())
            if self.image_transform is not None:
                rgb_image = self.image_transform(rgb_image)
            if self._use_torch:
                torch_mod = _optional_torch()
                if torch_mod is None:  # pragma: no cover - guarded in __init__
                    raise RuntimeError("PyTorch became unavailable during dataset indexing")
                prep = self.config.preprocessing
                w_img, h_img = rgb_image.size
                raw = torch_mod.frombuffer(
                    bytearray(rgb_image.tobytes()),
                    dtype=torch_mod.uint8,
                ).reshape(h_img, w_img, prep.input_channels)
                tensor = raw.permute(2, 0, 1).to(dtype=torch_mod.float32).div_(255.0)
                mean_t = torch_mod.tensor(prep.mean, dtype=torch_mod.float32).view(-1, 1, 1)
                std_t = torch_mod.tensor(prep.std, dtype=torch_mod.float32).view(-1, 1, 1)
                image_out: Any = (tensor - mean_t) / std_t
                if not bool(torch_mod.isfinite(image_out).all().item()):
                    raise ValueError(
                        f"Non-finite pixel value produced for sample_id={record.sample_id!r}, "
                        f"image_path={record.image_path!r}"
                    )
                label_out: Any = torch_mod.tensor(record.label, dtype=torch_mod.long)
            else:
                chw = image_to_chw_floats(rgb_image, self.config.preprocessing)
                _ensure_finite_chw(chw, sample_id=record.sample_id, image_path=record.image_path)
                image_out = chw
                label_out = record.label
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing image file for sample_id={record.sample_id!r}, "
                f"split={self.split!r}, index={index}, image_path={record.image_path!r}, "
                f"resolved_path={record.resolved_path}: {exc}"
            ) from exc
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Corrupt or invalid image for sample_id={record.sample_id!r}, "
                f"split={self.split!r}, index={index}, image_path={record.image_path!r}: {exc}"
            ) from exc

        if not self.config.return_metadata:
            return image_out, label_out

        metadata = {
            "sample_id": record.sample_id,
            "image_path": record.image_path,
            "source_record_id": record.source_record_id,
            "writer_id": record.writer_id,
            "split": self.split,
            "index": index,
        }
        return image_out, label_out, metadata
