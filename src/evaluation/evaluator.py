"""Shared PyTorch model evaluator with deterministic ordering and leakage guards (EVAL-01).

Runs strictly in ``model.eval()`` and ``torch.no_grad()`` without modifying weights,
enforces deterministic non-shuffled / non-augmented evaluation loaders, checks checkpoint
compatibility, transfers outputs off GPU batch-by-batch, and preserves manifest provenance.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.training.checkpoint import load_checkpoint, restore_checkpoint_into
from src.utils.device import collect_device_metadata, resolve_device


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to run model evaluation, but torch is not installed"
        ) from exc


def _validate_eval_loader(loader: Any) -> None:
    """Reject shuffled, drop_last, or augmented DataLoaders during evaluation."""
    if bool(getattr(loader, "drop_last", False)):
        raise ValueError(
            "Evaluation DataLoader must have drop_last=False so no samples are dropped"
        )

    if bool(getattr(loader, "shuffle", False)):
        raise ValueError("Evaluation DataLoader must have shuffle=False to preserve manifest order")

    sampler = getattr(loader, "sampler", None)
    if sampler is not None and sampler.__class__.__name__ == "RandomSampler":
        raise ValueError(
            "Evaluation DataLoader uses RandomSampler; evaluation requires deterministic ordering"
        )

    dataset = getattr(loader, "dataset", None)
    if dataset is not None and getattr(dataset, "image_transform", None) is not None:
        raise ValueError(
            "Evaluation dataset has an image_transform attached; augmentation is forbidden during evaluation"
        )


def _extract_batch_provenance(
    batch: tuple[Any, ...],
    *,
    dataset: Any,
    offset: int,
    batch_size: int,
) -> tuple[list[str], list[str | None], list[str | None]]:
    """Extract deterministic sample_id, image_path, and resolved_path for a batch."""
    if len(batch) >= 3 and isinstance(batch[2], list):
        metas = batch[2]
        if len(metas) != batch_size:
            raise ValueError(f"Batch metadata length ({len(metas)}) != batch_size ({batch_size})")
        sample_ids: list[str] = []
        image_paths: list[str | None] = []
        resolved_paths: list[str | None] = []
        for local_idx, meta in enumerate(metas):
            if not isinstance(meta, Mapping):
                raise ValueError(f"Expected metadata mapping, got {type(meta).__name__}")
            sid = str(meta.get("sample_id") or f"idx_{offset + local_idx:05d}")
            img_p = meta.get("image_path")
            res_p = meta.get("resolved_path")
            if res_p is None and dataset is not None and hasattr(dataset, "get_record"):
                rec_idx = int(meta.get("index", offset + local_idx))
                rec = dataset.get_record(rec_idx)
                res_p = str(rec.resolved_path)
                if img_p is None:
                    img_p = rec.image_path
            sample_ids.append(sid)
            image_paths.append(str(img_p) if img_p is not None else None)
            resolved_paths.append(str(res_p) if res_p is not None else None)
        return sample_ids, image_paths, resolved_paths

    sample_ids = []
    image_paths = []
    resolved_paths = []
    has_get_record = dataset is not None and hasattr(dataset, "get_record")
    for local_idx in range(batch_size):
        global_idx = offset + local_idx
        if has_get_record:
            rec = dataset.get_record(global_idx)
            sample_ids.append(str(rec.sample_id))
            image_paths.append(str(rec.image_path))
            resolved_paths.append(str(rec.resolved_path))
        else:
            sample_ids.append(f"idx_{global_idx:05d}")
            image_paths.append(None)
            resolved_paths.append(None)
    return sample_ids, image_paths, resolved_paths


def evaluate_model(
    model: Any,
    loader: Any,
    *,
    device: str | Any = "auto",
    num_classes: int = 46,
    checkpoint_path: str | Path | None = None,
    trusted_checkpoint: bool = True,
    expected_model_key: str | None = None,
    expected_dataset_version: str | None = None,
    expected_split_digest: str | None = None,
    expected_mapping_ref: str | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a model in eval/no_grad mode and collect ordered logits, predictions, and targets."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")
    if max_batches is not None and (
        isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 1
    ):
        raise ValueError(f"max_batches must be >= 1 when set, got {max_batches!r}")

    _validate_eval_loader(loader)
    torch_mod = _require_torch()
    resolved_device = resolve_device(device) if isinstance(device, str) else device
    device_meta = collect_device_metadata(resolved_device)

    checkpoint_meta: dict[str, Any] | None = None
    if checkpoint_path is not None:
        ckpt = load_checkpoint(
            checkpoint_path,
            map_location=resolved_device,
            trusted=trusted_checkpoint,
            expected_model_key=expected_model_key,
            expected_dataset_version=expected_dataset_version,
            expected_split_digest=expected_split_digest,
            expected_mapping_ref=expected_mapping_ref,
        )
        restore_checkpoint_into(ckpt, model=model)
        checkpoint_meta = {
            "checkpoint_path": str(Path(checkpoint_path)),
            "run_id": ckpt.get("run_id"),
            "model_key": ckpt.get("model_key"),
            "epoch": ckpt.get("epoch"),
            "val_loss": ckpt.get("val_loss"),
            "val_accuracy": ckpt.get("val_accuracy"),
            "best_metric": ckpt.get("best_metric"),
            "dataset_version": ckpt.get("dataset_version"),
            "split_digest_sha256": ckpt.get("split_digest_sha256"),
            "mapping_ref": ckpt.get("mapping_ref"),
            "seed": ckpt.get("seed"),
            "source_commit": ckpt.get("source_commit"),
            "saved_at": ckpt.get("saved_at"),
        }

    model.to(resolved_device)
    model.eval()

    dataset = getattr(loader, "dataset", None)
    all_logits: list[list[float]] = []
    all_predictions: list[int] = []
    all_targets: list[int] = []
    all_sample_ids: list[str] = []
    all_image_paths: list[str | None] = []
    all_resolved_paths: list[str | None] = []

    offset = 0
    with torch_mod.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images, labels = batch[0], batch[1]

            if not isinstance(images, torch_mod.Tensor) or images.ndim != 4:
                shape = getattr(images, "shape", type(images).__name__)
                raise ValueError(
                    f"Eval batch {batch_idx}: expected 4D BCHW image tensor, got {shape!r}"
                )
            batch_size = int(images.shape[0])
            if batch_size < 1:
                raise ValueError(f"Eval batch {batch_idx}: received empty batch")
            if not bool(torch_mod.isfinite(images).all().item()):
                raise ValueError(f"Eval batch {batch_idx}: input image tensor contains NaN or Inf")

            if not isinstance(labels, torch_mod.Tensor) or labels.ndim != 1:
                shape = getattr(labels, "shape", type(labels).__name__)
                raise ValueError(f"Eval batch {batch_idx}: expected 1D label tensor, got {shape!r}")
            if int(labels.shape[0]) != batch_size:
                raise ValueError(
                    f"Eval batch {batch_idx}: image/label batch size mismatch "
                    f"({batch_size} vs {int(labels.shape[0])})"
                )
            if labels.is_floating_point() or labels.is_complex():
                raise ValueError(
                    f"Eval batch {batch_idx}: labels must be integer dtype, got {labels.dtype}"
                )
            label_min = int(labels.min().item())
            label_max = int(labels.max().item())
            if label_min < 0 or label_max >= num_classes:
                raise ValueError(
                    f"Eval batch {batch_idx}: labels [{label_min}, {label_max}] outside "
                    f"0..{num_classes - 1}"
                )

            images_dev = images.to(device=resolved_device, dtype=torch_mod.float32)
            logits_dev = model(images_dev)
            if not isinstance(logits_dev, torch_mod.Tensor) or logits_dev.ndim != 2:
                shape = getattr(logits_dev, "shape", type(logits_dev).__name__)
                raise ValueError(
                    f"Eval batch {batch_idx}: expected 2D logits tensor, got {shape!r}"
                )
            if tuple(logits_dev.shape) != (batch_size, num_classes):
                raise ValueError(
                    f"Eval batch {batch_idx}: expected logits shape ({batch_size}, {num_classes}), "
                    f"got {tuple(logits_dev.shape)}"
                )
            if not bool(torch_mod.isfinite(logits_dev).all().item()):
                raise ValueError(f"Eval batch {batch_idx}: model logits contain NaN or Inf")

            # Immediately move outputs to CPU to avoid GPU memory accumulation across batches.
            logits_cpu = logits_dev.detach().to(device="cpu", dtype=torch_mod.float32)
            preds_cpu = logits_cpu.argmax(dim=1).to(dtype=torch_mod.long)
            targets_cpu = labels.detach().to(device="cpu", dtype=torch_mod.long)

            sids, img_paths, res_paths = _extract_batch_provenance(
                batch, dataset=dataset, offset=offset, batch_size=batch_size
            )
            all_logits.extend(logits_cpu.tolist())
            all_predictions.extend(int(v) for v in preds_cpu.tolist())
            all_targets.extend(int(v) for v in targets_cpu.tolist())
            all_sample_ids.extend(sids)
            all_image_paths.extend(img_paths)
            all_resolved_paths.extend(res_paths)
            offset += batch_size

    if offset == 0:
        raise ValueError("Evaluation DataLoader yielded zero samples")

    if max_batches is None and dataset is not None:
        try:
            expected_n = len(dataset)
        except TypeError:
            expected_n = None
        if expected_n is not None and offset != expected_n:
            raise ValueError(
                f"Evaluated sample count ({offset}) does not match dataset size ({expected_n})"
            )

    split_name = getattr(dataset, "split", None) or getattr(loader, "split", None)
    return {
        "split": split_name,
        "num_classes": num_classes,
        "n_samples": offset,
        "logits": all_logits,
        "predictions": all_predictions,
        "targets": all_targets,
        "sample_ids": all_sample_ids,
        "image_paths": all_image_paths,
        "resolved_paths": all_resolved_paths,
        "device": device_meta,
        "checkpoint_metadata": checkpoint_meta,
    }
