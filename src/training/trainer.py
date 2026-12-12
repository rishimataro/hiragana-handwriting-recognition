"""Shared PyTorch training, validation, and epoch orchestration engine (TRAIN-01, TRAIN-04, TRAIN-05)."""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.training.checkpoint import (
    load_checkpoint,
    restore_checkpoint_into,
    save_checkpoint,
)
from src.training.early_stopping import EarlyStopping, EarlyStoppingConfig
from src.training.optimizer import build_loss, build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.config import save_resolved_config, validate_config
from src.utils.device import collect_device_metadata, resolve_device
from src.utils.logger import HistoryCSVWriter, RunLogger
from src.utils.seed import capture_rng_state, restore_rng_state, set_seed


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to execute training/validation loops, but torch is not installed"
        ) from exc


def _guard_no_test_split(loader: Any, *, context: str, allow_test: bool = False) -> None:
    if allow_test:
        return
    dataset = getattr(loader, "dataset", None)
    split = getattr(dataset, "split", None) or getattr(loader, "split", None)
    if split == "test":
        raise ValueError(
            f"Refusing to use 'test' split inside {context}; test data is forbidden during training/validation"
        )


def _validate_batch(
    torch_mod: Any,
    images: Any,
    labels: Any,
    *,
    num_classes: int,
    batch_index: int,
) -> int:
    if not isinstance(images, torch_mod.Tensor) or images.ndim != 4:
        shape = getattr(images, "shape", type(images).__name__)
        raise ValueError(f"Batch {batch_index}: expected 4D BCHW image tensor, got {shape!r}")
    batch_size = int(images.shape[0])
    if batch_size < 1:
        raise ValueError(f"Batch {batch_index}: received empty batch")
    if not bool(torch_mod.isfinite(images).all().item()):
        raise ValueError(f"Batch {batch_index}: input image tensor contains NaN or Inf")

    if not isinstance(labels, torch_mod.Tensor) or labels.ndim != 1:
        shape = getattr(labels, "shape", type(labels).__name__)
        raise ValueError(f"Batch {batch_index}: expected 1D label tensor, got {shape!r}")
    if int(labels.shape[0]) != batch_size:
        raise ValueError(
            f"Batch {batch_index}: batch size mismatch between images ({batch_size}) "
            f"and labels ({int(labels.shape[0])})"
        )
    if labels.is_floating_point() or labels.is_complex():
        raise ValueError(
            f"Batch {batch_index}: labels must be integer dtype (torch.long), got {labels.dtype}"
        )

    label_min = int(labels.min().item())
    label_max = int(labels.max().item())
    if label_min < 0 or label_max >= num_classes:
        raise ValueError(
            f"Batch {batch_index}: label values [{label_min}, {label_max}] out of range "
            f"for num_classes={num_classes} (expected 0..{num_classes - 1})"
        )
    return batch_size


def _validate_logits(
    torch_mod: Any,
    logits: Any,
    *,
    batch_size: int,
    num_classes: int,
    batch_index: int,
) -> None:
    if not isinstance(logits, torch_mod.Tensor) or logits.ndim != 2:
        shape = getattr(logits, "shape", type(logits).__name__)
        raise ValueError(f"Batch {batch_index}: model output must be 2D logits, got {shape!r}")
    if tuple(logits.shape) != (batch_size, num_classes):
        raise ValueError(
            f"Batch {batch_index}: expected logits shape ({batch_size}, {num_classes}), "
            f"got {tuple(logits.shape)}"
        )


def _set_loader_epoch(loader: Any, epoch: int) -> None:
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)
        return
    dataset = getattr(loader, "dataset", None)
    if dataset is not None and hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)


def train_one_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    device: Any,
    *,
    num_classes: int = 46,
    max_batches: int | None = None,
    progress_fn: Any | None = None,
    log_interval: int = 100,
) -> dict[str, Any]:
    """Run one supervised training epoch and return sample-weighted loss and accuracy."""
    _guard_no_test_split(loader, context="train_one_epoch", allow_test=False)
    torch_mod = _require_torch()

    model.to(device)
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = 0
    try:
        planned_batches: int | None = len(loader)
    except TypeError:
        planned_batches = None
    if max_batches is not None and planned_batches is not None:
        planned_batches = min(planned_batches, max_batches)

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images, labels = batch[0], batch[1]
        batch_size = _validate_batch(
            torch_mod, images, labels, num_classes=num_classes, batch_index=batch_idx
        )
        images = images.to(device=device, dtype=torch_mod.float32)
        labels = labels.to(device=device, dtype=torch_mod.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        _validate_logits(
            torch_mod, logits, batch_size=batch_size, num_classes=num_classes, batch_index=batch_idx
        )
        loss = criterion(logits, labels)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite training loss at batch {batch_idx}: {loss_val!r}")

        loss.backward()
        optimizer.step()

        preds = logits.detach().argmax(dim=1)
        total_correct += int((preds == labels).sum().item())
        total_loss += loss_val * batch_size
        total_samples += batch_size
        num_batches += 1

        if progress_fn is not None and (
            num_batches == 1 or (log_interval > 0 and num_batches % log_interval == 0)
        ):
            total_str = str(planned_batches) if planned_batches is not None else "?"
            progress_fn(
                f"  batch {num_batches}/{total_str} | running_loss={total_loss / total_samples:.4f}"
            )

    if total_samples == 0:
        raise ValueError("train_one_epoch received zero samples from train_loader")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "num_samples": total_samples,
        "num_batches": num_batches,
    }


def validate(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    *,
    num_classes: int = 46,
    allow_test: bool = False,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate model in eval()/no_grad() mode and return sample-weighted loss and accuracy."""
    _guard_no_test_split(loader, context="validate", allow_test=allow_test)
    torch_mod = _require_torch()

    model.to(device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = 0

    with torch_mod.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images, labels = batch[0], batch[1]
            batch_size = _validate_batch(
                torch_mod, images, labels, num_classes=num_classes, batch_index=batch_idx
            )
            images = images.to(device=device, dtype=torch_mod.float32)
            labels = labels.to(device=device, dtype=torch_mod.long)

            logits = model(images)
            _validate_logits(
                torch_mod,
                logits,
                batch_size=batch_size,
                num_classes=num_classes,
                batch_index=batch_idx,
            )
            loss = criterion(logits, labels)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite validation loss at batch {batch_idx}: {loss_val!r}")

            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_loss += loss_val * batch_size
            total_samples += batch_size
            num_batches += 1

    if total_samples == 0:
        raise ValueError("validate received zero samples from val_loader")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "num_samples": total_samples,
        "num_batches": num_batches,
    }


def _extract_monitor_metric(
    monitor: str,
    train_metrics: Mapping[str, Any],
    val_metrics: Mapping[str, Any],
) -> float:
    mapping = {
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "train_loss": train_metrics["loss"],
        "train_accuracy": train_metrics["accuracy"],
    }
    if monitor not in mapping:
        raise ValueError(
            f"Unsupported monitor metric {monitor!r}; expected one of {sorted(mapping)}"
        )
    return float(mapping[monitor])


def _is_better(value: float, best_value: float | None, *, mode: str) -> bool:
    if best_value is None:
        return True
    if mode == "min":
        return value < best_value
    return value > best_value


def fit(
    *,
    model: Any,
    train_loader: Any,
    val_loader: Any,
    config: Mapping[str, Any],
    run_id: str,
    output_root: str | Path = "artifacts",
    resume_from: str | Path | None = None,
    max_batches: int | None = None,
    source_commit: str | None = None,
    split_digest_sha256: str | None = None,
) -> dict[str, Any]:
    """Execute full training loop with logging, checkpointing, early stopping, and resume."""
    _guard_no_test_split(train_loader, context="fit(train_loader)", allow_test=False)
    _guard_no_test_split(val_loader, context="fit(val_loader)", allow_test=False)

    resolved = validate_config(config, require_model=True)
    seed_meta = set_seed(
        int(resolved["seed"]),
        deterministic=bool(resolved["runtime"].get("deterministic", True)),
    )
    device = resolve_device(str(resolved["runtime"].get("device", "auto")))
    device_meta = collect_device_metadata(device)

    model.to(device)
    num_classes = int(resolved["data_contract"]["num_classes"])
    training_cfg = resolved["training"]
    total_epochs = int(training_cfg["epochs"])
    model_cfg = resolved["model"]
    model_key = str(model_cfg["name"])
    dataset_cfg = resolved.get("dataset") or {}
    dataset_version = str(dataset_cfg.get("version") or "unspecified")
    mapping_ref = str(dataset_cfg.get("label_mapping") or "data/manifests/label_mapping.json")

    criterion = build_loss(
        str(training_cfg["loss"]),
        label_smoothing=float(training_cfg.get("label_smoothing", 0.0)),
    )
    optimizer = build_optimizer(
        model,
        training_cfg["optimizer"],
        learning_rate=float(training_cfg["learning_rate"]),
    )
    scheduler = build_scheduler(
        optimizer,
        training_cfg.get("scheduler"),
        epochs=total_epochs,
    )

    es_raw = training_cfg.get("early_stopping", {})
    early_stopping = EarlyStopping(
        EarlyStoppingConfig(
            enabled=bool(es_raw.get("enabled", True)),
            monitor=str(es_raw.get("monitor", "val_loss")),
            mode=str(es_raw.get("mode", "min")),
            patience=int(es_raw.get("patience", 5)),
            min_delta=float(es_raw.get("min_delta", 0.0)),
        )
    )

    ckpt_cfg = resolved["checkpoint"]
    checkpoint_root = Path(ckpt_cfg["directory"])
    out_root = Path(output_root)
    log_dir = out_root / "logs" / run_id
    history_writer = HistoryCSVWriter(log_dir / "history.csv")
    run_logger = RunLogger(run_id=run_id, log_dir=log_dir)
    resolved_config_path = save_resolved_config(resolved, log_dir / "resolved_config.yaml")

    ckpt_monitor = str(ckpt_cfg.get("monitor", "val_loss"))
    ckpt_mode = str(ckpt_cfg.get("mode", "min"))
    every_n_epochs = int(ckpt_cfg.get("every_n_epochs", 1))
    save_best_flag = bool(ckpt_cfg.get("save_best", True))
    save_last_flag = bool(ckpt_cfg.get("save_last", True))

    start_epoch = 1
    best_ckpt_metric: float | None = None
    best_epoch = 0
    history_records: list[dict[str, Any]] = []
    stop_reason = "max_epochs"

    try:
        if resume_from is not None:
            ckpt = load_checkpoint(
                resume_from,
                map_location=device,
                trusted=True,
                expected_model_key=model_key,
                expected_dataset_version=dataset_version,
                expected_seed=int(resolved["seed"]),
                expected_split_digest=split_digest_sha256,
                expected_mapping_ref=mapping_ref,
            )
            restore_checkpoint_into(ckpt, model=model, optimizer=optimizer, scheduler=scheduler)
            early_stopping.load_state_dict(ckpt.get("early_stopping_state"))
            restore_rng_state(ckpt.get("rng_state"))
            resumed_epoch = int(ckpt["epoch"])
            best_ckpt_metric = float(ckpt["best_metric"])
            history_writer.validate_existing_history(expected_last_epoch=resumed_epoch)
            start_epoch = resumed_epoch + 1
            run_logger.info(
                f"Resumed run_id={run_id} from {resume_from} at epoch={resumed_epoch}; "
                f"continuing at epoch={start_epoch}/{total_epochs}"
            )

        run_logger.write_metadata(
            {
                "run_id": run_id,
                "status": "running",
                "stop_reason": None,
                "model_key": model_key,
                "dataset_version": dataset_version,
                "split_digest_sha256": split_digest_sha256,
                "mapping_ref": mapping_ref,
                "seed": int(resolved["seed"]),
                "seed_policy": seed_meta,
                "device": device_meta,
                "source_commit": source_commit,
                "resolved_config_path": str(resolved_config_path),
                "history_path": str(history_writer.path),
                "checkpoint_dir": str(checkpoint_root / run_id),
            }
        )

        run_logger.info(
            f"Starting run_id={run_id} | model={model_key} | device={device} "
            f"| epochs={start_epoch}..{total_epochs}"
        )
        last_completed_epoch = start_epoch - 1
        for epoch in range(start_epoch, total_epochs + 1):
            t0 = time.perf_counter()
            _set_loader_epoch(train_loader, epoch - 1)

            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                num_classes=num_classes,
                max_batches=max_batches,
                progress_fn=run_logger.info if epoch == start_epoch else None,
            )
            val_metrics = validate(
                model,
                val_loader,
                criterion,
                device,
                num_classes=num_classes,
                allow_test=False,
                max_batches=max_batches,
            )

            current_lr = float(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                scheduler.step()

            epoch_seconds = time.perf_counter() - t0
            history_writer.append_epoch(
                epoch=epoch,
                train_loss=float(train_metrics["loss"]),
                train_accuracy=float(train_metrics["accuracy"]),
                val_loss=float(val_metrics["loss"]),
                val_accuracy=float(val_metrics["accuracy"]),
                learning_rate=current_lr,
                epoch_seconds=epoch_seconds,
            )

            es_metric = _extract_monitor_metric(
                early_stopping.config.monitor, train_metrics, val_metrics
            )
            decision = early_stopping.step(es_metric, epoch=epoch)

            ckpt_val = _extract_monitor_metric(ckpt_monitor, train_metrics, val_metrics)
            is_best = _is_better(ckpt_val, best_ckpt_metric, mode=ckpt_mode)
            if is_best:
                best_ckpt_metric = ckpt_val
                best_epoch = epoch

            should_save_last = save_last_flag and (
                (epoch % every_n_epochs == 0) or epoch == total_epochs or decision.should_stop
            )
            assert best_ckpt_metric is not None
            save_checkpoint(
                checkpoint_root=checkpoint_root,
                run_id=run_id,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                early_stopping_state=early_stopping.state_dict(),
                rng_state=capture_rng_state(),
                epoch=epoch,
                val_loss=float(val_metrics["loss"]),
                val_accuracy=float(val_metrics["accuracy"]),
                best_metric=best_ckpt_metric,
                is_best=is_best,
                save_last=should_save_last,
                save_best=save_best_flag,
                model_key=model_key,
                model_config=model_cfg,
                resolved_config=resolved,
                dataset_version=dataset_version,
                split_digest_sha256=split_digest_sha256,
                mapping_ref=mapping_ref,
                seed=int(resolved["seed"]),
                source_commit=source_commit,
            )

            epoch_record = {
                "epoch": epoch,
                "train_loss": float(train_metrics["loss"]),
                "train_accuracy": float(train_metrics["accuracy"]),
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "learning_rate": current_lr,
                "epoch_seconds": epoch_seconds,
                "is_best": is_best,
            }
            history_records.append(epoch_record)
            last_completed_epoch = epoch
            run_logger.info(
                f"epoch={epoch}/{total_epochs} train_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} lr={current_lr:.6g} is_best={is_best}"
            )

            if decision.should_stop:
                stop_reason = "early_stop"
                run_logger.info(
                    f"Early stopping triggered at epoch {epoch} (best_epoch={decision.best_epoch})"
                )
                break

        status = "completed"
        run_logger.write_metadata(
            {
                "run_id": run_id,
                "status": status,
                "stop_reason": stop_reason,
                "last_epoch": last_completed_epoch,
                "best_epoch": best_epoch,
                "best_metric": best_ckpt_metric,
                "model_key": model_key,
                "dataset_version": dataset_version,
                "split_digest_sha256": split_digest_sha256,
                "mapping_ref": mapping_ref,
                "seed": int(resolved["seed"]),
                "seed_policy": seed_meta,
                "device": device_meta,
                "source_commit": source_commit,
                "resolved_config_path": str(resolved_config_path),
                "history_path": str(history_writer.path),
                "checkpoint_dir": str(checkpoint_root / run_id),
            }
        )
        return {
            "run_id": run_id,
            "status": status,
            "stop_reason": stop_reason,
            "last_epoch": last_completed_epoch,
            "best_epoch": best_epoch,
            "best_metric": best_ckpt_metric,
            "history": history_records,
            "checkpoint_dir": checkpoint_root / run_id,
            "log_dir": log_dir,
        }
    except Exception as exc:
        run_logger.error(f"Training failed: {exc}")
        run_logger.write_metadata(
            {
                "run_id": run_id,
                "status": "failed",
                "stop_reason": f"error: {exc}",
                "model_key": model_key,
                "dataset_version": dataset_version,
                "seed": int(resolved["seed"]),
                "source_commit": source_commit,
            }
        )
        raise
    finally:
        run_logger.close()
