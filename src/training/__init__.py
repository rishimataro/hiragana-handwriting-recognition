"""Shared training package exports (TRAIN-01..TRAIN-05)."""

from src.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    checkpoint_paths,
    load_checkpoint,
    restore_checkpoint_into,
    save_checkpoint,
    validate_checkpoint_payload,
)
from src.training.early_stopping import EarlyStopping, EarlyStoppingConfig, EarlyStoppingDecision
from src.training.optimizer import (
    build_loss,
    build_optimizer,
    validate_loss_config,
    validate_optimizer_config,
)
from src.training.scheduler import build_scheduler, validate_scheduler_config
from src.training.trainer import fit, train_one_epoch, validate

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "EarlyStopping",
    "EarlyStoppingConfig",
    "EarlyStoppingDecision",
    "build_loss",
    "build_optimizer",
    "build_scheduler",
    "checkpoint_paths",
    "fit",
    "load_checkpoint",
    "restore_checkpoint_into",
    "save_checkpoint",
    "train_one_epoch",
    "validate",
    "validate_checkpoint_payload",
    "validate_loss_config",
    "validate_optimizer_config",
    "validate_scheduler_config",
]
