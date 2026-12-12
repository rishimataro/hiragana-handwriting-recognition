"""Configuration loading, immutable deep-merging, and schema validation (TRAIN-02)."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_MODELS = frozenset(
    {"resnet18", "vgg16", "densenet121", "mobilenetv3_small", "mobilenetv3"}
)
SUPPORTED_OPTIMIZERS = frozenset({"adam", "adamw", "sgd"})
SUPPORTED_LOSSES = frozenset({"cross_entropy"})
SUPPORTED_SCHEDULERS = frozenset({"none", "step_lr", "cosine"})
SUPPORTED_MODES = frozenset({"min", "max"})

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "seed",
        "data_contract",
        "dataset",
        "model",
        "training",
        "checkpoint",
        "evaluation",
        "runtime",
        "experiment",
    }
)

_NESTED_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "data_contract": frozenset(
        {"num_classes", "image_size", "input_channels", "tensor_layout", "label_dtype"}
    ),
    "training": frozenset(
        {
            "batch_size",
            "epochs",
            "learning_rate",
            "optimizer",
            "loss",
            "label_smoothing",
            "scheduler",
            "early_stopping",
        }
    ),
    "training.optimizer": frozenset(
        {"name", "weight_decay", "betas", "eps", "momentum", "nesterov"}
    ),
    "training.scheduler": frozenset({"name", "step_size", "gamma", "t_max", "eta_min"}),
    "training.early_stopping": frozenset({"enabled", "monitor", "mode", "patience", "min_delta"}),
    "checkpoint": frozenset(
        {"directory", "save_best", "save_last", "every_n_epochs", "monitor", "mode"}
    ),
    "evaluation": frozenset({"metrics", "confusion_matrix"}),
    "runtime": frozenset(
        {
            "device",
            "num_workers",
            "deterministic",
            "output_root",
            "pin_memory",
            "persistent_workers",
        }
    ),
    "model": frozenset({"name", "variant", "weights"}),
    "dataset": frozenset(
        {
            "name",
            "version",
            "subset",
            "directory",
            "raw_directory",
            "manifests",
            "label_mapping",
            "release_metadata",
            "split",
            "preprocessing",
            "augmentation",
        }
    ),
    "dataset.manifests": frozenset({"train", "validation", "test"}),
    "dataset.split": frozenset({"status", "method", "train", "validation", "test"}),
    "dataset.preprocessing": frozenset({"grayscale_to_rgb", "polarity", "normalization"}),
    "dataset.preprocessing.normalization": frozenset({"status", "mean", "std"}),
    "dataset.augmentation": frozenset(
        {
            "scope",
            "enabled",
            "rotation_degrees",
            "translate_fraction",
            "scale_range",
            "horizontal_flip",
            "vertical_flip",
        }
    ),
    "experiment": frozenset({"name", "variant", "description", "notes", "tags", "output_root"}),
}

_DEVICE_RE = re.compile(r"^(auto|cpu|cuda(:\d+)?)$")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a fresh dictionary without side effects."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {file_path}")
    try:
        loaded = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {file_path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected top-level mapping in YAML file {file_path}")
    return copy.deepcopy(loaded)


def merge_configs(*configs: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge configuration mappings into a brand-new dictionary."""
    merged: dict[str, Any] = {}
    for cfg in configs:
        if not isinstance(cfg, Mapping):
            raise ValueError(f"Configuration layer must be a mapping, got {type(cfg).__name__}")
        merged = _deep_merge_two(merged, cfg)
    return merged


def _deep_merge_two(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge_two(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def apply_cli_overrides(
    config: Mapping[str, Any],
    overrides: Sequence[str],
) -> dict[str, Any]:
    """Apply 'dotted.key=yaml_value' overrides into a new dictionary without mutating input."""
    patch: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must follow 'key.path=value' format, got {item!r}")
        raw_key, raw_val = item.split("=", 1)
        parts = [part.strip() for part in raw_key.split(".")]
        if not parts or any(not part for part in parts):
            raise ValueError(f"Invalid dotted override key: {raw_key!r}")
        try:
            parsed_val = yaml.safe_load(raw_val)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML override value for {raw_key!r}: {exc}") from exc

        cursor = patch
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parsed_val
    return merge_configs(config, patch)


def _check_allowed_keys(section: Mapping[str, Any], allowed: frozenset[str], prefix: str) -> None:
    unknown = sorted(set(section.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration key(s) in '{prefix}': {unknown}")


def _validate_section_keys(config: Mapping[str, Any]) -> None:
    unknown_top = sorted(set(config.keys()) - _TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(f"Unknown top-level configuration key(s): {unknown_top}")

    for path_key, allowed in _NESTED_ALLOWED_KEYS.items():
        parts = path_key.split(".")
        cursor: Any = config
        found = True
        for part in parts:
            if isinstance(cursor, Mapping) and part in cursor:
                cursor = cursor[part]
            else:
                found = False
                break
        if found:
            if not isinstance(cursor, Mapping):
                raise ValueError(f"Configuration field '{path_key}' must be a mapping")
            _check_allowed_keys(cursor, allowed, path_key)


def _validate_data_contract(contract: Mapping[str, Any]) -> None:
    num_classes = contract.get("num_classes")
    if not _is_int(num_classes) or num_classes < 1:
        raise ValueError(f"data_contract.num_classes must be an integer >= 1, got {num_classes!r}")

    image_size = contract.get("image_size")
    if (
        not isinstance(image_size, Sequence)
        or isinstance(image_size, (str, bytes))
        or len(image_size) != 2
        or any(not _is_int(dim) or dim < 1 for dim in image_size)
    ):
        raise ValueError(
            f"data_contract.image_size must be a 2-element list of positive ints, got {image_size!r}"
        )

    input_channels = contract.get("input_channels")
    if not _is_int(input_channels) or input_channels not in (1, 3):
        raise ValueError(f"data_contract.input_channels must be 1 or 3, got {input_channels!r}")

    if contract.get("tensor_layout") != "BCHW":
        raise ValueError(
            f"data_contract.tensor_layout must be 'BCHW', got {contract.get('tensor_layout')!r}"
        )
    if contract.get("label_dtype") != "torch.long":
        raise ValueError(
            f"data_contract.label_dtype must be 'torch.long', got {contract.get('label_dtype')!r}"
        )


def _validate_training_section(training: Mapping[str, Any]) -> None:
    batch_size = training.get("batch_size")
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError(f"training.batch_size must be an integer >= 1, got {batch_size!r}")

    epochs = training.get("epochs")
    if not _is_int(epochs) or epochs < 1:
        raise ValueError(f"training.epochs must be an integer >= 1, got {epochs!r}")

    lr = training.get("learning_rate")
    if not _is_finite_number(lr) or float(lr) <= 0.0:
        raise ValueError(f"training.learning_rate must be a finite number > 0, got {lr!r}")

    opt = training.get("optimizer")
    if not isinstance(opt, Mapping):
        raise ValueError("training.optimizer must be a mapping")
    opt_name = str(opt.get("name", "")).strip().lower()
    if opt_name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"training.optimizer.name must be one of {sorted(SUPPORTED_OPTIMIZERS)}, got {opt.get('name')!r}"
        )
    wd = opt.get("weight_decay", 0.0)
    if not _is_finite_number(wd) or float(wd) < 0.0:
        raise ValueError(f"training.optimizer.weight_decay must be >= 0, got {wd!r}")

    loss_name = str(training.get("loss", "")).strip().lower()
    if loss_name not in SUPPORTED_LOSSES:
        raise ValueError(
            f"training.loss must be one of {sorted(SUPPORTED_LOSSES)}, got {training.get('loss')!r}"
        )
    label_smoothing = training.get("label_smoothing", 0.0)
    if not _is_finite_number(label_smoothing) or not (0.0 <= float(label_smoothing) < 1.0):
        raise ValueError(
            f"training.label_smoothing must be finite and in [0.0, 1.0), got {label_smoothing!r}"
        )

    scheduler = training.get("scheduler", {"name": "none"})
    if not isinstance(scheduler, Mapping):
        raise ValueError("training.scheduler must be a mapping")
    sched_name = str(scheduler.get("name", "none")).strip().lower()
    if sched_name not in SUPPORTED_SCHEDULERS:
        raise ValueError(
            f"training.scheduler.name must be one of {sorted(SUPPORTED_SCHEDULERS)}, got {scheduler.get('name')!r}"
        )

    es = training.get("early_stopping", {})
    if not isinstance(es, Mapping):
        raise ValueError("training.early_stopping must be a mapping")
    if not isinstance(es.get("enabled", True), bool):
        raise ValueError("training.early_stopping.enabled must be a boolean")
    mode = str(es.get("mode", "min")).strip().lower()
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"training.early_stopping.mode must be 'min' or 'max', got {mode!r}")
    patience = es.get("patience", 5)
    if not _is_int(patience) or patience < 1:
        raise ValueError(f"training.early_stopping.patience must be >= 1, got {patience!r}")
    min_delta = es.get("min_delta", 0.0)
    if not _is_finite_number(min_delta) or float(min_delta) < 0.0:
        raise ValueError(
            f"training.early_stopping.min_delta must be finite and >= 0, got {min_delta!r}"
        )


def _validate_dataset_section(dataset: Mapping[str, Any]) -> None:
    version = str(dataset.get("version") or "").strip()
    if not version:
        raise ValueError("dataset.version must be a non-empty string")
    manifests = dataset.get("manifests")
    if not isinstance(manifests, Mapping):
        raise ValueError("dataset.manifests must be a mapping")
    for split_key in ("train", "validation", "test"):
        if not str(manifests.get(split_key) or "").strip():
            raise ValueError(f"dataset.manifests.{split_key} must be a non-empty path")

    aug = dataset.get("augmentation")
    if aug is not None:
        if not isinstance(aug, Mapping):
            raise ValueError("dataset.augmentation must be a mapping")
        if aug.get("horizontal_flip") is True:
            raise ValueError("dataset.augmentation.horizontal_flip must be false")
        if aug.get("vertical_flip") is True:
            raise ValueError("dataset.augmentation.vertical_flip must be false")
        if aug.get("scope", "train_only") != "train_only":
            raise ValueError(
                f"dataset.augmentation.scope must be 'train_only', got {aug.get('scope')!r}"
            )


def validate_config(config: Mapping[str, Any], *, require_model: bool = False) -> dict[str, Any]:
    """Validate merged configuration schema, types, ranges, and scratch-only constraints."""
    if not isinstance(config, Mapping):
        raise ValueError("Configuration must be a mapping")
    _validate_section_keys(config)

    seed = config.get("seed")
    if not _is_int(seed) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    if "data_contract" not in config or not isinstance(config["data_contract"], Mapping):
        raise ValueError("Missing required mapping 'data_contract'")
    _validate_data_contract(config["data_contract"])

    if "training" not in config or not isinstance(config["training"], Mapping):
        raise ValueError("Missing required mapping 'training'")
    _validate_training_section(config["training"])

    checkpoint = config.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Missing required mapping 'checkpoint'")
    if not str(checkpoint.get("directory") or "").strip():
        raise ValueError("checkpoint.directory must be a non-empty string")
    every_n = checkpoint.get("every_n_epochs", 1)
    if not _is_int(every_n) or every_n < 1:
        raise ValueError(f"checkpoint.every_n_epochs must be >= 1, got {every_n!r}")
    ckpt_mode = str(checkpoint.get("mode", "min")).strip().lower()
    if ckpt_mode not in SUPPORTED_MODES:
        raise ValueError(f"checkpoint.mode must be 'min' or 'max', got {ckpt_mode!r}")

    runtime = config.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("Missing required mapping 'runtime'")
    device = str(runtime.get("device", "")).strip()
    if not _DEVICE_RE.match(device):
        raise ValueError(
            f"runtime.device must be 'auto', 'cpu', 'cuda', or 'cuda:<index>', got {device!r}"
        )
    num_workers = runtime.get("num_workers", 0)
    if not _is_int(num_workers) or num_workers < 0:
        raise ValueError(f"runtime.num_workers must be >= 0, got {num_workers!r}")
    if not isinstance(runtime.get("deterministic", True), bool):
        raise ValueError("runtime.deterministic must be a boolean")

    model = config.get("model")
    if require_model and model is None:
        raise ValueError("Missing required mapping 'model'")
    if model is not None:
        if not isinstance(model, Mapping):
            raise ValueError("model must be a mapping")
        model_name = str(model.get("name", "")).strip().lower()
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"model.name must be one of {sorted(SUPPORTED_MODELS)}, got {model.get('name')!r}"
            )
        if model.get("weights") is not None:
            raise ValueError(
                f"Pretrained weights are forbidden; model.weights must be null, got {model.get('weights')!r}"
            )

    if "dataset" in config and config["dataset"] is not None:
        if not isinstance(config["dataset"], Mapping):
            raise ValueError("dataset must be a mapping")
        _validate_dataset_section(config["dataset"])

    return copy.deepcopy(dict(config))


def compose_config(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
    experiment_config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    cli_overrides: Sequence[str] = (),
    require_model: bool = False,
) -> dict[str, Any]:
    """Load, merge (base -> dataset -> model -> experiment -> overrides), and validate config."""
    layers: list[Mapping[str, Any]] = [load_yaml_config(base_config_path)]
    for path in (dataset_config_path, model_config_path, experiment_config_path):
        if path is not None:
            layers.append(load_yaml_config(path))
    if overrides is not None:
        layers.append(overrides)

    merged = merge_configs(*layers)
    if cli_overrides:
        merged = apply_cli_overrides(merged, cli_overrides)
    return validate_config(merged, require_model=require_model)


def save_resolved_config(config: Mapping[str, Any], output_path: str | Path) -> Path:
    """Persist resolved configuration to YAML without altering input objects."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(copy.deepcopy(dict(config)), sort_keys=False, allow_unicode=True)
    target.write_text(rendered, encoding="utf-8")
    return target
