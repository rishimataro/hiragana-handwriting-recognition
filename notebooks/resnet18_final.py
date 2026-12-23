"""Small CPU-safe guards for TV01's Colab ResNet-18 training and final evaluation notebook.

This module never trains or evaluates a model. The shared CLIs own training and
evaluation/benchmarking. An existing final output directory, including an
interrupted attempt, blocks another test evaluation run.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

RUN_ID = "resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852"
EXP04_RUN_ID = "resnet18_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-1557"
EXP04B_RUN_ID = "resnet18_etl7-hiragana46-clean-v1_adamw-cosine-lr0p0003_s42_20261222-1641"
MODEL_KEY = "resnet18"
DATASET_VERSION = "etl7-hiragana46-clean-v1"
SPLIT_DIGEST = "e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2"
FROZEN_BEST_EPOCH = 18
EXP04B_BEST_EPOCH = 27
EXP04B_TRAIN_COMMIT = "37be5730ad72b494fead4aa1eb9f6116a3130a7d"
N_TEST_SAMPLES = 2415
NUM_CLASSES = 46


def file_sha256(path: str | Path) -> str:
    """Hash an artifact without loading the whole checkpoint into memory."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _scan_resnet18_run_root(
    logs_dir: Path,
    ckpt_dir: Path,
    *,
    expected_lr: float,
    expected_aug: bool,
    expected_epochs: int,
    expected_seed: int,
    expected_optimizer: str | None,
    expected_scheduler: str | None,
    expected_weight_decay: float | None,
    expected_variant: str | None,
    expected_t_max: int | None,
    expected_eta_min: float | None,
    expected_batch_size: int | None,
    expected_patience: int | None,
    exclude_smoke: bool,
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    matches: list[tuple[str, dict[str, Any]]] = []
    incomplete_runs: list[str] = []

    if logs_dir.is_dir():
        for run_dir in sorted(logs_dir.glob("resnet18_*")):
            if not run_dir.is_dir():
                continue
            if exclude_smoke and "smoke-exp00" in run_dir.name:
                continue
            meta_p = run_dir / "run_metadata.json"
            cfg_p = run_dir / "resolved_config.yaml"
            hist_p = run_dir / "history.csv"
            if not meta_p.is_file() or not cfg_p.is_file():
                incomplete_runs.append(run_dir.name)
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
            same_cfg = (
                meta.get("model_key") == MODEL_KEY
                and int(cfg.get("seed", -1)) == expected_seed
                and math.isclose(float(cfg["training"]["learning_rate"]), float(expected_lr), rel_tol=0.0, abs_tol=1e-12)
                and bool(cfg["dataset"]["augmentation"]["enabled"]) is bool(expected_aug)
                and int(cfg["training"]["epochs"]) == int(expected_epochs)
            )
            if same_cfg and expected_optimizer is not None:
                opt_name = str(cfg.get("training", {}).get("optimizer", {}).get("name", "")).strip().lower()
                same_cfg = opt_name == expected_optimizer.strip().lower()
            if same_cfg and expected_scheduler is not None:
                sched_name = str(cfg.get("training", {}).get("scheduler", {}).get("name", "none")).strip().lower()
                same_cfg = sched_name == expected_scheduler.strip().lower()
            if same_cfg and expected_weight_decay is not None:
                wd = float(cfg.get("training", {}).get("optimizer", {}).get("weight_decay", 0.0))
                same_cfg = math.isclose(wd, float(expected_weight_decay), rel_tol=0.0, abs_tol=1e-12)
            if same_cfg and expected_variant is not None:
                variant = str(cfg.get("experiment", {}).get("variant", meta.get("variant", ""))).strip()
                same_cfg = variant == expected_variant.strip()
            if same_cfg and expected_t_max is not None:
                t_max = int(cfg.get("training", {}).get("scheduler", {}).get("t_max", -1))
                same_cfg = t_max == int(expected_t_max)
            if same_cfg and expected_eta_min is not None:
                eta_min = float(cfg.get("training", {}).get("scheduler", {}).get("eta_min", -1.0))
                same_cfg = math.isclose(eta_min, float(expected_eta_min), rel_tol=0.0, abs_tol=1e-12)
            if same_cfg and expected_batch_size is not None:
                bs = int(cfg.get("training", {}).get("batch_size", -1))
                same_cfg = bs == int(expected_batch_size)
            if same_cfg and expected_patience is not None:
                patience = int(cfg.get("training", {}).get("early_stopping", {}).get("patience", -1))
                same_cfg = patience == int(expected_patience)
            if not same_cfg:
                continue
            info: dict[str, Any] = {
                "run_id": run_dir.name,
                "status": meta.get("status"),
                "meta": meta,
                "hist": hist_p,
                "logs_root": str(logs_dir),
                "checkpoints_root": str(ckpt_dir),
            }
            state = "completed" if meta.get("status") == "completed" else "interrupted"
            matches.append((state, info))

    if ckpt_dir.is_dir():
        for run_ckpt_dir in sorted(ckpt_dir.glob("resnet18_*")):
            if not run_ckpt_dir.is_dir():
                continue
            if exclude_smoke and "smoke-exp00" in run_ckpt_dir.name:
                continue
            corresponding_meta = logs_dir / run_ckpt_dir.name / "run_metadata.json"
            if not corresponding_meta.is_file():
                incomplete_runs.append(run_ckpt_dir.name)

    return matches, incomplete_runs


def find_matching_resnet18_run(
    logs_root: Path,
    *,
    expected_lr: float,
    expected_aug: bool,
    expected_epochs: int = 30,
    expected_seed: int = 42,
    expected_optimizer: str | None = None,
    expected_scheduler: str | None = None,
    expected_weight_decay: float | None = None,
    expected_variant: str | None = None,
    expected_t_max: int | None = None,
    expected_eta_min: float | None = None,
    expected_batch_size: int | None = None,
    expected_patience: int | None = None,
    exclude_smoke: bool = True,
    checkpoints_root: Path | None = None,
    additional_roots: list[Path] | tuple[Path, ...] | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Inspect existing ResNet-18 runs across unified/legacy roots and halt on duplicates or incomplete artifacts."""
    logs_dir = Path(logs_root)
    ckpt_dir = Path(checkpoints_root) if checkpoints_root is not None else logs_dir.parent / "checkpoints"
    roots_to_scan: list[tuple[Path, Path]] = [(logs_dir, ckpt_dir)]
    if additional_roots:
        for extra in additional_roots:
            extra_p = Path(extra)
            roots_to_scan.append((extra_p / "logs", extra_p / "checkpoints"))

    all_matches: list[tuple[str, dict[str, Any]]] = []
    all_incomplete: list[str] = []
    for l_dir, c_dir in roots_to_scan:
        m, inc = _scan_resnet18_run_root(
            l_dir,
            c_dir,
            expected_lr=expected_lr,
            expected_aug=expected_aug,
            expected_epochs=expected_epochs,
            expected_seed=expected_seed,
            expected_optimizer=expected_optimizer,
            expected_scheduler=expected_scheduler,
            expected_weight_decay=expected_weight_decay,
            expected_variant=expected_variant,
            expected_t_max=expected_t_max,
            expected_eta_min=expected_eta_min,
            expected_batch_size=expected_batch_size,
            expected_patience=expected_patience,
            exclude_smoke=exclude_smoke,
        )
        all_matches.extend(m)
        all_incomplete.extend(inc)

    if len(all_matches) > 1:
        run_ids = [f"{info['run_id']} ({info['logs_root']})" for _, info in all_matches]
        raise RuntimeError(
            f"Multiple matching ResNet-18 runs found for the same config: {run_ids}. "
            "Resolve duplicates before launching training."
        )
    if all_matches:
        return all_matches[0]
    if all_incomplete:
        return "incomplete", {"incomplete_runs": all_incomplete}
    return "not_found", None


def should_run_resnet18_train(
    paths: Mapping[str, Any],
    *,
    label: str,
    run_flag: bool,
    expected_lr: float,
    expected_aug: bool,
    expected_epochs: int = 30,
    expected_seed: int = 42,
    expected_optimizer: str | None = None,
    expected_scheduler: str | None = None,
    expected_weight_decay: float | None = None,
    expected_variant: str | None = None,
    expected_t_max: int | None = None,
    expected_eta_min: float | None = None,
    expected_batch_size: int | None = None,
    expected_patience: int | None = None,
    output_root: str | Path | None = None,
    additional_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
    exclude_smoke: bool = True,
    verify_t4_and_config: str | None = None,
) -> bool:
    """Return True only when run_flag=True and no matching/incomplete run exists."""
    artifact_root = Path(output_root) if output_root is not None else Path(paths["model_artifacts"])
    logs_root = artifact_root / "logs"
    checkpoints_root = artifact_root / "checkpoints"
    extra_paths = [Path(p) for p in additional_roots] if additional_roots else None

    if not run_flag:
        if not exclude_smoke:
            existing_smoke = sorted(logs_root.glob("resnet18_*smoke-exp00*"))
            if existing_smoke:
                smoke_dir = existing_smoke[-1]
                print(f"Đã có {label}:", smoke_dir.name)
                hist_p = smoke_dir / "history.csv"
                if hist_p.is_file():
                    print(hist_p.read_text(encoding="utf-8"))
                return False
        else:
            state, info = find_matching_resnet18_run(
                logs_root,
                expected_lr=expected_lr,
                expected_aug=expected_aug,
                expected_epochs=expected_epochs,
                expected_seed=expected_seed,
                expected_optimizer=expected_optimizer,
                expected_scheduler=expected_scheduler,
                expected_weight_decay=expected_weight_decay,
                expected_variant=expected_variant,
                expected_t_max=expected_t_max,
                expected_eta_min=expected_eta_min,
                expected_batch_size=expected_batch_size,
                expected_patience=expected_patience,
                exclude_smoke=True,
                checkpoints_root=checkpoints_root,
                additional_roots=extra_paths,
            )
            if state == "completed" and info is not None:
                print(f"{label} đã hoàn thành ({info['run_id']}) và được khóa chống chạy trùng.")
                return False
        print(f"{label} đang ở chế độ khóa (RUN=False).")
        return False

    state, info = find_matching_resnet18_run(
        logs_root,
        expected_lr=expected_lr,
        expected_aug=expected_aug,
        expected_epochs=expected_epochs,
        expected_seed=expected_seed,
        expected_optimizer=expected_optimizer,
        expected_scheduler=expected_scheduler,
        expected_weight_decay=expected_weight_decay,
        expected_variant=expected_variant,
        expected_t_max=expected_t_max,
        expected_eta_min=expected_eta_min,
        expected_batch_size=expected_batch_size,
        expected_patience=expected_patience,
        exclude_smoke=exclude_smoke,
        checkpoints_root=checkpoints_root,
        additional_roots=extra_paths,
    )
    if state == "completed" and info is not None:
        print(f"-> {label} đã hoàn thành:", info["run_id"])
        return False
    if state == "interrupted" and info is not None:
        last_ckpt = Path(info["checkpoints_root"]) / str(info["run_id"]) / "last.pt"
        print(f"-> {label} bị gián đoạn; hãy resume từ: {last_ckpt}")
        return False
    if state == "incomplete" and info is not None:
        raise RuntimeError(
            f"Phát hiện thư mục run/checkpoint thiếu metadata: {info['incomplete_runs']}"
        )
    if verify_t4_and_config is not None:
        _verify_colab_t4_and_experiment_config(
            paths,
            exp_config_rel=verify_t4_and_config,
            expected_lr=expected_lr,
            expected_seed=expected_seed,
        )
    return True


def _verify_colab_t4_and_experiment_config(
    paths: Mapping[str, Any],
    *,
    exp_config_rel: str,
    expected_lr: float,
    expected_seed: int,
) -> None:
    """Validate Colab T4 GPU, seed, dataset dir, and resolved experiment config before training."""
    import importlib

    from src.utils.config import compose_config

    torch = importlib.import_module("torch")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Thực nghiệm yêu cầu Colab Tesla T4 GPU; kiểm tra runtime trước khi train.")
    if int(expected_seed) != 42:
        raise RuntimeError(f"Seed phải là 42 theo protocol, nhận được SEED={expected_seed!r}.")
    if not Path(paths["clean_dir"]).is_dir():
        raise FileNotFoundError(f"Không tìm thấy dataset sạch tại {paths['clean_dir']}.")

    repo_root = Path(paths.get("repo_dir", "."))
    exp_cfg_path = repo_root / exp_config_rel
    if not exp_cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy config: {exp_cfg_path}")
    resolved = compose_config(
        base_config_path=repo_root / "configs/base.yaml",
        dataset_config_path=repo_root / "configs/dataset.yaml",
        model_config_path=repo_root / "configs/models/resnet18.yaml",
        experiment_config_path=exp_cfg_path,
        require_model=True,
    )
    if resolved["model"]["name"] != MODEL_KEY or resolved["model"]["weights"] is not None:
        raise ValueError("Model config phải là ResNet-18 Custom (weights=None).")
    if resolved["dataset"]["version"] != DATASET_VERSION:
        raise ValueError(f"Dataset version phải là {DATASET_VERSION}.")
    if not math.isclose(float(resolved["training"]["learning_rate"]), float(expected_lr), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"Config LR={resolved['training']['learning_rate']} không khớp expected_lr={expected_lr}."
        )


def reserve_final_run(output_dir: str | Path, frozen_plan: Mapping[str, Any]) -> Path:
    """Persist the pre-test plan; refuse to overwrite even an interrupted attempt."""
    target = Path(output_dir)
    serialized = json.dumps(dict(frozen_plan), indent=2, ensure_ascii=False, allow_nan=False)
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing another test evaluation: existing output directory {target}. "
            "Read its artifacts; if incomplete, investigate the original attempt before any retry."
        ) from exc
    (target / "frozen_run.json").write_text(serialized + "\n", encoding="utf-8")
    return target


def _expect(payload: Mapping[str, Any], expected: Mapping[str, Any], name: str) -> None:
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ValueError(f"{name}: {field}={payload.get(field)!r}, expected {value!r}")


def verify_frozen_checkpoint(
    output_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    model_artifacts: str | Path | None = None,
) -> None:
    """Verify frozen checkpoint SHA256 and path (allowing manifest-backed migrated paths)."""
    receipt = json.loads((Path(output_dir) / "frozen_run.json").read_text(encoding="utf-8"))
    actual_sha = file_sha256(checkpoint_path)
    expected_sha = receipt.get("checkpoint_sha256")
    if actual_sha != expected_sha:
        raise ValueError("checkpoint_sha256 differs from the pre-test frozen receipt")

    ckpt_p = Path(checkpoint_path)
    frozen_p = Path(str(receipt.get("checkpoint_path", "")))
    if str(checkpoint_path) == receipt.get("checkpoint_path") or ckpt_p == frozen_p:
        return

    artifacts_root = Path(model_artifacts) if model_artifacts is not None else ckpt_p.parents[2]
    manifest_path = artifacts_root / "drive_migration_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            "checkpoint_path differs from the frozen receipt and no drive_migration_manifest.json was found"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "migrated":
        raise ValueError(f"drive_migration_manifest.json status is {manifest.get('status')!r}, expected 'migrated'")

    run_id = receipt.get("run_id")
    matched = [
        e
        for e in manifest.get("entries", [])
        if e.get("kind") == "checkpoints"
        and e.get("run_id") == run_id
        and Path(str(e.get("source", ""))) / "best.pt" == frozen_p
        and Path(str(e.get("destination", ""))) / "best.pt" == ckpt_p
    ]
    if not matched:
        raise ValueError(
            f"No valid migration manifest mapping for run_id={run_id!r}: {frozen_p} -> {ckpt_p}"
        )
    best_entries = [f for f in matched[0].get("files", []) if f.get("relative_path") == "best.pt"]
    if not best_entries or best_entries[0].get("sha256") != expected_sha:
        raise ValueError("Migration manifest best.pt SHA256 does not match frozen_run.json")


def check_final_eval_dir(output_dir: str | Path) -> str:
    """Return 'not_found' or 'completed'; raise if directory exists but is incomplete."""
    target = Path(output_dir)
    if not target.exists():
        return "not_found"
    required = (
        "frozen_run.json",
        "metrics.json",
        "confusion_matrix.json",
        "confusion_matrix.csv",
        "confusion_matrix.png",
        "benchmark.json",
        "per_class_metrics.csv",
        "confused_pairs.csv",
        "misclassified_samples.csv",
        "error_gallery.png",
    )
    missing = [name for name in required if not (target / name).is_file()]
    if missing:
        raise FileExistsError(
            f"Thư mục đánh giá {target} đã tồn tại nhưng thiếu/gián đoạn ({missing}); "
            "kiểm tra nguyên nhân thay vì chạy đè."
        )
    return "completed"


def read_final_results(
    output_dir: str | Path,
    *,
    run_id: str = RUN_ID,
    best_epoch: int = FROZEN_BEST_EPOCH,
) -> dict[str, Any]:
    """Read saved results only; verify the frozen run, 46-class total and T4 protocol."""
    root = Path(output_dir)
    payloads = {
        name: json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("metrics", "confusion_matrix", "benchmark")
    }
    identity = {"model_key": MODEL_KEY, "run_id": run_id}
    receipt = json.loads((root / "frozen_run.json").read_text(encoding="utf-8"))
    _expect(
        receipt,
        {
            "run_id": run_id,
            "dataset_version": DATASET_VERSION,
            "seed": 42,
            "split_digest_sha256": SPLIT_DIGEST,
            "checkpoint_epoch": best_epoch,
        },
        "frozen_run",
    )
    metrics = payloads["metrics"]
    _expect(metrics, {"checkpoint_path": receipt["checkpoint_path"]}, "metrics")
    _expect(
        metrics,
        {
            **identity,
            "schema_version": 1,
            "unit": "ratio_0_1",
            "split": "test",
            "run_stage": "final",
            "dataset_version": DATASET_VERSION,
            "split_digest_sha256": SPLIT_DIGEST,
            "seed": 42,
            "checkpoint_epoch": best_epoch,
            "num_classes": NUM_CLASSES,
            "n_samples": N_TEST_SAMPLES,
        },
        "metrics",
    )
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        value = metrics.get("metrics", {}).get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"metrics: {key} must be a finite fraction")
    _validate_matrix(payloads["confusion_matrix"], metrics, identity)
    benchmark = payloads["benchmark"]
    _expect(benchmark, identity, "benchmark")
    _expect(
        benchmark.get("protocol", {}),
        {
            "batch_size": 32,
            "input_shape": [32, 3, 64, 64],
            "dtype": "float32",
            "warmup_runs": 10,
            "timed_runs": 50,
        },
        "benchmark protocol",
    )
    if "T4" not in str(benchmark.get("device", {}).get("gpu_name")):
        raise ValueError("benchmark: expected a Colab T4 GPU")
    return payloads


def _format_eval_summary_entry(payloads: Mapping[str, Any]) -> dict[str, Any]:
    """Extract comparable test and benchmark metrics using the official benchmark.json schema."""
    m_root = payloads["metrics"]
    m = m_root["metrics"]
    b = payloads["benchmark"]
    params = b["parameters"]
    sizes = b["artifact_sizes"]
    lat = b["latency"]
    n_correct = int(m_root.get("n_correct", round(float(m["accuracy"]) * N_TEST_SAMPLES)))
    n_errors = int(m_root.get("n_errors", N_TEST_SAMPLES - n_correct))
    return {
        "run_id": m_root["run_id"],
        "best_epoch": m_root["checkpoint_epoch"],
        "accuracy_pct": round(float(m["accuracy"]) * 100, 4),
        "macro_precision_pct": round(float(m["macro_precision"]) * 100, 4),
        "macro_recall_pct": round(float(m["macro_recall"]) * 100, 4),
        "macro_f1_pct": round(float(m["macro_f1"]) * 100, 4),
        "correct_count": n_correct,
        "error_count": n_errors,
        "parameters": params["total_parameters"],
        "checkpoint_file_mb": sizes["checkpoint_file_mb"],
        "weights_only_mb": sizes["weights_only_mb"],
        "median_ms": lat["median_ms"],
        "mean_ms": lat["mean_ms"],
        "p95_ms": lat["p95_ms"],
        "throughput_samples_per_sec": lat["throughput_samples_per_sec"],
        "peak_cuda_memory_mb": lat["peak_cuda_memory_mb"],
    }


def build_eval_comparison_summary(
    exp03_out: str | Path,
    exp04b_out: str | Path,
) -> dict[str, Any]:
    """Compare official EXP-03 and supplementary EXP-04b test/benchmark results."""
    r03 = read_final_results(exp03_out)
    r04b = read_final_results(exp04b_out, run_id=EXP04B_RUN_ID, best_epoch=EXP04B_BEST_EPOCH)
    return {
        "EXP-03 (chính thức)": _format_eval_summary_entry(r03),
        "EXP-04b (bổ sung)": _format_eval_summary_entry(r04b),
    }


def _validate_matrix(
    payload: Mapping[str, Any], metrics: Mapping[str, Any], identity: Mapping[str, Any]
) -> None:
    _expect(
        payload,
        {
            **identity,
            "split": "test",
            "num_classes": NUM_CLASSES,
            "n_samples": N_TEST_SAMPLES,
        },
        "confusion_matrix",
    )
    matrix = payload.get("matrix", [])
    if len(matrix) != NUM_CLASSES or any(len(row) != NUM_CLASSES for row in matrix):
        raise ValueError("confusion_matrix: expected shape 46x46")
    if any(type(value) is not int or value < 0 for row in matrix for value in row):
        raise ValueError("confusion_matrix: counts must be nonnegative integers")
    correct = sum(matrix[i][i] for i in range(NUM_CLASSES))
    if sum(map(sum, matrix)) != N_TEST_SAMPLES:
        raise ValueError("confusion_matrix: total must equal 2415")
    if metrics.get("n_correct") != correct or metrics.get("n_errors") != N_TEST_SAMPLES - correct:
        raise ValueError("confusion_matrix: diagonal does not match metrics counts")
    if not math.isclose(metrics["metrics"]["accuracy"], correct / N_TEST_SAMPLES, abs_tol=1e-9):
        raise ValueError("confusion_matrix: diagonal does not match accuracy")


def export_resnet18_handoff(
    bundle_path: str | Path,
    *,
    checkpoint_path: str | Path,
    logs_dir: str | Path,
    final_output_dir: str | Path,
    mapping_path: str | Path,
    reload_check_summary: Mapping[str, Any],
    source_commit: str | None = None,
    run_id: str = RUN_ID,
    best_epoch: int = FROZEN_BEST_EPOCH,
) -> tuple[str, dict[str, Any]]:
    """Idempotently write or verify the RES-07 handoff bundle without copying weights."""
    target = Path(bundle_path)
    logs = Path(logs_dir)
    final_dir = Path(final_output_dir)
    references = {
        "checkpoint": Path(checkpoint_path),
        "history": logs / "history.csv",
        "resolved_config": logs / "resolved_config.yaml",
        "run_metadata": logs / "run_metadata.json",
        "mapping": Path(mapping_path),
        "frozen_run": final_dir / "frozen_run.json",
        "metrics": final_dir / "metrics.json",
        "benchmark": final_dir / "benchmark.json",
    }
    missing = [f"{name}:{path}" for name, path in references.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required handoff artifacts: {missing}")

    computed_artifacts = {
        name: {"path": str(path), "sha256": file_sha256(path)}
        for name, path in references.items()
    }

    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if existing.get("run_id") != run_id:
            raise ValueError(
                f"Existing handoff bundle run_id={existing.get('run_id')!r} != {run_id!r}"
            )
        existing_artifacts = existing.get("artifacts", {})
        for name, current_entry in computed_artifacts.items():
            recorded_entry = existing_artifacts.get(name, {})
            recorded_path = recorded_entry.get("path")
            recorded_sha = recorded_entry.get("sha256")
            if recorded_path and not Path(str(recorded_path)).exists():
                raise ValueError(
                    f"Existing handoff bundle references missing/migrated path for {name}: {recorded_path}"
                )
            if recorded_path != current_entry["path"]:
                raise ValueError(
                    f"Handoff path mismatch for {name}: recorded={recorded_path!r}, "
                    f"actual={current_entry['path']!r}"
                )
            if recorded_sha != current_entry["sha256"]:
                raise ValueError(
                    f"Handoff checksum mismatch for {name}: recorded={recorded_sha!r}, "
                    f"actual={current_entry['sha256']!r}"
                )
        return "reused", existing

    bundle: dict[str, Any] = {
        "model_key": MODEL_KEY,
        "run_id": run_id,
        "dataset_version": DATASET_VERSION,
        "split_digest_sha256": SPLIT_DIGEST,
        "checkpoint_epoch": best_epoch,
        "checkpoint_source_commit": source_commit,
        "reload_command": (
            "load_checkpoint(ckpt, trusted=True, expected_model_key='resnet18', "
            f"expected_run_id={run_id!r}) -> build_model(num_classes=46).eval()"
        ),
        "reload_check": dict(reload_check_summary),
        "evaluation_dir": str(final_dir),
        "artifacts": computed_artifacts,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return "created", bundle


def verify_resnet18_reload_and_train_inference(
    *,
    checkpoint_path: str | Path,
    mapping_path: str | Path,
    train_manifest_path: str | Path,
    clean_dir: str | Path,
    expected_epoch: int = FROZEN_BEST_EPOCH,
    expected_run_id: str = RUN_ID,
) -> dict[str, Any]:
    """Reload frozen ResNet-18 checkpoint in eval mode and verify 1 train-split forward pass."""
    import importlib

    torch = importlib.import_module("torch")
    from src.data.dataset import DatasetConfig, HiraganaManifestDataset
    from src.data.label_mapping import load_label_mapping
    from src.models.resnet18 import build_model
    from src.training.checkpoint import load_checkpoint, restore_checkpoint_into

    payload = load_checkpoint(
        checkpoint_path,
        trusted=True,
        expected_model_key=MODEL_KEY,
        expected_run_id=expected_run_id,
        expected_dataset_version=DATASET_VERSION,
        expected_seed=42,
        expected_split_digest=SPLIT_DIGEST,
        expected_mapping_ref="data/manifests/label_mapping.json",
    )
    if payload["epoch"] != expected_epoch or payload["split_digest_sha256"] != SPLIT_DIGEST:
        raise ValueError("Reload checkpoint does not match frozen RES-06 run.")

    reloaded = build_model(num_classes=NUM_CLASSES).eval()
    restore_checkpoint_into(payload, model=reloaded)

    mapping = load_label_mapping(mapping_path)
    if mapping.num_classes != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, got {mapping.num_classes}")

    train_data = HiraganaManifestDataset(
        train_manifest_path,
        clean_dir,
        split="train",
        config=DatasetConfig(split="train", as_torch=True),
        label_mapping=mapping,
    )
    image, true_label = train_data[0]
    with torch.inference_mode():
        logits = reloaded(image.unsqueeze(0))
    if logits.shape != (1, NUM_CLASSES) or not torch.isfinite(logits).all():
        raise ValueError(f"Reload forward failed contract: shape={tuple(logits.shape)}")

    pred_idx = int(logits.argmax(dim=1).item())
    true_idx = int(true_label)
    return {
        "model_key": MODEL_KEY,
        "checkpoint_epoch": int(payload["epoch"]),
        "source_commit": payload.get("source_commit"),
        "num_classes": mapping.num_classes,
        "output_shape": list(logits.shape),
        "logits_finite": True,
        "split_used": "train",
        "sample_index": 0,
        "true_label": true_idx,
        "true_character": mapping.index_to_character(true_idx),
        "predicted_label": pred_idx,
        "predicted_character": mapping.index_to_character(pred_idx),
        "predicted_romaji": mapping.classes[pred_idx].romaji,
    }


def find_japanese_font_path(explicit_path: str | Path | None = None) -> Path | None:
    """Locate an installed CJK/Japanese font file for Hiragana glyph rendering."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_file() else None
    candidates = (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansJP-Regular.otf"),
        Path("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"),
        Path("/usr/share/fonts/truetype/ipaexg/ipaexg.ttf"),
        Path("C:/Windows/Fonts/meiryo.ttc"),
        Path("C:/Windows/Fonts/msgothic.ttc"),
        Path("C:/Windows/Fonts/YuGothR.ttc"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _fit_text_to_width(draw: Any, text: str, font: Any, max_width: int) -> str:
    """Truncate text with ellipsis so it fits inside a gallery cell width."""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "..."
    trimmed = text
    while trimmed and draw.textlength(trimmed + ellipsis, font=font) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + ellipsis) if trimmed else ellipsis


def select_display_figures(final_output_dir: str | Path) -> dict[str, Path]:
    """Prefer Hiragana-rendered figures over raw fallback figures without duplicates."""
    final_dir = Path(final_output_dir)
    selected: dict[str, Path] = {}
    for key, hiragana_name, raw_name in (
        ("confusion_matrix", "confusion_matrix_hiragana.png", "confusion_matrix.png"),
        ("error_gallery", "error_gallery_hiragana.png", "error_gallery.png"),
    ):
        hiragana_p = final_dir / hiragana_name
        raw_p = final_dir / raw_name
        if hiragana_p.is_file():
            selected[key] = hiragana_p
        elif raw_p.is_file():
            selected[key] = raw_p
    return selected


def render_hiragana_figures_from_saved(
    final_output_dir: str | Path,
    *,
    data_root: str | Path,
    label_mapping_path: str | Path,
    font_path: str | Path | None = None,
    model_label: str = "ResNet-18",
    experiment_label: str = "EXP-03",
    refresh_error_gallery: bool = False,
    refresh_confusion_matrix: bool = False,
    refresh_figures: bool = False,
) -> dict[str, Path]:
    """Re-render presentation figures with Japanese font from saved JSON/CSV only."""
    import csv
    import importlib
    import math as _math

    final_dir = Path(final_output_dir)
    cm_out = final_dir / "confusion_matrix_hiragana.png"
    gallery_out = final_dir / "error_gallery_hiragana.png"
    should_refresh_cm = bool(refresh_confusion_matrix or refresh_figures)
    should_refresh_gallery = bool(refresh_error_gallery or refresh_figures)
    if cm_out.is_file() and gallery_out.is_file() and not should_refresh_cm and not should_refresh_gallery:
        return {"confusion_matrix": cm_out, "error_gallery": gallery_out}

    resolved_font = find_japanese_font_path(font_path)
    if resolved_font is None:
        raise FileNotFoundError(
            "No CJK/Japanese font found. Install fonts-noto-cjk on Colab or pass font_path."
        )

    from src.data.label_mapping import load_label_mapping
    from src.evaluation.confusion_matrix import plot_confusion_matrix
    from src.evaluation.error_analysis import _resolve_error_image_path

    mapping = load_label_mapping(label_mapping_path)

    if not cm_out.is_file() or should_refresh_cm:
        cm_payload = json.loads((final_dir / "confusion_matrix.json").read_text(encoding="utf-8"))
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg", force=True)
        font_manager = importlib.import_module("matplotlib.font_manager")
        plt = importlib.import_module("matplotlib.pyplot")
        font_manager.fontManager.addfont(str(resolved_font))
        font_name = font_manager.FontProperties(fname=str(resolved_font)).get_name()
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        plot_confusion_matrix(
            cm_payload["matrix"],
            cm_out,
            label_mapping=mapping,
            title=f"{model_label} ({experiment_label}) — 46-Class Hiragana Confusion Matrix",
        )

    if not gallery_out.is_file() or should_refresh_gallery:
        pil_image = importlib.import_module("PIL.Image")
        pil_draw = importlib.import_module("PIL.ImageDraw")
        pil_font = importlib.import_module("PIL.ImageFont")
        pil_ops = importlib.import_module("PIL.ImageOps")

        with (final_dir / "misclassified_samples.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            errors = list(csv.DictReader(handle))

        title_font = pil_font.truetype(str(resolved_font), size=15)
        body_font = pil_font.truetype(str(resolved_font), size=12)
        small_font = pil_font.truetype(str(resolved_font), size=10)

        root = Path(data_root)
        selected = errors[:24]
        cols = min(6, max(1, len(selected)))
        rows = max(1, _math.ceil(len(selected) / cols))
        thumb_size, header_h, pad, caption_h = 96, 38, 12, 62
        cell_w, cell_h = 156, thumb_size + caption_h + 10
        text_max_w = cell_w - 16
        width = pad + cols * (cell_w + pad)
        height = header_h + pad + rows * (cell_h + pad)

        canvas = pil_image.new("RGB", (width, height), color=(248, 249, 250))
        draw = pil_draw.Draw(canvas)
        draw.text(
            (pad, 10),
            f"{model_label} ({experiment_label}) Misclassified Samples ({len(selected)}/{len(errors)}) — display-only softmax",
            fill=(20, 20, 20),
            font=title_font,
        )

        for i, item in enumerate(selected):
            r, c = i // cols, i % cols
            x0 = pad + c * (cell_w + pad)
            y0 = header_h + pad + r * (cell_h + pad)
            draw.rectangle(
                [x0, y0, x0 + cell_w - 1, y0 + cell_h - 1],
                fill=(255, 255, 255),
                outline=(210, 215, 220),
            )
            img_path = _resolve_error_image_path(item, data_root=root)
            img_x = x0 + (cell_w - thumb_size) // 2
            img_y = y0 + 6
            if img_path is not None:
                with pil_image.open(img_path) as raw_img:
                    thumb = pil_ops.fit(raw_img.convert("RGB"), (thumb_size, thumb_size))
                    canvas.paste(thumb, (img_x, img_y))
            t_lbl = f"{item.get('true_character', '')}({item.get('true_romaji', '')})"
            p_lbl = f"{item.get('pred_character', '')}({item.get('pred_romaji', '')})"
            conf_val = item.get("pred_confidence")
            conf_str = f"p={float(conf_val):.3f}" if conf_val else "p=N/A"
            line1 = _fit_text_to_width(draw, f"T:{t_lbl} P:{p_lbl}", body_font, text_max_w)
            line2 = _fit_text_to_width(draw, conf_str, small_font, text_max_w)
            line3 = _fit_text_to_width(draw, str(item.get("sample_id", "")), small_font, text_max_w)
            draw.text((x0 + 8, img_y + thumb_size + 4), line1, fill=(30, 30, 30), font=body_font)
            draw.text((x0 + 8, img_y + thumb_size + 24), line2, fill=(70, 75, 80), font=small_font)
            draw.text((x0 + 8, img_y + thumb_size + 39), line3, fill=(100, 105, 110), font=small_font)

        gallery_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(gallery_out)

    return {"confusion_matrix": cm_out, "error_gallery": gallery_out}


def resolve_resnet18_run_dirs(
    model_artifacts: str | Path,
    run_id: str,
    *,
    legacy_subdir: str | None = None,
) -> tuple[Path, Path]:
    """Return (checkpoint_dir, log_dir) preferring unified root, falling back to legacy subdir."""
    root = Path(model_artifacts)
    unified_ckpt = root / "checkpoints" / run_id
    unified_log = root / "logs" / run_id
    if unified_ckpt.is_dir() or unified_log.is_dir() or legacy_subdir is None:
        return unified_ckpt, unified_log
    return root / legacy_subdir / "checkpoints" / run_id, root / legacy_subdir / "logs" / run_id


ALLOWED_MIGRATION_RUNS: tuple[tuple[str, str], ...] = (
    ("exp04_validation", EXP04_RUN_ID),
    ("exp04b_validation", EXP04B_RUN_ID),
)


def plan_resnet18_drive_migration(
    model_artifacts: str | Path,
) -> dict[str, Any]:
    """Inventory only the two approved EXP-04/EXP-04b runs and build a dry-run migration plan."""
    root = Path(model_artifacts)
    entries: list[dict[str, Any]] = []
    conflicts: list[str] = []
    already_at_dest: list[str] = []

    for subdir, run_id in ALLOWED_MIGRATION_RUNS:
        for kind, required_files in (
            ("checkpoints", ("best.pt", "last.pt")),
            ("logs", ("history.csv", "resolved_config.yaml", "run_metadata.json")),
        ):
            src_dir = root / subdir / kind / run_id
            dst_dir = root / kind / run_id
            if not src_dir.exists():
                if dst_dir.is_dir():
                    already_at_dest.append(str(dst_dir))
                continue
            if dst_dir.exists():
                conflicts.append(f"{src_dir} -> {dst_dir} (destination already exists)")
            missing = [f for f in required_files if not (src_dir / f).is_file()]
            if missing:
                conflicts.append(f"{src_dir} missing required files: {missing}")
            if kind == "logs" and (src_dir / "run_metadata.json").is_file():
                meta = json.loads((src_dir / "run_metadata.json").read_text(encoding="utf-8"))
                if meta.get("status") != "completed":
                    conflicts.append(f"{src_dir} status={meta.get('status')!r}, expected 'completed'")
            files_info = [
                {
                    "relative_path": str(fp.relative_to(src_dir)),
                    "size_bytes": fp.stat().st_size,
                    "sha256": file_sha256(fp),
                }
                for fp in sorted(src_dir.rglob("*"))
                if fp.is_file()
            ]
            entries.append(
                {
                    "legacy_subdir": subdir,
                    "kind": kind,
                    "run_id": run_id,
                    "source": str(src_dir),
                    "destination": str(dst_dir),
                    "files": files_info,
                }
            )

    return {
        "model_artifacts": str(root),
        "manifest_path": str(root / "drive_migration_manifest.json"),
        "state_path": str(root / "drive_migration_state.json"),
        "entry_count": len(entries),
        "already_at_destination": already_at_dest,
        "conflicts": conflicts,
        "entries": entries,
    }


def apply_resnet18_drive_migration(
    model_artifacts: str | Path,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Migrate only the two approved EXP-04/EXP-04b runs with state recovery and SHA256 rollback."""
    root = Path(model_artifacts)
    plan = plan_resnet18_drive_migration(root)
    if plan["conflicts"]:
        raise FileExistsError(f"Migration conflicts or invalid artifacts detected: {plan['conflicts']}")
    if not plan["entries"]:
        if len(plan["already_at_destination"]) == 4:
            return {"status": "already_migrated", **plan}
        return {"status": "nothing_to_migrate", **plan}
    if not apply:
        return {"status": "dry_run", **plan}

    state_path = Path(plan["state_path"])
    manifest_path = Path(plan["manifest_path"])
    history_path = root / "drive_migration_history.jsonl"

    state_path.write_text(
        json.dumps({"status": "in_progress", **plan}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    moved: list[tuple[Path, Path]] = []
    try:
        for entry in plan["entries"]:
            src = Path(entry["source"])
            dst = Path(entry["destination"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append((src, dst))

            for f_info in entry["files"]:
                dst_file = dst / f_info["relative_path"]
                if not dst_file.is_file():
                    raise FileNotFoundError(f"Missing migrated file: {dst_file}")
                actual_sha = file_sha256(dst_file)
                if actual_sha != f_info["sha256"] or dst_file.stat().st_size != f_info["size_bytes"]:
                    raise ValueError(
                        f"Verification mismatch after move for {dst_file}: "
                        f"sha={actual_sha} vs {f_info['sha256']}"
                    )

        if manifest_path.is_file():
            prev_text = manifest_path.read_text(encoding="utf-8").strip()
            if prev_text:
                with history_path.open("a", encoding="utf-8") as hist_f:
                    hist_f.write(json.dumps(json.loads(prev_text), ensure_ascii=False) + "\n")

        manifest_payload = {"status": "migrated", **plan}
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        state_path.unlink(missing_ok=True)
    except Exception:
        for src, dst in reversed(moved):
            if dst.exists() and not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst), str(src))
        raise

    return manifest_payload


def _classify_resnet18_run(cfg: Mapping[str, Any], run_id: str) -> str:
    if "smoke-exp00" in run_id:
        return "EXP-00"
    tr = cfg.get("training", {})
    opt = str(tr.get("optimizer", {}).get("name", "adam")).lower()
    sched = str(tr.get("scheduler", {}).get("name", "none")).lower()
    lr = float(tr.get("learning_rate", 0.0))
    aug = bool(cfg.get("dataset", {}).get("augmentation", {}).get("enabled", False))
    if opt == "adamw" and sched == "cosine":
        if math.isclose(lr, 0.001, rel_tol=0.0, abs_tol=1e-12):
            return "EXP-04"
        if math.isclose(lr, 0.0003, rel_tol=0.0, abs_tol=1e-12):
            return "EXP-04b"
    if math.isclose(lr, 0.001, rel_tol=0.0, abs_tol=1e-12) and not aug:
        return "EXP-01"
    if math.isclose(lr, 0.0003, rel_tol=0.0, abs_tol=1e-12) and not aug:
        return "EXP-02"
    if math.isclose(lr, 0.0003, rel_tol=0.0, abs_tol=1e-12) and aug:
        return "EXP-03"
    return "OTHER"


def summarize_resnet18_validation_runs(
    model_artifacts: str | Path,
    *,
    plot: bool = True,
) -> list[dict[str, Any]]:
    """Summarize EXP-00..EXP-04b runs from unified/legacy logs without duplicates and plot curves."""
    import csv

    artifacts_root = Path(model_artifacts)
    seen: dict[str, Path] = {}
    for root in (artifacts_root, artifacts_root / "exp04_validation", artifacts_root / "exp04b_validation"):
        logs_dir = root / "logs"
        if not logs_dir.is_dir():
            continue
        for run_dir in sorted(logs_dir.glob("resnet18_*")):
            if not run_dir.is_dir():
                continue
            if run_dir.name in seen:
                raise RuntimeError(f"Trùng run_id {run_dir.name}: {seen[run_dir.name]} và {run_dir}")
            seen[run_dir.name] = run_dir

    summaries: list[dict[str, Any]] = []
    for run_id, run_dir in sorted(seen.items()):
        meta_p = run_dir / "run_metadata.json"
        cfg_p = run_dir / "resolved_config.yaml"
        hist_p = run_dir / "history.csv"
        if not meta_p.is_file() or not cfg_p.is_file() or not hist_p.is_file():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        with hist_p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        tag = _classify_resnet18_run(cfg, run_id)
        best_loss = min(rows, key=lambda r: float(r["val_loss"]))
        best_acc = max(rows, key=lambda r: float(r["val_accuracy"]))
        total_sec = sum(float(r.get("epoch_seconds", 0.0)) for r in rows)
        lr_val = float(cfg.get("training", {}).get("learning_rate", 0.0))
        sched_name = str(cfg.get("training", {}).get("scheduler", {}).get("name", "none")).lower()

        entry = {
            "tag": tag,
            "run_id": run_id,
            "status": meta.get("status"),
            "stop_reason": meta.get("stop_reason"),
            "epochs": len(rows),
            "best_epoch": int(best_loss["epoch"]),
            "best_val_loss": float(best_loss["val_loss"]),
            "val_acc_at_best_pct": round(float(best_loss["val_accuracy"]) * 100.0, 4),
            "max_val_acc_pct": round(float(best_acc["val_accuracy"]) * 100.0, 4),
            "max_val_acc_epoch": int(best_acc["epoch"]),
            "learning_rate": lr_val,
            "scheduler": sched_name,
            "total_epoch_seconds": round(total_sec, 4),
        }
        summaries.append(entry)
        print(
            f"[{tag}] {run_id} | status={entry['status']} | stop={entry['stop_reason']} "
            f"| ep={entry['epochs']} | best_ep={entry['best_epoch']} "
            f"| best_val_loss={entry['best_val_loss']:.6f} | val_acc@best={entry['val_acc_at_best_pct']:.4f}% "
            f"| max_val_acc={entry['max_val_acc_pct']:.4f}%@ep{entry['max_val_acc_epoch']} "
            f"| lr={lr_val} | time={entry['total_epoch_seconds']}s"
        )

        if not plot or tag == "EXP-00":
            continue
        import importlib

        plt = importlib.import_module("matplotlib.pyplot")
        epochs = [int(r["epoch"]) for r in rows]
        has_lr = sched_name != "none" and "learning_rate" in rows[0]
        ncols = 3 if has_lr else 2
        fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 3.8))
        fig.suptitle(f"[{tag}] {run_id}", fontsize=10, fontweight="bold")
        axes[0].plot(epochs, [float(r["train_loss"]) for r in rows], "o-", markersize=3, label="Train Loss")
        axes[0].plot(epochs, [float(r["val_loss"]) for r in rows], "s--", markersize=3, label="Val Loss")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(epochs, [float(r["train_accuracy"]) * 100.0 for r in rows], "o-", markersize=3, label="Train Acc (%)")
        axes[1].plot(epochs, [float(r["val_accuracy"]) * 100.0 for r in rows], "s--", markersize=3, label="Val Acc (%)")
        axes[1].set_title("Accuracy (%)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        if has_lr:
            axes[2].plot(epochs, [float(r["learning_rate"]) for r in rows], "d-", markersize=3, color="tab:green", label="LR")
            axes[2].set_title("Learning Rate")
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return summaries
