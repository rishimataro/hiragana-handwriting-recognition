"""Model parameter count, artifact size, and inference latency benchmarking (EVAL-04).

Distinguishes raw weights-only serialized size from full training checkpoint size
(which includes optimizer/scheduler states), runs warmup + synchronized timed forward
passes on an explicit device/dtype/batch protocol, and records full hardware provenance.
"""

from __future__ import annotations

import importlib
import io
import json
import statistics
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.device import collect_device_metadata, resolve_device

BENCHMARK_SCHEMA_VERSION = 1


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for model benchmarking, but torch is not installed"
        ) from exc


def count_model_parameters(model: Any) -> dict[str, int]:
    """Count total, trainable, and non-trainable parameters of a PyTorch module."""
    _require_torch()
    params = list(model.parameters())
    total = sum(int(p.numel()) for p in params)
    trainable = sum(int(p.numel()) for p in params if p.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
    }


def measure_artifact_sizes(
    *,
    model: Any | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure weights-only state_dict bytes separately from full checkpoint file size."""
    result: dict[str, Any] = {
        "checkpoint_file_bytes": None,
        "checkpoint_file_mb": None,
        "weights_only_bytes": None,
        "weights_only_mb": None,
        "size_note": (
            "checkpoint_file_bytes includes optimizer/scheduler/RNG training state; "
            "weights_only_bytes measures serialized model_state_dict alone."
        ),
    }

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_file}")
        ckpt_bytes = ckpt_file.stat().st_size
        result["checkpoint_file_bytes"] = int(ckpt_bytes)
        result["checkpoint_file_mb"] = round(ckpt_bytes / (1024.0 * 1024.0), 4)

    if model is not None:
        torch_mod = _require_torch()
        buffer = io.BytesIO()
        torch_mod.save(model.state_dict(), buffer)
        weights_bytes = buffer.tell()
        result["weights_only_bytes"] = int(weights_bytes)
        result["weights_only_mb"] = round(weights_bytes / (1024.0 * 1024.0), 4)

    return result


def benchmark_inference_latency(
    model: Any,
    *,
    model_key: str | None = None,
    run_id: str | None = None,
    checkpoint_path: str | Path | None = None,
    device: str | Any = "auto",
    batch_size: int = 32,
    input_size: tuple[int, int] = (64, 64),
    in_channels: int = 3,
    warmup_runs: int = 10,
    timed_runs: int = 50,
    dtype: str = "float32",
) -> dict[str, Any]:
    """Measure forward-only inference latency (ms) with warmup and CUDA synchronization."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs!r}")
    if isinstance(timed_runs, bool) or not isinstance(timed_runs, int) or timed_runs < 1:
        raise ValueError(f"timed_runs must be >= 1, got {timed_runs!r}")

    torch_mod = _require_torch()
    dtype_map = {
        "float32": torch_mod.float32,
        "float16": torch_mod.float16,
        "bfloat16": torch_mod.bfloat16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(dtype_map)}")
    torch_dtype = dtype_map[dtype]

    resolved_device = resolve_device(device) if isinstance(device, str) else device
    device_meta = collect_device_metadata(resolved_device)
    is_cuda = getattr(resolved_device, "type", str(resolved_device)) == "cuda"

    model.to(device=resolved_device, dtype=torch_dtype)
    model.eval()

    x = torch_mod.randn(
        batch_size,
        in_channels,
        int(input_size[0]),
        int(input_size[1]),
        device=resolved_device,
        dtype=torch_dtype,
    )

    with torch_mod.no_grad():
        for _ in range(warmup_runs):
            _ = model(x)
        if is_cuda:
            torch_mod.cuda.synchronize(resolved_device)
            torch_mod.cuda.reset_peak_memory_stats(resolved_device)

        latencies_ms: list[float] = []
        for _ in range(timed_runs):
            if is_cuda:
                torch_mod.cuda.synchronize(resolved_device)
            t0 = time.perf_counter()
            _ = model(x)
            if is_cuda:
                torch_mod.cuda.synchronize(resolved_device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mem_mb = (
        round(float(torch_mod.cuda.max_memory_allocated(resolved_device)) / (1024.0 * 1024.0), 4)
        if is_cuda
        else None
    )

    sorted_lat = sorted(latencies_ms)
    median_ms = float(statistics.median(sorted_lat))
    mean_ms = float(statistics.fmean(sorted_lat))
    p95_index = min(len(sorted_lat) - 1, max(0, int(round(0.95 * (len(sorted_lat) - 1)))))
    p95_ms = float(sorted_lat[p95_index])

    params = count_model_parameters(model)
    sizes = measure_artifact_sizes(model=model, checkpoint_path=checkpoint_path)

    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "model_key": model_key,
        "run_id": run_id,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "scope": "forward_pass_only_excludes_preprocessing",
            "batch_size": batch_size,
            "input_shape": [batch_size, in_channels, int(input_size[0]), int(input_size[1])],
            "dtype": dtype,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "cuda_synchronized": is_cuda,
        },
        "device": device_meta,
        "parameters": params,
        "artifact_sizes": sizes,
        "latency": {
            "unit": "ms_per_batch",
            "median_ms": round(median_ms, 4),
            "mean_ms": round(mean_ms, 4),
            "min_ms": round(float(sorted_lat[0]), 4),
            "p95_ms": round(p95_ms, 4),
            "median_ms_per_sample": round(median_ms / batch_size, 4),
            "throughput_samples_per_sec": (
                round((batch_size * 1000.0) / median_ms, 2) if median_ms > 0 else None
            ),
            "peak_cuda_memory_mb": peak_mem_mb,
        },
        "comparability_note": (
            "Latency values are comparable only across models measured on the same hardware "
            "device, PyTorch version, dtype, input shape, and batch size."
        ),
    }


def save_benchmark_json(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Serialize benchmark results to UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return target


def load_benchmark_json(path: str | Path) -> dict[str, Any]:
    """Load a saved benchmark.json file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Benchmark JSON file does not exist: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != BENCHMARK_SCHEMA_VERSION:
        raise ValueError(f"Invalid benchmark JSON schema in {source}")
    return data
