"""Shared Google Colab environment setup module for Hiragana Handwriting Recognition.

Allows all team members to download and import a single Python file in their model
notebooks (ResNet-18, VGG, DenseNet-121, MobileNetV3) to:
1. Inspect Python, PyTorch, TorchVision, and CUDA/GPU availability.
2. Clone or update the shared repository and install auxiliary dependencies.
3. Mount Google Drive, create standard artifact paths, and download/extract ETL7.
4. Fix random seeds (default: 42) and save provenance metadata to Drive.

Quick usage on Google Colab:
    !wget -q -O environment_setup.py \\
      https://raw.githubusercontent.com/rishimataro/hiragana-handwriting-recognition/main/notebooks/environment_setup.py
    from environment_setup import setup_environment

    env = setup_environment()
    SEED = env["seed"]
    DEVICE = env["device"]
    PATHS = env["paths"]
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_REPO_URL = "https://github.com/rishimataro/hiragana-handwriting-recognition.git"
DEFAULT_REPO_DIR = Path("/content/hiragana-handwriting-recognition")
DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/hiragana-handwriting-recognition")
DEFAULT_LOCAL_ETL7_ZIP = Path("/content/etl7_dataset.zip")
DEFAULT_LOCAL_ETL7_DIR = Path("/content/etl7_images")
DEFAULT_ETL7_GDRIVE_ID = "1XZWR-a34y95PcSG2WWJFVEsh4uoUTKCx"
DEFAULT_AUX_PACKAGES = (
    "gdown",
    "pyyaml",
    "opencv-python-headless",
    "seaborn",
    "scikit-learn",
    "tqdm",
)


def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    return "google.colab" in sys.modules


def check_hardware(verbose: bool = True) -> dict[str, Any]:
    """Inspect Python, PyTorch, TorchVision, CUDA, and GPU availability."""
    import torch
    import torchvision

    cuda_avail = torch.cuda.is_available()
    gpu_name: str | None = None
    vram_gb: float | None = None
    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
    }

    if verbose:
        print(f"Python       : {info['python_version']} ({info['platform']})")
        print(f"PyTorch      : {info['torch_version']}")
        print(f"TorchVision  : {info['torchvision_version']}")
        print(f"CUDA version : {info['cuda_version']}")
        print(f"CUDA avail   : {info['cuda_available']}")
        if cuda_avail:
            print(f"GPU          : {gpu_name} ({vram_gb:.2f} GB VRAM)")
        else:
            print("CẢNH BÁO: Đang chạy CPU! Vào Runtime -> Change runtime type -> chọn GPU.")

    return info


def setup_repo_and_packages(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path = DEFAULT_REPO_DIR,
    target_commit: str | None = None,
    install_deps: bool = True,
    aux_packages: tuple[str, ...] = DEFAULT_AUX_PACKAGES,
    verbose: bool = True,
) -> dict[str, Any]:
    """Clone or pull the repository, install auxiliary packages, and record Git provenance."""
    repo_path = Path(repo_dir)
    if not repo_path.exists():
        subprocess.run(["git", "clone", repo_url, str(repo_path)], check=True)
    else:
        subprocess.run(["git", "-C", str(repo_path), "pull", "origin", "main"], check=True)

    if target_commit:
        subprocess.run(["git", "-C", str(repo_path), "checkout", target_commit], check=True)

    os.chdir(repo_path)
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    if install_deps and aux_packages:
        # Keep Colab's CUDA-enabled torch/torchvision intact; only install auxiliary packages.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *aux_packages],
            check=True,
        )

    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    is_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())

    if verbose:
        print(f"Working dir  : {Path.cwd()}")
        print(f"Commit SHA   : {commit_sha[:7]} (full: {commit_sha})")
        print(f"Working tree : {'DIRTY' if is_dirty else 'CLEAN'}")

    return {
        "repo_dir": repo_path,
        "commit_sha": commit_sha,
        "is_dirty": is_dirty,
    }


def mount_drive_and_prepare_data(
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    local_etl7_zip: str | Path = DEFAULT_LOCAL_ETL7_ZIP,
    local_etl7_dir: str | Path = DEFAULT_LOCAL_ETL7_DIR,
    mount_drive: bool = True,
    download_dataset: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Mount Google Drive, build shared paths, and download/extract the ETL7 PNG archive."""
    if mount_drive and is_colab():
        from google.colab import drive

        drive.mount("/content/drive")

    drive_root_path = Path(drive_root)
    paths: dict[str, Path] = {
        "drive_root": drive_root_path,
        "drive_raw": drive_root_path / "data/raw",
        "drive_manifests": drive_root_path / "data/manifests",
        "checkpoints": drive_root_path / "artifacts/checkpoints",
        "logs": drive_root_path / "artifacts/logs",
        "metrics": drive_root_path / "artifacts/metrics",
        "figures": drive_root_path / "artifacts/figures",
        "local_etl7_zip": Path(local_etl7_zip),
        "local_etl7_dir": Path(local_etl7_dir),
    }

    for key, path in paths.items():
        if not key.endswith("_zip"):
            path.mkdir(parents=True, exist_ok=True)

    if download_dataset and not any(paths["local_etl7_dir"].iterdir()):
        import gdown

        zip_path = paths["local_etl7_zip"]
        if not zip_path.exists():
            gdown.download(id=etl7_gdrive_id, output=str(zip_path), quiet=False)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(paths["local_etl7_dir"])

    class_dirs = sorted([d for d in paths["local_etl7_dir"].iterdir() if d.is_dir()])
    total_images = sum(len(list(d.glob("*.png"))) for d in class_dirs)

    if verbose:
        print(f"Drive root   : {drive_root_path}")
        print(f"ETL7 local   : {paths['local_etl7_dir']}")
        print(f"Số thư mục   : {len(class_dirs)} lớp | Tổng số ảnh PNG: {total_images:,}")

    return {
        "paths": paths,
        "num_class_dirs": len(class_dirs),
        "total_images": total_images,
        "etl7_gdrive_id": etl7_gdrive_id,
    }


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_environment_provenance(
    paths: dict[str, Path],
    hw_info: dict[str, Any],
    repo_info: dict[str, Any],
    seed: int = 42,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    filename: str = "environment_setup.json",
    verbose: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Write environment and reproducibility metadata JSON to the shared logs folder."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vn_tz = timezone(timedelta(hours=7))
    env_info: dict[str, Any] = {
        "timestamp_vn": datetime.now(vn_tz).isoformat(),
        "seed": seed,
        "deterministic": True,
        "device": str(device),
        "gpu_name": hw_info.get("gpu_name"),
        "python_version": hw_info.get("python_version"),
        "torch_version": hw_info.get("torch_version"),
        "torchvision_version": hw_info.get("torchvision_version"),
        "cuda_version": hw_info.get("cuda_version"),
        "git_commit_sha": repo_info.get("commit_sha"),
        "git_dirty": repo_info.get("is_dirty"),
        "etl7_gdrive_id": etl7_gdrive_id,
        "paths": {k: str(v) for k, v in paths.items()},
    }

    log_path = paths["logs"] / filename
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"Đã cố định SEED = {seed} | DEVICE = {device}")
        print(f"Đã lưu environment provenance tại: {log_path}")

    return env_info, log_path


def setup_environment(
    seed: int = 42,
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path = DEFAULT_REPO_DIR,
    target_commit: str | None = None,
    drive_root: str | Path = DEFAULT_DRIVE_ROOT,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    local_etl7_zip: str | Path = DEFAULT_LOCAL_ETL7_ZIP,
    local_etl7_dir: str | Path = DEFAULT_LOCAL_ETL7_DIR,
    install_deps: bool = True,
    mount_drive: bool = True,
    download_dataset: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all 4 shared setup steps and return seed, device, paths, and provenance info."""
    import torch

    hw_info = check_hardware(verbose=verbose)
    repo_info = setup_repo_and_packages(
        repo_url=repo_url,
        repo_dir=repo_dir,
        target_commit=target_commit,
        install_deps=install_deps,
        verbose=verbose,
    )
    data_info = mount_drive_and_prepare_data(
        drive_root=drive_root,
        etl7_gdrive_id=etl7_gdrive_id,
        local_etl7_zip=local_etl7_zip,
        local_etl7_dir=local_etl7_dir,
        mount_drive=mount_drive,
        download_dataset=download_dataset,
        verbose=verbose,
    )
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info, log_path = save_environment_provenance(
        paths=data_info["paths"],
        hw_info=hw_info,
        repo_info=repo_info,
        seed=seed,
        etl7_gdrive_id=etl7_gdrive_id,
        verbose=verbose,
    )

    return {
        "seed": seed,
        "device": device,
        "paths": data_info["paths"],
        "env_info": env_info,
        "env_log_path": log_path,
        "commit_sha": repo_info["commit_sha"],
        "is_dirty": repo_info["is_dirty"],
        "num_class_dirs": data_info["num_class_dirs"],
        "total_images": data_info["total_images"],
    }


if __name__ == "__main__":
    setup_environment()
