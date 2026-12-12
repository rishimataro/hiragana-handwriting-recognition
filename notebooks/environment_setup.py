"""Shared Google Colab environment setup module for Hiragana Handwriting Recognition.

Allows all team members to download and import a single Python file in their model
notebooks (ResNet-18, VGG, DenseNet-121, MobileNetV3) to:
1. Inspect Python, PyTorch, TorchVision, and CUDA/GPU availability.
2. Clone or update the shared repository and install auxiliary dependencies.
3. Mount Google Drive, automatically create a shortcut to the shared team folder
   ("Bài tập nhóm") via Google Drive API v3 if missing (no manual Drive clicks!),
   prepare isolated per-model artifact paths, and extract ETL7 PNGs to Colab SSD.
4. Fix random seeds (default: 42) and save provenance metadata per model to Drive.

Quick usage on Google Colab (each member sets their own model_name):
    !wget -q -O /content/environment_setup.py \\
      https://raw.githubusercontent.com/rishimataro/hiragana-handwriting-recognition/main/notebooks/environment_setup.py
    from environment_setup import setup_environment

    env = setup_environment(model_name="densenet121")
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
import time
import unicodedata
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_REPO_URL = "https://github.com/rishimataro/hiragana-handwriting-recognition.git"
DEFAULT_REPO_DIR = Path("/content/hiragana-handwriting-recognition")
DEFAULT_TEAM_FOLDER_NAME = "Bài tập nhóm"
DEFAULT_TEAM_FOLDER_ID = "1ZBxG4LImxsg-wUIt6VsGNOjrUZbhJciG"
DEFAULT_TEAM_FOLDER_URL = f"https://drive.google.com/drive/folders/{DEFAULT_TEAM_FOLDER_ID}"
DEFAULT_PROJECT_SUBDIR = "hiragana-handwriting-recognition"
DEFAULT_FALLBACK_DRIVE_ROOT = Path("/content/drive/MyDrive/hiragana-handwriting-recognition")
DEFAULT_ARCHIVE_FILENAME = "Archive.zip"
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


def _norm_name(name: str) -> str:
    """Normalize Unicode strings (NFC) and case-fold for robust Vietnamese folder matching."""
    return unicodedata.normalize("NFC", name).strip().casefold()


def find_team_drive_folder(
    folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    search_roots: tuple[Path, ...] = (
        Path("/content/drive/MyDrive"),
        Path("/content/drive/Shareddrives"),
    ),
) -> Path | None:
    """Locate the shared team Drive folder (handles NFC and NFD Vietnamese folder names)."""
    target = _norm_name(folder_name)
    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        try:
            level1 = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in level1:
            if entry.is_dir() and _norm_name(entry.name) == target:
                return entry
        for entry in level1:
            if not entry.is_dir():
                continue
            try:
                for sub in sorted(entry.iterdir(), key=lambda p: p.name):
                    if sub.is_dir() and _norm_name(sub.name) == target:
                        return sub
            except OSError:
                continue
    return None


def ensure_team_drive_shortcut_colab(
    folder_id: str = DEFAULT_TEAM_FOLDER_ID,
    folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    verbose: bool = True,
) -> bool:
    """Automatically create a Drive shortcut in My Drive via Google Drive API v3 on Colab.

    Returns True if the shortcut already existed or was created successfully, False otherwise.
    """
    if not is_colab():
        return False

    try:
        from google.colab import auth
        from googleapiclient.discovery import build

        if verbose:
            print(
                f"Chưa thấy '{folder_name}' trong MyDrive -> "
                "Đang tự động tạo lối tắt vào Drive của bạn bằng Google Drive API..."
            )
        auth.authenticate_user()
        service = build("drive", "v3", cache_discovery=False)

        # Avoid creating duplicate shortcuts in My Drive root
        query = (
            "mimeType = 'application/vnd.google-apps.shortcut' "
            "and 'root' in parents and trashed = false"
        )
        resp = (
            service.files()
            .list(
                q=query,
                fields="files(id, name, shortcutDetails)",
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            )
            .execute()
        )
        for item in resp.get("files", []):
            details = item.get("shortcutDetails") or {}
            if details.get("targetId") == folder_id:
                if verbose:
                    print(f"Đã có sẵn lối tắt '{item.get('name')}' trỏ tới Drive nhóm.")
                return True

        shortcut_body = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.shortcut",
            "shortcutDetails": {"targetId": folder_id},
            "parents": ["root"],
        }
        created = (
            service.files()
            .create(body=shortcut_body, fields="id, name", supportsAllDrives=True)
            .execute()
        )
        if verbose:
            print(f"Đã tự động tạo lối tắt '{created.get('name')}' vào MyDrive thành công!")
        return True
    except Exception as exc:
        if verbose:
            print(f"Không thể tự động tạo lối tắt qua Drive API ({exc}).")
        return False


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
    drive_root: str | Path | None = None,
    model_name: str | None = None,
    team_folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    team_folder_id: str = DEFAULT_TEAM_FOLDER_ID,
    project_subdir: str = DEFAULT_PROJECT_SUBDIR,
    auto_create_shortcut: bool = True,
    require_team_drive: bool = False,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    local_etl7_zip: str | Path = DEFAULT_LOCAL_ETL7_ZIP,
    local_etl7_dir: str | Path = DEFAULT_LOCAL_ETL7_DIR,
    mount_drive: bool = True,
    download_dataset: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Mount Drive, auto-link shared team folder ('Bài tập nhóm'), and prepare ETL7 PNGs."""
    if mount_drive and is_colab():
        from google.colab import drive

        drive.mount("/content/drive")

    team_folder_path: Path | None = None
    using_team_drive = False

    if drive_root is not None:
        drive_root_path = Path(drive_root)
    else:
        team_folder_path = find_team_drive_folder(team_folder_name)

        # If shortcut is missing on Colab, automatically create it via Drive API v3 and remount!
        if team_folder_path is None and auto_create_shortcut and is_colab():
            created = ensure_team_drive_shortcut_colab(
                folder_id=team_folder_id,
                folder_name=team_folder_name,
                verbose=verbose,
            )
            if created:
                from google.colab import drive

                drive.mount("/content/drive", force_remount=True)
                for _ in range(5):
                    team_folder_path = find_team_drive_folder(team_folder_name)
                    if team_folder_path is not None:
                        break
                    time.sleep(2.0)

        if team_folder_path is not None:
            using_team_drive = True
            drive_root_path = (
                team_folder_path / project_subdir if project_subdir else team_folder_path
            )
        else:
            shortcut_msg = (
                f"Không tìm thấy thư mục nhóm '{team_folder_name}' trong Google Drive đã mount!\n"
                f"Hãy kiểm tra Gmail đang chạy Colab đã được chia sẻ quyền Editor cho:\n"
                f"  {DEFAULT_TEAM_FOLDER_URL}"
            )
            if require_team_drive:
                raise FileNotFoundError(shortcut_msg)
            if verbose:
                print(f"CẢNH BÁO: {shortcut_msg}")
                print(f"-> Tạm lưu vào Drive cá nhân: {DEFAULT_FALLBACK_DRIVE_ROOT}")
            drive_root_path = DEFAULT_FALLBACK_DRIVE_ROOT

    paths: dict[str, Path] = {
        "team_folder": team_folder_path if team_folder_path is not None else drive_root_path,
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

    if model_name:
        safe_model = model_name.strip().lower().replace(" ", "_")
        model_dir = drive_root_path / "artifacts" / safe_model
        paths["model_artifacts"] = model_dir
        paths["model_checkpoints"] = model_dir / "checkpoints_per_epoch"

    for key, path in paths.items():
        if not key.endswith("_zip"):
            path.mkdir(parents=True, exist_ok=True)

    # Prefer extracting Archive.zip directly from the mounted shared team folder if present
    if download_dataset and not any(paths["local_etl7_dir"].iterdir()):
        zip_to_extract: Path | None = None
        if team_folder_path is not None:
            shared_zip = team_folder_path / DEFAULT_ARCHIVE_FILENAME
            if shared_zip.exists():
                zip_to_extract = shared_zip
                if verbose:
                    print(f"Sử dụng trực tiếp {shared_zip} từ Drive nhóm...")

        if zip_to_extract is None:
            import gdown

            zip_path = paths["local_etl7_zip"]
            if not zip_path.exists():
                gdown.download(id=etl7_gdrive_id, output=str(zip_path), quiet=False)
            zip_to_extract = zip_path

        with zipfile.ZipFile(zip_to_extract, "r") as zf:
            zf.extractall(paths["local_etl7_dir"])

    class_dirs = sorted([d for d in paths["local_etl7_dir"].iterdir() if d.is_dir()])
    total_images = sum(len(list(d.glob("*.png"))) for d in class_dirs)

    if verbose:
        mode_str = "DRIVE NHÓM (Shared)" if using_team_drive else "Drive cá nhân / tùy chỉnh"
        print(f"Chế độ lưu   : {mode_str}")
        print(f"Drive root   : {drive_root_path}")
        if "model_artifacts" in paths:
            print(f"Model dir    : {paths['model_artifacts']}")
        print(f"ETL7 local   : {paths['local_etl7_dir']}")
        print(f"Số thư mục   : {len(class_dirs)} lớp | Tổng số ảnh PNG: {total_images:,}")

    return {
        "paths": paths,
        "using_team_drive": using_team_drive,
        "team_folder_path": team_folder_path,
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
    model_name: str | None = None,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    using_team_drive: bool = False,
    filename: str | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Write environment and reproducibility metadata JSON to the shared logs folder."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vn_tz = timezone(timedelta(hours=7))
    env_info: dict[str, Any] = {
        "timestamp_vn": datetime.now(vn_tz).isoformat(),
        "model_name": model_name,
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
        "using_team_drive": using_team_drive,
        "team_folder_id": DEFAULT_TEAM_FOLDER_ID,
        "etl7_gdrive_id": etl7_gdrive_id,
        "paths": {k: str(v) for k, v in paths.items()},
    }

    if filename is None:
        safe_model = model_name.strip().lower().replace(" ", "_") if model_name else ""
        filename = f"environment_setup_{safe_model}.json" if safe_model else "environment_setup.json"

    log_path = paths["logs"] / filename
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"Đã cố định SEED = {seed} | DEVICE = {device}")
        print(f"Đã lưu environment provenance tại: {log_path}")

    return env_info, log_path


def setup_environment(
    seed: int = 42,
    model_name: str | None = None,
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path = DEFAULT_REPO_DIR,
    target_commit: str | None = None,
    drive_root: str | Path | None = None,
    team_folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    team_folder_id: str = DEFAULT_TEAM_FOLDER_ID,
    project_subdir: str = DEFAULT_PROJECT_SUBDIR,
    auto_create_shortcut: bool = True,
    require_team_drive: bool = False,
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
        model_name=model_name,
        team_folder_name=team_folder_name,
        team_folder_id=team_folder_id,
        project_subdir=project_subdir,
        auto_create_shortcut=auto_create_shortcut,
        require_team_drive=require_team_drive,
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
        model_name=model_name,
        etl7_gdrive_id=etl7_gdrive_id,
        using_team_drive=data_info["using_team_drive"],
        verbose=verbose,
    )

    return {
        "seed": seed,
        "model_name": model_name,
        "device": device,
        "paths": data_info["paths"],
        "using_team_drive": data_info["using_team_drive"],
        "team_folder_path": data_info["team_folder_path"],
        "env_info": env_info,
        "env_log_path": log_path,
        "commit_sha": repo_info["commit_sha"],
        "is_dirty": repo_info["is_dirty"],
        "num_class_dirs": data_info["num_class_dirs"],
        "total_images": data_info["total_images"],
    }


if __name__ == "__main__":
    setup_environment()
