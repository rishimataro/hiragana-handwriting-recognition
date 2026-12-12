"""Shared Google Colab environment setup module for Hiragana Handwriting Recognition.

Allows all team members to import a single Python module in their model notebooks
(ResNet-18, VGG-16, DenseNet-121, MobileNetV3-Small) to:
1. Mount Google Drive first and auto-create a shortcut to the shared team folder
   ("Bài tập nhóm") via Google Drive API v3 if missing.
7. Persist the unified repository, compressed dataset archives
   (``Archive.zip`` and ``etl7_hiragana46_clean_v1.zip``), manifests, per-model
   artifacts, checkpoints, and provenance logs inside one ``drive_root`` folder
   on Google Drive, while extracting loose PNGs to fast local SSD cache on Colab
   to avoid Google Drive FUSE throttling and dropped files.
3. Inspect Python, PyTorch, TorchVision, and CUDA/GPU availability and install
   auxiliary dependencies without overwriting Colab's CUDA PyTorch build.
4. Fix random seeds (default: 42) and save provenance metadata per model to Drive.

Quick usage on Google Colab (each member sets their own model_name):
    !wget -q -O /tmp/environment_setup.py \\
      https://raw.githubusercontent.com/rishimataro/hiragana-handwriting-recognition/main/notebooks/environment_setup.py
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("environment_setup", "/tmp/environment_setup.py")
    environment_setup = importlib.util.module_from_spec(spec); spec.loader.exec_module(environment_setup)

    env = environment_setup.setup_environment(model_name="mobilenetv3")
    SEED = env["seed"]
    DEVICE = env["device"]
    PATHS = env["paths"]   # repo_dir, drive_raw, drive_clean, model_checkpoints, ...
"""

from __future__ import annotations

import json
import os
import platform
import random
import shutil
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
DEFAULT_RUNTIME_CACHE_DIR = Path("/content/.etl7_cache")
DEFAULT_CLEAN_ARCHIVE_NAME = "etl7_hiragana46_clean_v1.zip"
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


def resolve_drive_paths(
    *,
    drive_root: str | Path,
    team_folder_path: str | Path | None = None,
    model_name: str | None = None,
    repo_dir: str | Path | None = None,
    local_etl7_zip: str | Path | None = None,
    local_etl7_dir: str | Path | None = None,
    runtime_cache_dir: str | Path | None = None,
    persist_to_drive: bool = True,
) -> dict[str, Path]:
    """Compute unified Drive paths and fast local SSD PNG cache paths."""
    drive_root_path = Path(drive_root)
    team_path = Path(team_folder_path) if team_folder_path is not None else drive_root_path
    cache_root = (
        Path(runtime_cache_dir)
        if runtime_cache_dir is not None
        else (DEFAULT_RUNTIME_CACHE_DIR if is_colab() else (drive_root_path / ".etl7_cache"))
    )

    if persist_to_drive:
        resolved_repo = Path(repo_dir) if repo_dir is not None else drive_root_path
        resolved_etl7_dir = (
            Path(local_etl7_dir) if local_etl7_dir is not None else (cache_root / "raw")
        )
        resolved_etl7_zip = (
            Path(local_etl7_zip)
            if local_etl7_zip is not None
            else (drive_root_path / "downloads" / DEFAULT_ARCHIVE_FILENAME)
        )
    else:
        resolved_repo = Path(repo_dir) if repo_dir is not None else DEFAULT_REPO_DIR
        resolved_etl7_dir = (
            Path(local_etl7_dir) if local_etl7_dir is not None else DEFAULT_LOCAL_ETL7_DIR
        )
        resolved_etl7_zip = (
            Path(local_etl7_zip) if local_etl7_zip is not None else DEFAULT_LOCAL_ETL7_ZIP
        )

    clean_cache_dir = cache_root / "etl7_hiragana46_clean_v1"
    paths: dict[str, Path] = {
        "team_folder": team_path,
        "drive_root": drive_root_path,
        "repo_dir": resolved_repo,
        "drive_raw": drive_root_path / "data/raw",
        "drive_processed": drive_root_path / "data/processed",
        "drive_clean": clean_cache_dir,
        "clean_dir": clean_cache_dir,
        "drive_clean_zip": drive_root_path / "data/processed" / DEFAULT_CLEAN_ARCHIVE_NAME,
        "drive_manifests": drive_root_path / "data/manifests",
        "drive_downloads": drive_root_path / "downloads",
        "checkpoints": drive_root_path / "artifacts/checkpoints",
        "logs": drive_root_path / "artifacts/logs",
        "metrics": drive_root_path / "artifacts/metrics",
        "figures": drive_root_path / "artifacts/figures",
        "local_etl7_zip": resolved_etl7_zip,
        "local_etl7_dir": resolved_etl7_dir,
    }

    if model_name:
        safe_model = model_name.strip().lower().replace(" ", "_")
        model_dir = drive_root_path / "artifacts" / safe_model
        paths["model_artifacts"] = model_dir
        paths["model_checkpoints"] = model_dir / "checkpoints_per_epoch"

    return paths


def _count_zip_pngs(zip_path: Path) -> int:
    """Count PNG files recorded inside a zip archive central directory."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        return sum(
            1
            for info in zf.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".png")
        )


def _count_dir_pngs(root: Path) -> int:
    """Count PNG files anywhere under root."""
    if not root.is_dir():
        return 0
    return sum(1 for p in root.rglob("*.png") if p.is_file())


def _pack_directory_to_zip(src_dir: Path, zip_path: Path) -> None:
    """Atomically pack src_dir contents into zip_path using a temp file rename."""
    src_resolved = src_dir.resolve(strict=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(p for p in src_resolved.rglob("*") if p.is_file()):
            zf.write(file_path, arcname=file_path.relative_to(src_resolved).as_posix())
    tmp_zip.replace(zip_path)


def ensure_clean_dataset(
    paths: dict[str, Path],
    *,
    expected_clean_images: int = 16100,
    verbose: bool = True,
) -> Path:
    """Ensure fast SSD clean_dir has 46-class clean images, synced with Drive clean zip."""
    clean_dir = paths["clean_dir"]
    clean_zip = paths["drive_clean_zip"]

    if (clean_dir / "clean_manifest.csv").is_file() and _count_dir_pngs(
        clean_dir
    ) >= expected_clean_images:
        if verbose:
            print(f"Đã có sẵn clean cache: {clean_dir}")
        return clean_dir

    if clean_zip.is_file():
        if clean_dir.exists():
            shutil.rmtree(clean_dir)
        if verbose:
            print(f"Đang giải nén bản sạch từ Drive ({clean_zip.name}) sang SSD...")
        _safe_extract_zip(clean_zip, clean_dir)
        if (clean_dir / "clean_manifest.csv").is_file():
            return clean_dir

    from src.data.cleaning import clean_png_dataset

    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    if verbose:
        print("Chưa có clean zip trên Drive -> đang chạy DATA-02 clean và lưu zip vào Drive...")
    clean_png_dataset(
        source=paths["local_etl7_dir"],
        output=clean_dir,
        mapping_output=paths["logs"] / "local_label_mapping.json",
        dataset_version="etl7-hiragana46-clean-v1",
        source_version="team-etl7-png-20261212",
        overwrite_mapping=True,
    )
    _pack_directory_to_zip(clean_dir, clean_zip)
    if verbose:
        print(f"Đã đóng gói bản sạch lên Drive: {clean_zip}")
    return clean_dir


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract a zip archive into dest_dir while rejecting path-traversal entries."""
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe zip archive entry path: {member.filename!r}")
            target = (dest_resolved / member_path).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe zip archive entry escaping destination: {member.filename!r}"
                ) from exc
        zf.extractall(dest_resolved)


def _resolve_drive_location(
    *,
    drive_root: str | Path | None = None,
    team_folder_path: str | Path | None = None,
    team_folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    team_folder_id: str = DEFAULT_TEAM_FOLDER_ID,
    project_subdir: str = DEFAULT_PROJECT_SUBDIR,
    auto_create_shortcut: bool = True,
    require_team_drive: bool = False,
    mount_drive: bool = True,
    verbose: bool = True,
) -> tuple[Path, Path | None, bool]:
    """Mount Drive on Colab if enabled and resolve the persistent Drive root directory."""
    if mount_drive and is_colab():
        from google.colab import drive

        drive.mount("/content/drive")

    resolved_team = Path(team_folder_path) if team_folder_path is not None else None
    using_team_drive = resolved_team is not None

    if drive_root is not None:
        return Path(drive_root), resolved_team, using_team_drive

    resolved_team = find_team_drive_folder(team_folder_name)
    if resolved_team is None and auto_create_shortcut and is_colab():
        created = ensure_team_drive_shortcut_colab(
            folder_id=team_folder_id,
            folder_name=team_folder_name,
            verbose=verbose,
        )
        if created:
            from google.colab import drive

            drive.mount("/content/drive", force_remount=True)
            for _ in range(5):
                resolved_team = find_team_drive_folder(team_folder_name)
                if resolved_team is not None:
                    break
                time.sleep(2.0)

    if resolved_team is not None:
        using_team_drive = True
        drive_root_path = resolved_team / project_subdir if project_subdir else resolved_team
        return drive_root_path, resolved_team, using_team_drive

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
    return DEFAULT_FALLBACK_DRIVE_ROOT, None, False


def check_hardware(verbose: bool = True) -> dict[str, Any]:
    """Inspect Python, PyTorch, TorchVision, CUDA, and GPU availability."""
    torch_version: str | None = None
    torchvision_version: str | None = None
    cuda_version: str | None = None
    cuda_avail = False
    gpu_name: str | None = None
    vram_gb: float | None = None

    try:
        import torch
        import torchvision

        torch_version = torch.__version__
        torchvision_version = torchvision.__version__
        cuda_version = torch.version.cuda
        cuda_avail = torch.cuda.is_available()
        if cuda_avail:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except ImportError:
        pass

    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch_version,
        "torchvision_version": torchvision_version,
        "cuda_version": cuda_version,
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
        if cuda_avail and gpu_name is not None and vram_gb is not None:
            print(f"GPU          : {gpu_name} ({vram_gb:.2f} GB VRAM)")
        else:
            print("CẢNH BÁO: Đang chạy CPU! Vào Runtime -> Change runtime type -> chọn GPU.")

    return info


def _detect_remote_default_branch(repo_path: Path) -> str:
    """Resolve the default branch name fetched from origin (prefers 'main')."""
    refs = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_path),
            "for-each-ref",
            "--format=%(refname:short)",
            "refs/remotes/origin",
        ],
        text=True,
    ).splitlines()
    candidates = [ref.removeprefix("origin/") for ref in refs if ref != "origin/HEAD"]
    if "main" in candidates:
        return "main"
    if "master" in candidates:
        return "master"
    if candidates:
        return candidates[0]
    raise RuntimeError(f"No remote branches found under {repo_path} for origin")


def setup_repo_and_packages(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path = DEFAULT_REPO_DIR,
    target_commit: str | None = None,
    install_deps: bool = True,
    aux_packages: tuple[str, ...] = DEFAULT_AUX_PACKAGES,
    pull_main: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Clone or update the repository at repo_dir, install aux packages, and log Git state."""
    repo_path = Path(repo_dir)
    if not (repo_path / ".git").exists():
        if not repo_path.exists() or not any(repo_path.iterdir()):
            repo_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", repo_url, str(repo_path)], check=True)
        else:
            # Non-empty Drive directory (already contains data/, artifacts/, etc.):
            # initialize Git in place without overwriting untracked/ignored data files.
            subprocess.run(["git", "init", "-q", str(repo_path)], check=True)
            remotes = subprocess.check_output(
                ["git", "-C", str(repo_path), "remote"], text=True
            ).split()
            remote_cmd = ["git", "-C", str(repo_path), "remote"]
            if "origin" in remotes:
                subprocess.run([*remote_cmd, "set-url", "origin", repo_url], check=True)
            else:
                subprocess.run([*remote_cmd, "add", "origin", repo_url], check=True)
            subprocess.run(["git", "-C", str(repo_path), "fetch", "origin"], check=True)
            default_branch = _detect_remote_default_branch(repo_path)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_path),
                    "checkout",
                    "-f",
                    "-B",
                    default_branch,
                    f"origin/{default_branch}",
                ],
                check=True,
            )
    elif pull_main:
        current_branch = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
        ).strip()
        remotes = subprocess.check_output(
            ["git", "-C", str(repo_path), "remote"],
            text=True,
        ).split()
        if current_branch == "main" and "origin" in remotes:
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
    team_folder_path: str | Path | None = None,
    model_name: str | None = None,
    team_folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    team_folder_id: str = DEFAULT_TEAM_FOLDER_ID,
    project_subdir: str = DEFAULT_PROJECT_SUBDIR,
    auto_create_shortcut: bool = True,
    require_team_drive: bool = False,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    repo_dir: str | Path | None = None,
    local_etl7_zip: str | Path | None = None,
    local_etl7_dir: str | Path | None = None,
    mount_drive: bool = True,
    download_dataset: bool = True,
    persist_to_drive: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Mount Drive, link team folder, and prepare persistent ETL7 dataset paths on Drive."""
    drive_root_path, resolved_team, using_team_drive = _resolve_drive_location(
        drive_root=drive_root,
        team_folder_path=team_folder_path,
        team_folder_name=team_folder_name,
        team_folder_id=team_folder_id,
        project_subdir=project_subdir,
        auto_create_shortcut=auto_create_shortcut,
        require_team_drive=require_team_drive,
        mount_drive=mount_drive,
        verbose=verbose,
    )
    paths = resolve_drive_paths(
        drive_root=drive_root_path,
        team_folder_path=resolved_team,
        model_name=model_name,
        repo_dir=repo_dir,
        local_etl7_zip=local_etl7_zip,
        local_etl7_dir=local_etl7_dir,
        persist_to_drive=persist_to_drive,
    )

    for key, path in paths.items():
        if key not in {"repo_dir", "drive_clean", "clean_dir"} and not key.endswith("_zip"):
            path.mkdir(parents=True, exist_ok=True)

    etl7_target_dir = paths["local_etl7_dir"]
    if download_dataset:
        zip_to_extract: Path | None = None
        if resolved_team is not None:
            shared_zip = resolved_team / DEFAULT_ARCHIVE_FILENAME
            if shared_zip.exists():
                zip_to_extract = shared_zip
                if verbose:
                    print(f"Sử dụng trực tiếp {shared_zip} từ Drive nhóm...")

        if zip_to_extract is None:
            import gdown

            zip_path = paths["local_etl7_zip"]
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            if not zip_path.exists():
                gdown.download(id=etl7_gdrive_id, output=str(zip_path), quiet=False)
            zip_to_extract = zip_path

        expected_pngs = _count_zip_pngs(zip_to_extract)
        current_pngs = _count_dir_pngs(etl7_target_dir)
        if current_pngs < expected_pngs:
            if etl7_target_dir.exists():
                shutil.rmtree(etl7_target_dir)
            _safe_extract_zip(zip_to_extract, etl7_target_dir)

    class_dirs = sorted([d for d in etl7_target_dir.iterdir() if d.is_dir()])
    total_images = sum(len(list(d.glob("*.png"))) for d in class_dirs)

    if verbose:
        mode_str = "DRIVE NHÓM (Shared)" if using_team_drive else "Drive cá nhân / tùy chỉnh"
        print(f"Chế độ lưu   : {mode_str} (persist_to_drive={persist_to_drive})")
        print(f"Drive root   : {drive_root_path}")
        print(f"Repo dir     : {paths['repo_dir']}")
        if "model_artifacts" in paths:
            print(f"Model dir    : {paths['model_artifacts']}")
        print(f"ETL7 raw dir : {etl7_target_dir}")
        print(f"ETL7 clean   : {paths['drive_clean']}")
        print(f"Số thư mục   : {len(class_dirs)} lớp | Tổng số ảnh PNG: {total_images:,}")

    return {
        "paths": paths,
        "using_team_drive": using_team_drive,
        "team_folder_path": resolved_team,
        "num_class_dirs": len(class_dirs),
        "total_images": total_images,
        "etl7_gdrive_id": etl7_gdrive_id,
    }


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_environment_provenance(
    paths: dict[str, Path],
    hw_info: dict[str, Any],
    repo_info: dict[str, Any],
    seed: int = 42,
    model_name: str | None = None,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    using_team_drive: bool = False,
    persist_to_drive: bool = True,
    filename: str | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Write environment and reproducibility metadata JSON to the shared Drive logs folder."""
    device_str = "cpu"
    try:
        import torch

        device_str = str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    except ImportError:
        pass

    vn_tz = timezone(timedelta(hours=7))
    env_info: dict[str, Any] = {
        "timestamp_vn": datetime.now(vn_tz).isoformat(),
        "model_name": model_name,
        "seed": seed,
        "deterministic": True,
        "device": device_str,
        "gpu_name": hw_info.get("gpu_name"),
        "python_version": hw_info.get("python_version"),
        "torch_version": hw_info.get("torch_version"),
        "torchvision_version": hw_info.get("torchvision_version"),
        "cuda_version": hw_info.get("cuda_version"),
        "git_commit_sha": repo_info.get("commit_sha"),
        "git_dirty": repo_info.get("is_dirty"),
        "using_team_drive": using_team_drive,
        "persist_to_drive": persist_to_drive,
        "team_folder_id": DEFAULT_TEAM_FOLDER_ID,
        "etl7_gdrive_id": etl7_gdrive_id,
        "paths": {k: str(v) for k, v in paths.items()},
    }

    if filename is None:
        safe_model = model_name.strip().lower().replace(" ", "_") if model_name else ""
        filename = (
            f"environment_setup_{safe_model}.json" if safe_model else "environment_setup.json"
        )

    log_path = paths["logs"] / filename
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"Đã cố định SEED = {seed} | DEVICE = {device_str}")
        print(f"Đã lưu environment provenance tại: {log_path}")

    return env_info, log_path


def setup_environment(
    seed: int = 42,
    model_name: str | None = None,
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str | Path | None = None,
    target_commit: str | None = None,
    drive_root: str | Path | None = None,
    team_folder_name: str = DEFAULT_TEAM_FOLDER_NAME,
    team_folder_id: str = DEFAULT_TEAM_FOLDER_ID,
    project_subdir: str = DEFAULT_PROJECT_SUBDIR,
    auto_create_shortcut: bool = True,
    require_team_drive: bool = False,
    etl7_gdrive_id: str = DEFAULT_ETL7_GDRIVE_ID,
    local_etl7_zip: str | Path | None = None,
    local_etl7_dir: str | Path | None = None,
    install_deps: bool = True,
    mount_drive: bool = True,
    download_dataset: bool = True,
    prepare_clean: bool = True,
    persist_to_drive: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Mount Drive, persist repo/zips/artifacts on Drive, cache PNGs on SSD, and log provenance."""
    hw_info = check_hardware(verbose=verbose)
    data_info = mount_drive_and_prepare_data(
        drive_root=drive_root,
        model_name=model_name,
        team_folder_name=team_folder_name,
        team_folder_id=team_folder_id,
        project_subdir=project_subdir,
        auto_create_shortcut=auto_create_shortcut,
        require_team_drive=require_team_drive,
        etl7_gdrive_id=etl7_gdrive_id,
        repo_dir=repo_dir,
        local_etl7_zip=local_etl7_zip,
        local_etl7_dir=local_etl7_dir,
        mount_drive=mount_drive,
        download_dataset=download_dataset,
        persist_to_drive=persist_to_drive,
        verbose=verbose,
    )
    repo_info = setup_repo_and_packages(
        repo_url=repo_url,
        repo_dir=data_info["paths"]["repo_dir"],
        target_commit=target_commit,
        install_deps=install_deps,
        verbose=verbose,
    )
    if download_dataset and prepare_clean:
        ensure_clean_dataset(data_info["paths"], verbose=verbose)
    seed_everything(seed)

    device: Any = "cpu"
    try:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        pass

    env_info, log_path = save_environment_provenance(
        paths=data_info["paths"],
        hw_info=hw_info,
        repo_info=repo_info,
        seed=seed,
        model_name=model_name,
        etl7_gdrive_id=etl7_gdrive_id,
        using_team_drive=data_info["using_team_drive"],
        persist_to_drive=persist_to_drive,
        verbose=verbose,
    )

    return {
        "seed": seed,
        "model_name": model_name,
        "device": device,
        "paths": data_info["paths"],
        "using_team_drive": data_info["using_team_drive"],
        "team_folder_path": data_info["team_folder_path"],
        "persist_to_drive": persist_to_drive,
        "env_info": env_info,
        "env_log_path": log_path,
        "commit_sha": repo_info["commit_sha"],
        "is_dirty": repo_info["is_dirty"],
        "num_class_dirs": data_info["num_class_dirs"],
        "total_images": data_info["total_images"],
    }


if __name__ == "__main__":
    setup_environment()
