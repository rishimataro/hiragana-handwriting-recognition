"""Unit tests for Drive-persisted Colab setup in notebooks/environment_setup.py."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from notebooks.environment_setup import (
    _pack_directory_to_zip,
    _safe_extract_zip,
    ensure_clean_dataset,
    mount_drive_and_prepare_data,
    resolve_drive_paths,
)


def test_resolve_drive_paths_persists_repo_and_dataset_inside_drive(tmp_path: Path) -> None:
    drive_root = tmp_path / "team_drive_project"
    paths = resolve_drive_paths(
        drive_root=drive_root, model_name="MobileNetV3", persist_to_drive=True
    )

    assert paths["drive_root"] == drive_root
    assert paths["repo_dir"] == drive_root
    assert paths["local_etl7_dir"] == drive_root / ".etl7_cache/raw"
    assert paths["clean_dir"] == drive_root / ".etl7_cache/etl7_hiragana46_clean_v1"
    assert paths["drive_clean"] == paths["clean_dir"]
    assert paths["drive_clean_zip"] == drive_root / "data/processed/etl7_hiragana46_clean_v1.zip"
    assert paths["drive_manifests"] == drive_root / "data/manifests"
    assert paths["local_etl7_zip"] == drive_root / "downloads/Archive.zip"
    assert paths["model_artifacts"] == drive_root / "artifacts/mobilenetv3"
    assert paths["model_checkpoints"] == drive_root / "artifacts/mobilenetv3/checkpoints_per_epoch"

    for key, path in paths.items():
        if not key.endswith("_zip"):
            assert not str(path).startswith("/content")


def test_mount_drive_and_prepare_data_extracts_and_recovers_partial_cache(tmp_path: Path) -> None:
    team_folder = tmp_path / "Bai tap nhom"
    team_folder.mkdir(parents=True)
    archive_path = team_folder / "Archive.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("0xb1/000001.png", b"fake-png-bytes")
        zf.writestr("0xb2/000002.png", b"fake-png-bytes-2")

    drive_root = team_folder / "hiragana-handwriting-recognition"
    partial_raw = drive_root / ".etl7_cache/raw/0xb1"
    partial_raw.mkdir(parents=True)
    (partial_raw / "000001.png").write_bytes(b"stale-partial")

    info = mount_drive_and_prepare_data(
        drive_root=drive_root,
        team_folder_path=team_folder,
        mount_drive=False,
        download_dataset=True,
        persist_to_drive=True,
        verbose=False,
    )

    raw_dir = info["paths"]["local_etl7_dir"]
    assert raw_dir == drive_root / ".etl7_cache/raw"
    assert not info["paths"]["clean_dir"].exists()
    assert (raw_dir / "0xb1/000001.png").read_bytes() == b"fake-png-bytes"
    assert (raw_dir / "0xb2/000002.png").is_file()
    assert info["num_class_dirs"] == 2
    assert info["total_images"] == 2


def test_ensure_clean_dataset_restores_from_drive_zip(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive_project"
    paths = resolve_drive_paths(drive_root=drive_root, persist_to_drive=True)

    # Create a source clean folder and pack it into drive_clean_zip atomically
    src_clean = tmp_path / "clean_staging"
    (src_clean / "images/0xb1").mkdir(parents=True)
    (src_clean / "images/0xb1/sample1.png").write_bytes(b"clean-png")
    (src_clean / "clean_manifest.csv").write_text("sample_id\nsample1\n", encoding="utf-8")

    _pack_directory_to_zip(src_clean, paths["drive_clean_zip"])
    assert paths["drive_clean_zip"].is_file()

    restored_dir = ensure_clean_dataset(paths, expected_clean_images=1, verbose=False)
    assert restored_dir == paths["clean_dir"]
    assert (restored_dir / "clean_manifest.csv").is_file()
    assert (restored_dir / "images/0xb1/sample1.png").read_bytes() == b"clean-png"


def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")

    with pytest.raises(ValueError, match="Unsafe"):
        _safe_extract_zip(bad_zip, tmp_path / "out")


def test_setup_environment_persists_provenance_to_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import subprocess

    from notebooks.environment_setup import setup_environment

    drive_root = tmp_path / "drive_project"
    drive_root.mkdir(parents=True)
    subprocess.run(["git", "-C", str(drive_root), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(drive_root), "config", "user.email", "ci@test.local"], check=True
    )
    subprocess.run(["git", "-C", str(drive_root), "config", "user.name", "CI"], check=True)
    (drive_root / "README.md").write_text("# test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(drive_root), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(drive_root), "commit", "-q", "-m", "init"], check=True)

    original_cwd = Path.cwd()
    monkeypatch.chdir(original_cwd)
    try:
        env = setup_environment(
            model_name="DenseNet121",
            drive_root=drive_root,
            install_deps=False,
            mount_drive=False,
            download_dataset=False,
            persist_to_drive=True,
            verbose=False,
        )
    finally:
        import os

        os.chdir(original_cwd)

    assert env["persist_to_drive"] is True
    assert env["paths"]["repo_dir"] == drive_root
    assert env["env_log_path"] == drive_root / "artifacts/logs/environment_setup_densenet121.json"
    saved = json.loads(env["env_log_path"].read_text(encoding="utf-8"))
    assert saved["persist_to_drive"] is True
    assert saved["paths"]["repo_dir"] == str(drive_root)
    assert saved["paths"]["local_etl7_dir"] == str(drive_root / ".etl7_cache/raw")


def test_setup_environment_clones_into_nonempty_drive_root_preserving_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess

    from notebooks.environment_setup import setup_environment

    # Local upstream repo with tracked files and .gitignore matching project data rules
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "-C", str(upstream), "init", "-q", "-b", "main"], check=True)
    subprocess.run(
        ["git", "-C", str(upstream), "config", "user.email", "ci@test.local"], check=True
    )
    subprocess.run(["git", "-C", str(upstream), "config", "user.name", "CI"], check=True)
    (upstream / ".gitignore").write_text("/data/raw/**\n/artifacts/**\n", encoding="utf-8")
    (upstream / "README.md").write_text("# upstream\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(upstream), "add", ".gitignore", "README.md"], check=True)
    subprocess.run(["git", "-C", str(upstream), "commit", "-q", "-m", "init upstream"], check=True)

    # Pre-populated Drive folder containing data/raw PNGs before .git exists
    drive_root = tmp_path / "Bai tap nhom" / "hiragana-handwriting-recognition"
    existing_png = drive_root / "data/raw/0xb1/000001.png"
    existing_png.parent.mkdir(parents=True)
    existing_png.write_bytes(b"png-bytes")

    original_cwd = Path.cwd()
    monkeypatch.chdir(original_cwd)
    try:
        env = setup_environment(
            model_name="MobileNetV3",
            repo_url=str(upstream),
            drive_root=drive_root,
            install_deps=False,
            mount_drive=False,
            download_dataset=False,
            persist_to_drive=True,
            verbose=False,
        )
    finally:
        os.chdir(original_cwd)

    assert (drive_root / ".git").is_dir()
    assert (drive_root / "README.md").is_file()
    assert existing_png.read_bytes() == b"png-bytes"
    assert env["paths"]["repo_dir"] == drive_root
    assert env["is_dirty"] is False
