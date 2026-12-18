"""Verify the EXP-07 config and Colab train/validation command without training."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.utils.config import compose_config

EXP04 = "experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml"
EXP07 = "experiments/configs/mobilenetv3_exp07_60epochs.yaml"


def _cell(cell_id: str) -> str:
    notebook = json.loads(Path("notebooks/models/06_mobilenetv3.ipynb").read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in notebook["cells"] if c.get("id") == cell_id)


def test_exp07_changes_only_requested_training_budget() -> None:
    configs = [
        compose_config(
            dataset_config_path="configs/dataset.yaml",
            model_config_path="configs/models/mobilenetv3_small.yaml",
            experiment_config_path=path,
            require_model=True,
        )
        for path in (EXP04, EXP07)
    ]
    exp4, exp7 = configs
    expected = {
        **exp4,
        "experiment": exp7["experiment"],
        "training": {
            **exp4["training"],
            "epochs": 60,
            "scheduler": {**exp4["training"]["scheduler"], "t_max": 60},
            "early_stopping": {**exp4["training"]["early_stopping"], "patience": 10},
        },
    }
    assert exp7 == expected
    assert exp7["experiment"]["variant"] != exp4["experiment"]["variant"]


def _prepare(tmp_path: Path) -> dict[str, object]:
    repo = tmp_path / "repo"
    target = repo / EXP04
    target.parent.mkdir(parents=True)
    shutil.copy2(EXP04, target)
    namespace: dict[str, object] = {
        "PATHS": {
            "repo_dir": repo,
            "model_artifacts": tmp_path / "drive/mobilenetv3",
            "clean_dir": tmp_path / "clean",
        },
    }
    exec(compile(_cell("mnv05-exp07-prepare"), "exp07_prepare", "exec"), namespace)
    return namespace


def test_notebook_prepares_exact_versioned_config_outside_checkout(tmp_path: Path) -> None:
    namespace = _prepare(tmp_path)
    config_path = Path(namespace["EXP07_CONFIG"])
    assert yaml.safe_load(config_path.read_text()) == yaml.safe_load(Path(EXP07).read_text())
    assert not config_path.is_relative_to(tmp_path / "repo")
    assert Path(namespace["EXP07_ROOT"]) == tmp_path / "drive/mobilenetv3/exp07_validation"


@pytest.mark.parametrize("exit_code", [0, 2])
def test_notebook_streams_fresh_training_and_propagates_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exit_code: int,
) -> None:
    namespace = _prepare(tmp_path)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "Tesla T4")
        ),
    )

    @contextmanager
    def launch(command, **kwargs):
        calls.append((command, kwargs))
        yield SimpleNamespace(stdout=iter(["epoch 1 val_loss=0.1\n"]), wait=lambda: exit_code)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Expected streamed Popen"))
    compiled = compile(_cell("mnv05-exp07-train"), "exp07_train", "exec")
    if exit_code:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            exec(compiled, namespace)
        assert exc.value.returncode == exit_code
    else:
        exec(compiled, namespace)
    assert "epoch 1 val_loss=0.1" in capsys.readouterr().out
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[1:4] == ["-u", "-m", "scripts.train"]
    assert command[command.index("--experiment-config") + 1] == str(namespace["EXP07_CONFIG"])
    assert command[command.index("--output-root") + 1] == str(namespace["EXP07_ROOT"])
    assert command[command.index("--variant") + 1] == "adamw-cosine-60ep"
    assert not {"--resume", "--max-batches", "--split"}.intersection(command)
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.STDOUT
    assert kwargs["text"] is True


def test_notebook_refuses_cpu_before_starting_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    namespace = _prepare(tmp_path)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("Training started"))
    monkeypatch.setattr(
        subprocess, "Popen", lambda *args, **kwargs: pytest.fail("Training started")
    )
    with pytest.raises(RuntimeError, match="T4"):
        exec(compile(_cell("mnv05-exp07-train"), "exp07_train", "exec"), namespace)
