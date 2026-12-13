"""Unit tests for scripts/check_scaffold.py notebook validation policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_scaffold import check_notebook


def _write_nb(path: Path, cells: list[dict]) -> Path:
    payload = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": cells,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_check_notebook_allows_executed_colab_outputs(tmp_path: Path) -> None:
    """Notebooks with real Colab execution_count and outputs should pass scaffold checks."""
    nb_path = _write_nb(
        tmp_path / "executed.ipynb",
        [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Title\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["47 passed in 9.60s\n"],
                    },
                    {
                        "output_type": "display_data",
                        "data": {
                            "image/png": "iVBORw0KGgoAAAANSUhEUg==",
                            "text/plain": ["<Figure>"],
                        },
                        "metadata": {},
                    },
                ],
                "source": ["print('ok')\n"],
            },
        ],
    )
    check_notebook(nb_path)


def test_check_notebook_rejects_malformed_outputs_and_secrets(tmp_path: Path) -> None:
    """Invalid output schema or accidental secret tokens in notebook outputs must still fail."""
    bad_outputs = _write_nb(
        tmp_path / "bad_outputs.ipynb",
        [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": "not-a-list",
                "source": ["print(1)\n"],
            }
        ],
    )
    with pytest.raises(ValueError, match="outputs"):
        check_notebook(bad_outputs)

    bad_exec_count = _write_nb(
        tmp_path / "bad_count.ipynb",
        [
            {
                "cell_type": "code",
                "execution_count": True,
                "metadata": {},
                "outputs": [],
                "source": ["print(1)\n"],
            }
        ],
    )
    with pytest.raises(ValueError, match="execution_count"):
        check_notebook(bad_exec_count)

    secret_nb = _write_nb(
        tmp_path / "secret.ipynb",
        [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["token=ghp_1234567890abcdefghijklmnopqrstuvwx\n"],
                    }
                ],
                "source": ["print('token')\n"],
            }
        ],
    )
    with pytest.raises(ValueError, match="secret|token|credential"):
        check_notebook(secret_nb)
