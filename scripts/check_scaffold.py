"""Validate repository syntax, configuration, notebooks and local Markdown links.

Input: repository files relative to this script. Output: errors or a check summary.
Requires Python >=3.11 and PyYAML; does not load Torch, datasets or checkpoints.
This checks repository integrity, not model quality or pipeline functionality.
"""

import ast
import json
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("src", "scripts", "tests", "configs", "notebooks", "docs", ".github")
_NOTEBOOK_SECRET_RE = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z\-_]{20,}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def repository_files() -> list[Path]:
    """Select project files without traversing datasets, environments or Git internals."""
    top = [path for path in ROOT.iterdir() if path.is_file()]
    nested = [
        path
        for folder in (*SCOPES, "data", "demo", "experiments")
        for path in (ROOT / folder).rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".yaml", ".yml", ".ipynb", ".md", ".toml"}
        and "__pycache__" not in path.parts
        and not {"raw", "processed"}.intersection(path.relative_to(ROOT).parts)
    ]
    return sorted(set(top + nested))


def check_notebook(path: Path) -> None:
    """Validate Jupyter v4 notebook schema, allow saved outputs, and block leaked secrets."""
    raw_text = path.read_text(encoding="utf-8")
    notebook = json.loads(raw_text)
    if notebook.get("nbformat") != 4 or not isinstance(notebook.get("cells"), list):
        raise ValueError("Expected a Jupyter v4 notebook with a cells list")
    if not notebook["cells"]:
        raise ValueError("Notebook must contain objectives and TODO headings")
    for cell in notebook["cells"]:
        if cell.get("cell_type") not in {"markdown", "code", "raw"}:
            raise ValueError("Unknown cell type")
        if "metadata" not in cell or "source" not in cell:
            raise ValueError("Missing cell metadata/source")
        if cell.get("cell_type") == "code":
            if "outputs" in cell and not isinstance(cell["outputs"], list):
                raise ValueError("Notebook code cell 'outputs' must be a list")
            exec_count = cell.get("execution_count")
            if exec_count is not None and (
                isinstance(exec_count, bool) or not isinstance(exec_count, int) or exec_count < 0
            ):
                raise ValueError(
                    "Notebook code cell 'execution_count' must be a non-negative int or null"
                )
    if _NOTEBOOK_SECRET_RE.search(raw_text):
        raise ValueError(
            "Potential secret or credential detected in notebook; remove it before committing"
        )


def check_links(path: Path) -> None:
    """Check relative Markdown targets; online resources need separate verification."""
    content = path.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", content):
        target = target.strip().split("#", 1)[0]
        if not target or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
            continue
        resolved = path.parent / unquote(target.strip("<>"))
        if not resolved.exists():
            raise ValueError(f"Broken relative link: {target}")


def check_contract() -> None:
    """Check agreed contract and scratch-only model configuration."""
    base = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    contract = base["data_contract"]
    if (base["seed"], contract["num_classes"], contract["input_channels"]) != (42, 46, 3):
        raise ValueError("Shared seed/class/channel contract differs from specification")
    if contract["image_size"] != [64, 64] or contract["label_dtype"] != "torch.long":
        raise ValueError("Initial image/label contract differs from specification")
    dataset = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
    split = dataset["dataset"]["split"]
    if abs(sum(split[key] for key in ("train", "validation", "test")) - 1) > 1e-9:
        raise ValueError("Split ratios must sum to one")
    for path in (ROOT / "configs/models").glob("*.yaml"):
        model = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]
        if set(model) != {"name", "variant", "weights"} or model["weights"] is not None:
            raise ValueError(f"Invalid scratch-only model schema: {path.name}")


def main() -> None:
    """Fail with file context when a repository integrity check fails."""
    files = repository_files()
    for path in files:
        try:
            if path.suffix == ".py":
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            elif path.suffix in {".yaml", ".yml"}:
                yaml.safe_load(path.read_text(encoding="utf-8"))
            elif path.suffix == ".toml":
                tomllib.loads(path.read_text(encoding="utf-8"))
            elif path.suffix == ".ipynb":
                check_notebook(path)
            elif path.suffix == ".md":
                check_links(path)
        except (ValueError, SyntaxError, yaml.YAMLError) as exc:
            raise SystemExit(f"{path.relative_to(ROOT)}: {exc}") from exc
    check_contract()
    print(f"Scaffold integrity checks passed for {len(files)} files; pipelines remain skeletons.")


if __name__ == "__main__":
    main()
