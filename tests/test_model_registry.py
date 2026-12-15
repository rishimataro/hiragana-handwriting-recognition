"""Unit and contract tests for shared model registry (INT-01)."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_registry_canonical_keys_and_aliases() -> None:
    """Registry exposes the four canonical model keys and backward-compatible aliases."""
    from src.models import registry

    assert registry.CANONICAL_MODELS == (
        "resnet18",
        "vgg16",
        "densenet121",
        "mobilenetv3_small",
    )
    assert registry.list_supported_models() == registry.CANONICAL_MODELS
    assert registry.normalize_model_name("resnet18") == "resnet18"
    assert registry.normalize_model_name("ResNet-18") == "resnet18"
    assert registry.normalize_model_name("vgg-16") == "vgg16"
    assert registry.normalize_model_name("DenseNet-121") == "densenet121"
    assert registry.normalize_model_name("mobilenetv3") == "mobilenetv3_small"
    assert registry.normalize_model_name("mobilenetv3-small") == "mobilenetv3_small"
    assert registry.get_model_builder is registry.resolve_model_builder


def test_registry_validation_rejects_unknown_and_invalid_inputs() -> None:
    """Unknown model keys, empty names, and invalid num_classes fail with clear errors."""
    from src.models.registry import build_model, normalize_model_name, resolve_model_builder

    with pytest.raises(ValueError, match="non-empty string"):
        normalize_model_name("")
    with pytest.raises(ValueError, match="non-empty string"):
        normalize_model_name("   ")
    with pytest.raises(ValueError, match="non-empty string"):
        normalize_model_name(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="resnet18.*vgg16.*densenet121.*mobilenetv3_small"):
        resolve_model_builder("efficientnet_b0")

    for bad_classes in (0, -1, True, "46"):
        with pytest.raises(ValueError, match="num_classes"):
            build_model("densenet121", num_classes=bad_classes)  # type: ignore[arg-type]


def test_registry_lazy_import_and_unfinished_model_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolving one model does not import other models or fail when others are skeletons."""
    from src.models import registry

    imported: list[str] = []
    real_import = importlib.import_module

    def tracked_import(name: str, package: str | None = None) -> ModuleType:
        if name.startswith("src.models."):
            imported.append(name)
        return real_import(name, package)

    monkeypatch.setattr(registry.importlib, "import_module", tracked_import)

    builder = registry.resolve_model_builder("densenet121")
    assert callable(builder)
    assert imported == ["src.models.densenet121.model"]


def test_registry_registration_and_stub_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Custom builders can be registered, validated, and isolated without touching trainer."""
    from src.models import registry

    monkeypatch.setattr(registry, "_CUSTOM_BUILDERS", {})

    class _StubModel:
        def __init__(self, num_classes: int, scale: float = 1.0) -> None:
            self.num_classes = num_classes
            self.scale = scale

    def stub_builder(num_classes: int = 46, **kwargs: object) -> _StubModel:
        scale = float(kwargs.get("scale", 1.0))  # type: ignore[arg-type]
        return _StubModel(num_classes=num_classes, scale=scale)

    registered_key = registry.register_model("CustomStub", stub_builder)
    assert registered_key == "customstub"
    assert "customstub" in registry.list_supported_models()

    model = registry.build_model("customstub", num_classes=10, scale=0.5)
    assert isinstance(model, _StubModel)
    assert model.num_classes == 10
    assert model.scale == 0.5

    with pytest.raises(ValueError, match="already registered"):
        registry.register_model("customstub", stub_builder)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_model("resnet18", stub_builder)
    with pytest.raises(TypeError, match="callable"):
        registry.register_model("not_callable", "bad")  # type: ignore[arg-type]

    # Passing overwrite=True replaces custom builder cleanly
    registry.register_model("customstub", lambda num_classes=46: None, overwrite=True)
    with pytest.raises(TypeError, match="returned None"):
        registry.build_model("customstub", num_classes=46)


def test_registry_missing_builder_attribute_or_not_implemented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing builder attributes and skeleton NotImplementedError propagate cleanly."""
    from src.models import registry

    empty_mod = ModuleType("fake_empty_model")
    monkeypatch.setattr(registry.importlib, "import_module", lambda _name: empty_mod)
    with pytest.raises(RuntimeError, match="build_model"):
        registry.resolve_model_builder("resnet18")

    skeleton_mod = ModuleType("fake_skeleton_model")

    def _not_impl(num_classes: int = 46) -> None:
        raise NotImplementedError("skeleton model")

    skeleton_mod.build_model = _not_impl  # type: ignore[attr-defined]
    monkeypatch.setattr(registry.importlib, "import_module", lambda _name: skeleton_mod)
    with pytest.raises(NotImplementedError, match="skeleton"):
        registry.build_model("vgg16", num_classes=46)


def test_registry_source_has_no_pretrained_or_eager_model_imports() -> None:
    """registry.py must stay lightweight without torchvision or pretrained downloads."""
    text = Path("src/models/registry.py").read_text(encoding="utf-8")
    assert "torchvision" not in text
    assert "load_state_dict_from_url" not in text
    assert "src.models.resnet18" not in text or "_MODEL_SPECS" in text


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
@pytest.mark.parametrize(
    ("model_key", "expected_params"),
    [
        ("densenet121", 7_001_006),
        ("mobilenetv3_small", 1_565_006),
        ("mobilenetv3", 1_565_006),
    ],
)
def test_registry_builds_available_models_matching_direct_builders(
    model_key: str, expected_params: int
) -> None:
    """Registry builds implemented models identically to direct builders and round-trips state_dict."""
    import torch

    from src.models.registry import build_model, resolve_model_builder

    torch.manual_seed(42)
    reg_model = build_model(model_key, num_classes=46)
    direct_builder = resolve_model_builder(model_key)
    torch.manual_seed(42)
    direct_model = direct_builder(num_classes=46)

    assert isinstance(reg_model, torch.nn.Module)
    assert type(reg_model) is type(direct_model)
    assert list(reg_model.state_dict().keys()) == list(direct_model.state_dict().keys())
    total_params = sum(p.numel() for p in reg_model.parameters())
    assert total_params == expected_params

    reg_model.eval()
    direct_model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out_reg = reg_model(x)
        out_direct = direct_model(x)
    assert out_reg.shape == (2, 46)
    assert torch.isfinite(out_reg).all()
    torch.testing.assert_close(out_reg, out_direct)

    # Strict state_dict round-trip
    fresh = build_model(model_key, num_classes=46)
    incompatible = fresh.load_state_dict(reg_model.state_dict(), strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []


def test_scripts_train_delegates_to_registry() -> None:
    """scripts/train.py resolve_model_builder routes through src.models.registry."""
    from scripts.train import resolve_model_builder as train_resolve
    from src.models.registry import resolve_model_builder as reg_resolve

    assert "src.models.registry" in sys.modules
    assert train_resolve("densenet121") is reg_resolve("densenet121")
