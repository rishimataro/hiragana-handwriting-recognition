"""INT-02 predictor tests: checkpoint reload, DATA-04 preprocessing reuse, top-k mapping and errors.

Uses tiny synthetic checkpoints written to tmp_path; never downloads data or real weights.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from PIL import Image, ImageDraw  # noqa: E402

from src.data.label_mapping import load_label_mapping  # noqa: E402
from src.data.preprocessing import PreprocessingConfig, preprocess_to_tensor  # noqa: E402
from src.inference.predictor import load_predictor  # noqa: E402
from src.training.checkpoint import REQUIRED_CHECKPOINT_KEYS  # noqa: E402

MAPPING = Path("data/manifests/label_mapping.json")
DATASET_VERSION = "etl7-hiragana46-clean-v1"


class TinyNet(torch.nn.Module):
    """Linear stand-in with the real (B,3,64,64) -> (B,46) contract; records its last input."""

    def __init__(self, num_classes: int = 46) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3 * 64 * 64, num_classes)
        self.last_input = None

    def forward(self, x):
        self.last_input = x
        return self.fc(x.flatten(1))


class WrongShapeNet(TinyNet):
    def forward(self, x):
        return super().forward(x)[:, :10]


def tiny_builder(num_classes: int = 46) -> TinyNet:
    return TinyNet(num_classes)


def write_checkpoint(
    path: Path, model: torch.nn.Module, model_key: str = "mobilenetv3_small"
) -> Path:
    payload = {key: None for key in REQUIRED_CHECKPOINT_KEYS}
    payload.update(
        schema_version=1,
        run_id="test-run",
        model_key=model_key,
        model_state_dict=model.state_dict(),
        dataset_version=DATASET_VERSION,
        mapping_ref=str(MAPPING),
        seed=42,
        epoch=1,
        resolved_config={
            "data_contract": {"image_size": [64, 64], "input_channels": 3, "num_classes": 46},
            "dataset": {"preprocessing": {"normalization": {"mean": [0.5] * 3, "std": [0.5] * 3}}},
        },
    )
    torch.save(payload, path)
    return path


def drawing() -> Image.Image:
    image = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(image).line([(30, 40), (100, 90)], fill=0, width=8)
    return image


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    return write_checkpoint(tmp_path / "best.pt", TinyNet())


def test_predict_returns_sorted_topk_with_mapped_characters(checkpoint: Path) -> None:
    predictor = load_predictor("mobilenetv3", checkpoint, model_builder=tiny_builder)
    ranked = predictor.predict(drawing(), top_k=5)

    mapping = load_label_mapping(MAPPING)
    assert len(ranked) == 5
    assert [t.score for t in ranked] == sorted((t.score for t in ranked), reverse=True)
    assert all(0 <= t.id <= 45 for t in ranked)
    assert all(t.char == mapping.index_to_character(t.id) for t in ranked)
    assert 0 < sum(t.score for t in ranked) <= 1 + 1e-6
    assert predictor.model_key == "mobilenetv3_small"


def test_predict_feeds_the_data04_tensor_in_eval_mode(checkpoint: Path) -> None:
    predictor = load_predictor("mobilenetv3_small", checkpoint, model_builder=tiny_builder)
    predictor.predict(drawing(), top_k=1)

    model = predictor.model
    assert not model.training
    expected = preprocess_to_tensor(drawing(), PreprocessingConfig()).unsqueeze(0)
    assert model.last_input.shape == (1, 3, 64, 64)
    assert model.last_input.dtype == torch.float32
    assert torch.equal(model.last_input, expected)
    assert not model.last_input.requires_grad


def test_real_registry_architecture_round_trips(tmp_path: Path) -> None:
    from src.models.registry import build_model

    torch.manual_seed(0)
    path = write_checkpoint(tmp_path / "best.pt", build_model("mobilenetv3_small"))
    ranked = load_predictor("mobilenetv3_small", path).predict(drawing(), top_k=3)
    assert len(ranked) == 3


def test_rejects_checkpoint_of_another_model(checkpoint: Path) -> None:
    with pytest.raises(ValueError, match="model_key mismatch"):
        load_predictor("densenet121", checkpoint, model_builder=tiny_builder)


def test_rejects_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_predictor("mobilenetv3_small", tmp_path / "nope.pt", model_builder=tiny_builder)


def test_rejects_weights_for_a_different_architecture(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "best.pt", torch.nn.Linear(4, 46))
    with pytest.raises(RuntimeError, match="model_state_dict"):
        load_predictor("mobilenetv3_small", path, model_builder=tiny_builder)


def test_rejects_unknown_model_key(checkpoint: Path) -> None:
    with pytest.raises(ValueError):
        load_predictor("resnet50", checkpoint)


@pytest.mark.parametrize("top_k", [0, 47])
def test_rejects_top_k_out_of_range(checkpoint: Path, top_k: int) -> None:
    predictor = load_predictor("mobilenetv3_small", checkpoint, model_builder=tiny_builder)
    with pytest.raises(ValueError, match="top_k"):
        predictor.predict(drawing(), top_k=top_k)


def test_rejects_blank_image(checkpoint: Path) -> None:
    predictor = load_predictor("mobilenetv3_small", checkpoint, model_builder=tiny_builder)
    with pytest.raises(ValueError):
        predictor.predict(Image.new("L", (64, 64), 255), top_k=1)


def test_rejects_logits_with_wrong_shape(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "best.pt", WrongShapeNet())
    predictor = load_predictor("mobilenetv3_small", path, model_builder=WrongShapeNet)
    with pytest.raises(RuntimeError, match="logits"):
        predictor.predict(drawing(), top_k=1)
