"""INT-02: load a trusted checkpoint and predict Hiragana from new images.

Reuses the shared pieces so inference matches evaluation exactly: TRAIN-03 checkpoint loading and
validation, the INT-01 registry for the architecture, DATA-04 deterministic preprocessing (no
augmentation) and the canonical label mapping. Scores are softmax outputs, not calibrated
probabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from PIL import Image

from src.data.label_mapping import LabelMapping, load_label_mapping
from src.data.preprocessing import PreprocessingConfig, preprocess_to_tensor
from src.models.registry import normalize_model_name, resolve_model_builder
from src.training.checkpoint import load_checkpoint, restore_checkpoint_into

NUM_CLASSES = 46
DEFAULT_MAPPING = Path("data/manifests/label_mapping.json")


class TopK(NamedTuple):
    id: int
    char: str
    score: float


def preprocessing_from_config(resolved: Mapping[str, Any]) -> PreprocessingConfig:
    """Build the evaluation preprocessing contract from a checkpoint's resolved config."""
    try:
        contract = resolved["data_contract"]
        norm = resolved["dataset"]["preprocessing"]["normalization"]
        return PreprocessingConfig(
            image_size=(int(contract["image_size"][0]), int(contract["image_size"][1])),
            input_channels=int(contract["input_channels"]),
            mean=tuple(float(v) for v in norm["mean"]),
            std=tuple(float(v) for v in norm["std"]),
        )
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Checkpoint resolved_config lacks preprocessing contract: {exc}") from exc


class Predictor:
    """One loaded model in eval mode; call predict() per image."""

    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        run_id: str,
        mapping: LabelMapping,
        preprocessing: PreprocessingConfig,
        device: str,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.run_id = run_id
        self.mapping = mapping
        self.preprocessing = preprocessing
        self.device = device

    def predict(self, image: Image.Image | str | Path, top_k: int = 5) -> list[TopK]:
        """Return the top_k classes for one image, highest score first."""
        import torch

        if not 1 <= top_k <= NUM_CLASSES:
            raise ValueError(f"top_k must be in 1..{NUM_CLASSES}, got {top_k}")
        x = preprocess_to_tensor(image, self.preprocessing).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
        if tuple(logits.shape) != (1, NUM_CLASSES):
            raise RuntimeError(
                f"{self.model_key} returned logits of shape {tuple(logits.shape)}, expected (1, {NUM_CLASSES})"
            )
        scores, ids = torch.softmax(logits[0], dim=0).topk(top_k)
        return [
            TopK(int(i), self.mapping.index_to_character(int(i)), float(s))
            for s, i in zip(scores, ids, strict=True)
        ]


def load_predictor(
    model_key: str,
    checkpoint_path: str | Path,
    *,
    mapping_path: str | Path = DEFAULT_MAPPING,
    device: str = "cpu",
    model_builder: Callable[..., Any] | None = None,
) -> Predictor:
    """Load a trusted project checkpoint for model_key; never falls back to another model."""
    key = normalize_model_name(model_key)
    mapping = load_label_mapping(mapping_path, expected_num_classes=NUM_CLASSES)
    payload = load_checkpoint(
        checkpoint_path,
        map_location=device,
        trusted=True,
        expected_model_key=key,
        expected_dataset_version=mapping.dataset_version,
    )
    builder = model_builder or resolve_model_builder(key)
    model = builder(num_classes=NUM_CLASSES)
    restore_checkpoint_into(payload, model=model)
    model.to(device).eval()
    return Predictor(
        model=model,
        model_key=key,
        run_id=str(payload["run_id"]),
        mapping=mapping,
        preprocessing=preprocessing_from_config(payload["resolved_config"]),
        device=device,
    )
