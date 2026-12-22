"""Thin FastAPI layer for the Flutter demo: POST /predict runs one image through every loaded model.

Model loading and DATA-04 preprocessing belong to INT-02 (src/inference/predictor.py, TV01).
This module only validates the upload, calls each predictor and shapes the JSON the app expects.
Run from the repository root:
    CHECKPOINT_DIR=/path/to/checkpoints uvicorn demo.server.app:app --port 8000
"""

from __future__ import annotations

import io
import logging
import os
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple, Protocol

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
BASE_KEYS = ("densenet121", "resnet18", "mobilenetv3_small", "vgg16")
# Every architecture also has its TorchVision (library) counterpart.
LIBRARY_SUFFIX = "_torchvision"
MODEL_KEYS = tuple(k for base in BASE_KEYS for k in (base, base + LIBRARY_SUFFIX))

_KANA = (
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
)
_ROMA = (
    "a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no "
    "ha hi fu he ho ma mi mu me mo ya yu yo ra ri ru re ro wa wo n"
).split()
ROMAJI = dict(zip(_KANA, _ROMA, strict=True))

log = logging.getLogger(__name__)


class TopK(NamedTuple):
    id: int
    char: str
    score: float


class Predictor(Protocol):
    """What the server needs from INT-02: ranked top-k for one PIL image, scores from softmax."""

    def predict(self, image: Image.Image, top_k: int) -> list[TopK]: ...


def create_app(predictors: dict[str, Predictor]) -> FastAPI:
    app = FastAPI(title="Hiragana 46 inference")
    # Public demo with no cookies or credentials, so any origin may call it.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "models": list(predictors)}

    @app.post("/predict")
    async def predict(
        image: UploadFile = File(...),
        models: str | None = Form(None),
        top_k: int = Form(5),
    ) -> dict:
        if not predictors:
            raise HTTPException(503, "Chưa nạp model nào: cần predictor INT-02 và checkpoint")
        if not 1 <= top_k <= 10:
            raise HTTPException(422, "top_k phải trong khoảng 1..10")
        keys = [k.strip() for k in models.split(",")] if models else list(predictors)
        unknown = [k for k in keys if k not in predictors]
        if unknown:
            raise HTTPException(422, f"Model không có trên server: {', '.join(unknown)}")

        data = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Ảnh lớn hơn 2 MB")
        try:
            picture = Image.open(io.BytesIO(data))
            picture.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(422, "Không đọc được ảnh") from None
        low, high = picture.convert("L").getextrema()
        if low == high:
            raise HTTPException(422, "Ảnh trống")

        results = []
        for key in keys:
            start = time.perf_counter()
            try:
                ranked = predictors[key].predict(picture, top_k)
            except ValueError as exc:  # INT-02 rejects images it cannot preprocess
                raise HTTPException(422, f"Ảnh không dùng được: {exc}") from exc
            latency_ms = (time.perf_counter() - start) * 1000
            best = ranked[0]
            results.append(
                {
                    "model_key": key,
                    "pred_id": best.id,
                    "char": best.char,
                    "romaji": ROMAJI[best.char],
                    "latency_ms": round(latency_ms, 2),
                    "topk": [t._asdict() for t in ranked],
                }
            )
        return {"predictions": results}

    return app


def load_predictors() -> dict[str, Predictor]:
    """Load `<CHECKPOINT_DIR>/<model_key>/best.pt` through INT-02; missing pieces leave the model out."""
    root = Path(os.environ.get("CHECKPOINT_DIR", "artifacts/demo_checkpoints"))
    try:
        from src.inference.predictor import load_predictor  # INT-02, owned by TV01
    except ImportError:
        log.warning(
            "src.inference.predictor.load_predictor chưa có (INT-02); server chạy không có model"
        )
        return {}
    loaded = {}
    for key in MODEL_KEYS:
        path = root / key / "best.pt"
        if path.is_file():
            base = key.removesuffix(LIBRARY_SUFFIX)
            builder = None  # INT-01 registry: the team's own implementation
            if base != key:
                from src.models.library_models import build_library_model

                builder = partial(build_library_model, base)
            loaded[key] = load_predictor(base, path, model_builder=builder)
        else:
            log.warning("Thiếu checkpoint %s", path)
    return loaded


app = create_app(load_predictors())
