"""API contract tests for demo/server with a stand-in predictor (no torch, no checkpoints)."""

from __future__ import annotations

import io

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from demo.server.app import TopK, create_app, load_predictors  # noqa: E402


class StubPredictor:
    """Test double: always reads あ first, so routing and JSON shape can be checked."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def predict(self, image: Image.Image, top_k: int) -> list[TopK]:
        self.calls.append(top_k)
        ranked = [TopK(0, "あ", 0.9), TopK(4, "お", 0.06), TopK(2, "う", 0.04)]
        return ranked[:top_k]


def png(draw: bool = True, size: int = 64) -> bytes:
    image = Image.new("L", (size, size), 255)
    if draw:
        for x in range(10, 50):
            image.putpixel((x, 32), 0)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def stubs() -> dict[str, StubPredictor]:
    return {"densenet121": StubPredictor(), "vgg16": StubPredictor()}


@pytest.fixture
def client(stubs: dict[str, StubPredictor]) -> TestClient:
    return TestClient(create_app(stubs))


def post(client: TestClient, data: bytes, **fields: str):
    return client.post("/predict", files={"image": ("d.png", data, "image/png")}, data=fields)


def test_health_lists_loaded_models(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body == {"status": "ok", "models": ["densenet121", "vgg16"]}


def test_predict_runs_every_model_in_flutter_shape(client, stubs) -> None:
    res = post(client, png(), top_k="2")

    assert res.status_code == 200
    preds = res.json()["predictions"]
    assert [p["model_key"] for p in preds] == ["densenet121", "vgg16"]
    first = preds[0]
    assert (first["pred_id"], first["char"], first["romaji"]) == (0, "あ", "a")
    assert first["topk"] == [
        {"id": 0, "char": "あ", "score": 0.9},
        {"id": 4, "char": "お", "score": 0.06},
    ]
    assert first["latency_ms"] >= 0
    assert stubs["vgg16"].calls == [2]


def test_predict_can_select_models(client, stubs) -> None:
    res = post(client, png(), models="vgg16")
    assert [p["model_key"] for p in res.json()["predictions"]] == ["vgg16"]
    assert stubs["densenet121"].calls == []


@pytest.mark.parametrize(
    ("data", "fields", "detail"),
    [
        (b"not an image", {}, "Không đọc được ảnh"),
        (png(draw=False), {}, "Ảnh trống"),
        (png(), {"top_k": "11"}, "top_k phải trong khoảng 1..10"),
        (png(), {"models": "resnet50"}, "Model không có trên server: resnet50"),
    ],
)
def test_predict_rejects_bad_input(client, data, fields, detail) -> None:
    res = post(client, data, **fields)
    assert res.status_code == 422
    assert res.json()["detail"] == detail


def test_predict_rejects_oversized_upload(client) -> None:
    res = post(client, b"\0" * (2 * 1024 * 1024 + 1))
    assert res.status_code == 413


def test_predict_turns_predictor_rejection_into_422() -> None:
    class Rejecting:
        def predict(self, image, top_k):
            raise ValueError("dynamic range too low")

    res = post(TestClient(create_app({"vgg16": Rejecting()})), png())
    assert res.status_code == 422
    assert res.json()["detail"] == "Ảnh không dùng được: dynamic range too low"


def test_predict_without_models_is_unavailable() -> None:
    res = post(TestClient(create_app({})), png())
    assert res.status_code == 503
    assert "INT-02" in res.json()["detail"]


def test_romaji_covers_all_46_classes() -> None:
    from demo.server.app import ROMAJI

    assert len(ROMAJI) == 46


def test_load_predictors_uses_library_builder_only_for_torchvision_keys(tmp_path, monkeypatch) -> None:
    import src.inference.predictor as inference

    for key in ("vgg16", "vgg16_torchvision"):
        (tmp_path / key).mkdir()
        (tmp_path / key / "best.pt").write_bytes(b"x")
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(
        inference, "load_predictor", lambda key, path, model_builder=None: (key, model_builder)
    )

    loaded = load_predictors()

    assert list(loaded) == ["vgg16", "vgg16_torchvision"]
    assert loaded["vgg16"] == ("vgg16", None)
    key, builder = loaded["vgg16_torchvision"]
    assert key == "vgg16"
    assert builder.args == ("vgg16",)
