from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import settings
from src.inference import InferenceEngine

client = TestClient(app)

MOCK_RESULT = {
    "filename": "part.png",
    "status": "REJECT",
    "inference_time_ms": 15.5,
    "count": 1,
    "detections": [
        {"label": "scratch", "confidence": 0.95, "bbox": {"x_min": 10, "y_min": 10, "x_max": 50, "y_max": 50}}
    ],
}


def png_bytes(h=64, w=64, value=128) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


def test_root_endpoint():
    data = client.get("/").json()
    assert data["service"] == "Manufacturing Vision Pro"
    assert data["version"] == settings.VERSION


def test_health_check():
    data = client.get("/health").json()
    assert data["status"] in {"operational", "degraded"}
    assert isinstance(data["model_loaded"], bool)
    assert isinstance(data["classes"], list)


@patch("src.api.engine")
def test_inspect_returns_detections(mock_engine):
    mock_engine.predict.return_value = MOCK_RESULT
    r = client.post("/inspect", files={"file": ("part.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json()["detections"][0]["label"] == "scratch"


@patch("src.api.engine")
def test_inspect_annotated_returns_png_and_headers(mock_engine):
    mock_engine.predict.return_value = MOCK_RESULT
    mock_engine.annotate.side_effect = InferenceEngine.annotate
    r = client.post("/inspect/annotated", files={"file": ("part.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["x-inspection-status"] == "REJECT"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (64, 64, 3)
    assert not np.all(img == 128)  # a box was drawn


def test_inspect_rejects_wrong_type():
    r = client.post("/inspect", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_inspect_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
    r = client.post("/inspect", files={"file": ("part.png", png_bytes(), "image/png")})
    assert r.status_code == 413


@patch("src.api.engine")
def test_inspect_without_model_is_503(mock_engine):
    mock_engine.predict.side_effect = RuntimeError("Model is not initialized.")
    r = client.post("/inspect", files={"file": ("part.png", png_bytes(), "image/png")})
    assert r.status_code == 503


def test_preprocess_rejects_garbage():
    with pytest.raises(ValueError):
        InferenceEngine().preprocess(b"not an image")


def test_preprocess_applies_clahe_and_keeps_shape():
    # A dark, low-contrast image should gain contrast after CLAHE.
    rng = np.random.default_rng(0)
    img = (40 + rng.integers(0, 10, (128, 128, 3))).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    out = InferenceEngine().preprocess(buf.tobytes())
    assert out.shape == img.shape
    assert out.std() > img.std()
