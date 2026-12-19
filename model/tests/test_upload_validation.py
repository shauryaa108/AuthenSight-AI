"""Upload validation tests for the FastAPI inference service.

Run from the repository root:  pytest model/tests
(requires: pip install -r requirements.txt pytest httpx)
"""
import io
import os
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import app as inference_app  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    # Never download or run the real model in validation tests.
    monkeypatch.setattr(inference_app, "load_model", lambda: None)
    monkeypatch.setattr(
        inference_app, "detect_deepfake_pil",
        lambda image: {"label": "REAL", "confidence": 99.0},
    )
    return TestClient(inference_app.app)


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_predict_rejects_unsupported_content_type(client):
    r = client.post("/predict", files={"queryObject": ("a.gif", b"x", "image/gif")})
    assert r.status_code == 400


def test_predict_rejects_empty_file(client):
    r = client.post("/predict", files={"queryObject": ("a.png", b"", "image/png")})
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_predict_rejects_corrupt_image(client):
    r = client.post("/predict", files={"queryObject": ("a.png", b"not-an-image", "image/png")})
    assert r.status_code == 400


def test_predict_rejects_oversized_image(client, monkeypatch):
    monkeypatch.setattr(inference_app, "MAX_IMAGE_BYTES", 1024)
    r = client.post("/predict", files={"queryObject": ("a.png", b"0" * 2048, "image/png")})
    assert r.status_code == 413


def test_predict_accepts_valid_image(client):
    r = client.post("/predict", files={"queryObject": ("a.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json() == {"label": "REAL", "confidence": 99.0}


def test_predict_video_rejects_bad_extension(client):
    r = client.post("/predict-video", files={"queryObject": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 400


def test_predict_video_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(inference_app, "MAX_VIDEO_BYTES", 1024)
    r = client.post("/predict-video", files={"queryObject": ("a.mp4", b"0" * 2048, "video/mp4")})
    assert r.status_code == 413


def test_predict_video_cleans_up_temp_file_on_failure(client, monkeypatch):
    seen = {}

    def boom(path, every_n_frames=10):
        seen["path"] = path
        raise RuntimeError("decoder crashed")

    monkeypatch.setattr(inference_app, "extract_frames", boom)
    r = client.post("/predict-video", files={"queryObject": ("a.mp4", b"data", "video/mp4")})
    assert r.status_code == 400
    assert not os.path.exists(seen["path"])


def test_predict_video_corrupt_video_returns_400(client):
    r = client.post("/predict-video", files={"queryObject": ("a.mp4", b"garbage", "video/mp4")})
    assert r.status_code == 400
