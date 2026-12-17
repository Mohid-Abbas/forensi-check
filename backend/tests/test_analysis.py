import base64
import io
import threading
from unittest.mock import patch

import anyio
import httpx
import numpy as np
import pytest
from PIL import Image

from app import main
from app.services import fusion, preprocess, vit_stream
from app.services.config import get_float_env
from app.services.noise_stream import run_noise_stream


def image_bytes(fmt="PNG", size=(32, 16), **options):
    buffer = io.BytesIO()
    Image.new("RGB", size, "gray").save(buffer, format=fmt, **options)
    return buffer.getvalue()


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(monkeypatch, anyio_backend):
    monkeypatch.delenv("FORENSICHECK_VIT_WEIGHTS", raising=False)
    vit_stream.get_vit_classifier.cache_clear()
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
        yield api
    vit_stream.get_vit_classifier.cache_clear()


async def upload(client, data, mime="image/png"):
    return await client.post("/analyze", files={"file": ("input", data, mime)})


@pytest.mark.anyio
@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
async def test_neutral_analysis_is_offline_and_inconclusive(client, fmt):
    with patch.object(vit_stream, "load_checkpoint", side_effect=AssertionError):
        response = await upload(client, image_bytes(fmt), f"image/{fmt.lower()}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["verdict"] == "Inconclusive"
    assert payload["decision_band"] == "low"
    assert not payload["model_calibrated"]
    assert payload["cnn_signal"]["value"] == 0.5
    with Image.open(io.BytesIO(base64.b64decode(payload["heatmap"]))) as overlay:
        assert overlay.format == "PNG"
        assert overlay.size == (32, 16)


@pytest.mark.anyio
async def test_rejects_invalid_images_without_running_inference(client, monkeypatch):
    with patch.object(main, "get_vit_classifier", side_effect=AssertionError):
        for data in (b"", b"not an image", image_bytes("JPEG")[:50], image_bytes("GIF")):
            assert (await upload(client, data)).status_code == 400
        assert (await upload(client, image_bytes(), "text/plain")).status_code == 400
        monkeypatch.setattr(preprocess, "MAX_PIXELS", 500)
        assert (await upload(client, image_bytes())).status_code == 413
        monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 4)
        assert (await upload(client, b"12345")).status_code == 413


@pytest.mark.anyio
async def test_health_remains_responsive_during_analysis(client, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_decode(data):
        started.set()
        assert release.wait(timeout=5)
        return preprocess.decode_image(data)

    monkeypatch.setattr(main, "decode_image", slow_decode)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(upload, client, image_bytes())
        try:
            assert await anyio.to_thread.run_sync(started.wait, 3)
            assert (await client.get("/health")).json() == {"ok": True}
        finally:
            release.set()


@pytest.mark.anyio
async def test_overlay_respects_orientation_and_size_limit(client):
    exif = Image.Exif()
    exif[274] = 6
    response = await upload(client, image_bytes("JPEG", (4096, 128), exif=exif), "image/jpeg")
    with Image.open(io.BytesIO(base64.b64decode(response.json()["heatmap"]))) as overlay:
        assert overlay.size == (64, 2048)


@pytest.mark.anyio
async def test_bad_model_does_not_produce_a_verdict(client, monkeypatch):
    monkeypatch.setenv("FORENSICHECK_VIT_WEIGHTS", "missing.pth")
    response = await upload(client, image_bytes())
    assert response.status_code == 503
    assert "missing.pth" not in response.text


def test_checkpoint_requires_complete_weights_and_binary_classes(tmp_path, monkeypatch):
    import torch
    from torchvision import models

    monkeypatch.delenv("FORENSICHECK_AI_CLASS_INDEX", raising=False)
    monkeypatch.setattr(models, "vit_b_16", lambda weights, num_classes: torch.nn.Linear(3, num_classes))
    path = tmp_path / "weights.pth"
    state = torch.nn.Linear(3, 2).state_dict()
    torch.save({"model_state_dict": state, "class_to_idx": {"ai": 1, "real": 0}}, path)
    model, index = vit_stream.load_checkpoint(str(path), "cpu")
    assert not model.training and index == 1
    torch.save(state, path)
    assert vit_stream.load_checkpoint(str(path), "cpu")[1] == 0
    monkeypatch.setenv("FORENSICHECK_AI_CLASS_INDEX", "2")
    with pytest.raises(vit_stream.ModelConfigurationError):
        vit_stream.load_checkpoint(str(path), "cpu")
    monkeypatch.setenv("FORENSICHECK_AI_CLASS_INDEX", "1")
    assert vit_stream.load_checkpoint(str(path), "cpu")[1] == 1
    del state["bias"]
    torch.save(state, path)
    with pytest.raises(vit_stream.ModelConfigurationError):
        vit_stream.load_checkpoint(str(path), "cpu")


def test_noise_detects_both_light_and_dark_details():
    gray = np.full((32, 32), 128, dtype=np.uint8)
    gray[8, 8] = 0
    gray[24, 24] = 255
    residual = run_noise_stream(gray).residual
    assert residual[8, 8] > 240 and residual[24, 24] > 240


def test_decision_uses_displayed_score(monkeypatch):
    monkeypatch.setattr(fusion, "AUTHENTIC_THRESHOLD", 50)
    result = fusion.fuse_scores(0.50001, 0.50001, 0.50001, True)
    assert result.authenticity_score == 50 and result.verdict == "Authentic"
    assert fusion.fuse_scores(1, 1, 1, True).verdict == "AI-Generated"
    assert fusion.fuse_scores(0, 0, 0, False).verdict == "Inconclusive"


@pytest.mark.parametrize("invalid", ["nan", "inf", "-1", "101", "bad"])
def test_invalid_threshold_falls_back(monkeypatch, invalid):
    monkeypatch.setenv("THRESHOLD", invalid)
    assert get_float_env("THRESHOLD", 50, 100) == 50
