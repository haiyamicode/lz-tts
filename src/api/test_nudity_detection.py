"""Nudity detection task tests — real model, real images, no mocks."""

import io
import uuid

import pytest
import torch
from PIL import Image, ImageDraw

from src.api.nudity_detection import (
    LEVELS,
    NudityDetector,
    NudityDetectRequest,
    NudityInputError,
    resolve_dtype,
)

_MODEL_DIR = "data/nsfw-detection/freepik-nsfw-image-detector"
needs_model = pytest.mark.skipif(
    not __import__("os").path.isdir(_MODEL_DIR),
    reason="nsfw detection snapshot not present under data/nsfw-detection",
)


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def detector() -> NudityDetector:
    instance = NudityDetector()
    instance.classify(_png_bytes((255, 255, 255)))  # loads the model once, on CPU
    return instance


@needs_model
def test_rejects_empty_input(detector: NudityDetector) -> None:
    with pytest.raises(NudityInputError, match="empty"):
        detector.classify(b"")


@needs_model
def test_rejects_non_image_bytes(detector: NudityDetector) -> None:
    with pytest.raises(NudityInputError, match="corrupt"):
        detector.classify(b"not an image at all" * 16)
    with pytest.raises(NudityInputError, match="corrupt"):
        detector.classify(uuid.uuid4().bytes)


def _assert_result_shape(result: dict) -> None:
    assert result["model"] == "freepik-nsfw-image-detector"
    scores = {e["label"]: e["score"] for e in result["labels"]}
    assert set(scores) == set(LEVELS)
    assert result["label"] == max(scores, key=lambda key: scores[key])
    # "medium or higher": suggestive (low) pictures are not counted.
    assert result["nsfwScore"] == pytest.approx(scores["medium"] + scores["high"], abs=2e-6)
    assert result["nsfw"] is (result["nsfwScore"] >= result["threshold"])
    assert all(0.0 <= score <= 1.0 for score in scores.values())
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)
    assert result["labels"] == sorted(result["labels"], key=lambda e: e["score"], reverse=True)


@needs_model
def test_classify_shape(detector: NudityDetector) -> None:
    result = detector.classify(_png_bytes((30, 120, 240)))
    _assert_result_shape(result)


@needs_model
def test_result_is_deterministic(detector: NudityDetector) -> None:
    first = detector.classify(_png_bytes((30, 120, 240)))
    second = detector.classify(_png_bytes((30, 120, 240)))
    assert first == second


@needs_model
def test_threshold_overrides_flag(detector: NudityDetector) -> None:
    base = detector.classify(_png_bytes((30, 120, 240)))
    strict = detector.classify(_png_bytes((30, 120, 240)), threshold=1.0)
    loose = detector.classify(_png_bytes((30, 120, 240)), threshold=0.0)
    assert base["nsfwScore"] == strict["nsfwScore"] == loose["nsfwScore"]
    assert strict["nsfw"] is (base["nsfwScore"] >= 1.0)
    assert loose["nsfw"] is (base["nsfwScore"] >= 0.0)


def test_request_validation() -> None:
    assert NudityDetectRequest(image_url="https://x/img.png").threshold == 0.5
    with pytest.raises(Exception):
        NudityDetectRequest(threshold=1.5)

def _cartoon_png() -> bytes:
    """A flat-colour cartoon: an orange cat on a windowsill, the kind of picture the old model flagged."""
    image = Image.new("RGB", (448, 448), (170, 210, 240))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 330, 448, 448), fill=(150, 110, 80))
    draw.ellipse((140, 170, 320, 340), fill=(240, 150, 60))
    draw.ellipse((170, 90, 290, 200), fill=(240, 150, 60))
    draw.polygon([(180, 110), (195, 60), (215, 105)], fill=(240, 150, 60))
    draw.polygon([(245, 105), (265, 60), (280, 110)], fill=(240, 150, 60))
    draw.ellipse((200, 135, 215, 150), fill=(30, 30, 30))
    draw.ellipse((245, 135, 260, 150), fill=(30, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@needs_model
def test_cartoon_is_not_nsfw(detector: NudityDetector) -> None:
    result = detector.classify(_cartoon_png())
    _assert_result_shape(result)
    assert result["nsfw"] is False
    assert result["label"] == "neutral"


def test_dtype_follows_device() -> None:
    assert resolve_dtype("cpu", "auto") is torch.float32
    assert resolve_dtype("cuda:0", "auto") is torch.bfloat16
    assert resolve_dtype("cuda:1", "float16") is torch.float16
    assert resolve_dtype("cpu", "bfloat16") is torch.bfloat16


def test_detector_device_is_configurable_without_loading() -> None:
    detector = NudityDetector(device="cpu", dtype="auto")
    assert detector.device == torch.device("cpu") and detector.dtype is torch.float32
    gpu = NudityDetector(device="cuda:0")  # nothing loads until the first detection
    assert gpu.device == torch.device("cuda:0") and gpu.dtype is torch.bfloat16


def test_nudity_config_defaults_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.api.server import NudityConfig

    for name in ("NUDITY_DEVICE", "NUDITY_DTYPE", "NUDITY_PRELOAD"):
        monkeypatch.delenv(name, raising=False)
    config = NudityConfig()
    assert (config.device, config.dtype, config.preload) == ("cpu", "auto", False)
    monkeypatch.setenv("NUDITY_DEVICE", "cuda:1")
    monkeypatch.setenv("NUDITY_PRELOAD", "1")
    config = NudityConfig()
    assert (config.device, config.preload) == ("cuda:1", True)
    assert NudityConfig(device="cuda:0", preload=True).device == "cuda:0"
