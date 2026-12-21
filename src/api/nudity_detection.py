"""Nudity/NSFW image classification for the ``detect-nudity`` task.

Freepik/nsfw_image_detector: timm ``eva02_base_patch14_448`` (86M params, bf16 weights, MIT)
fine-tuned into four levels, ``neutral`` / ``low`` / ``medium`` / ``high``. It replaced
Marqo/nsfw-image-detection-384, a ViT-tiny that read clean cartoons, anime and children's-book
pictures as NSFW (a cat on a windowsill at 0.86); Freepik reads those neutral at 0.99+.

``nsfwScore`` is P(medium) + P(high): "medium or higher", Freepik's own default gate. At the
callers' 0.5 threshold that blocks clear nudity and explicit content while letting suggestive
pictures (cleavage, swimwear: ``low``) through.

Device: ``nudity.device`` in the server config (``NUDITY_DEVICE``), CPU by default: about 1 s a
picture there, which keeps the 16 GB rented GPUs free; a worker with room to spare (the home
3090) sets ``cuda:N`` and, with ``nudity.preload``, holds it resident from start (~540 MB VRAM,
10-30 ms a picture in bf16). Otherwise the weights load on the first detection, so TTS-only
workers never pay for them.

Model directory resolution: the pre-baked ``data/nsfw-detection`` snapshot (shipped by
scripts/download_data.py) when present, else the Hugging Face hub.
"""

from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path
from typing import Any

import timm
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from timm.data import create_transform, resolve_data_config

_LOGGER = logging.getLogger(__name__)

TIMM_ARCH = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"
HUB_MODEL_ID = "Freepik/nsfw_image_detector"
SNAPSHOT_DIR = "freepik-nsfw-image-detector"
LEVELS = ("neutral", "low", "medium", "high")
# Levels that count as NSFW: "medium or higher". `low` (suggestive) is allowed.
NSFW_LEVELS = ("medium", "high")


class NudityDetectRequest(BaseModel):
    """Input for the ``detect-nudity`` operation (one image)."""

    image_url: str | None = None
    image_base64: str | None = None
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class NudityInputError(ValueError):
    """Invalid image input (undecodable bytes, empty data, neither source set)."""


def resolve_dtype(device: str, dtype: str) -> torch.dtype:
    """``auto``: bf16 on CUDA (what the model was trained in), fp32 on CPU."""
    if dtype == "auto":
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]


class NudityDetector:
    """Lazy four-level classifier on a configurable device; returns label scores for one image."""

    def __init__(
        self,
        model_root: str | Path | None = None,
        device: str = "cpu",
        dtype: str = "auto",
    ):
        repo_root = Path(__file__).resolve().parents[2]
        self._model_root = (
            Path(model_root)
            if model_root is not None
            else repo_root / "data" / "nsfw-detection"
        )
        self._snapshot_dir = self._model_root / SNAPSHOT_DIR
        self.device = torch.device(device)
        self.dtype = resolve_dtype(device, dtype)
        self._transform: Any = None
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def model_source(self) -> str:
        """Pre-baked snapshot when available, else the hub model id."""
        if (self._snapshot_dir / "model.safetensors").exists():
            return str(self._snapshot_dir)
        return HUB_MODEL_ID

    @property
    def model_label(self) -> str:
        """Short model name for result payloads."""
        source = self.model_source
        if source == HUB_MODEL_ID:
            return HUB_MODEL_ID
        return Path(source).name

    def _weights_path(self) -> Path:
        source = self.model_source
        if source != HUB_MODEL_ID:
            return self._snapshot_dir / "model.safetensors"
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(HUB_MODEL_ID, "model.safetensors"))

    def _check_labels(self) -> None:
        """The snapshot's config.json must name the levels in the order the head scores them."""
        config_path = self._snapshot_dir / "config.json"
        if not config_path.exists():
            return
        with config_path.open(encoding="utf-8") as f:
            names = json.load(f).get("label_names")
        if names is not None and tuple(names) != LEVELS:
            raise RuntimeError(f"Unexpected label_names {names} in {config_path}; expected {list(LEVELS)}")

    def load(self) -> None:
        """Loads the weights onto the device now (once); detection calls this itself."""
        with self._lock:
            if self._model is not None:
                return
            try:
                from safetensors.torch import load_file

                _LOGGER.info(
                    "Nudity detector loading model=%s device=%s dtype=%s",
                    self.model_label,
                    self.device,
                    self.dtype,
                )
                self._check_labels()
                model = timm.create_model(TIMM_ARCH, pretrained=False, num_classes=len(LEVELS))
                model.load_state_dict(load_file(str(self._weights_path())), strict=True)
                model.to(device=self.device, dtype=self.dtype).eval()
                self._transform = create_transform(**resolve_data_config({}, model=model))
                self._model = model
                _LOGGER.info("Nudity detector loaded model=%s levels=%s", self.model_label, LEVELS)
            except Exception as exc:
                _LOGGER.exception("Nudity detector load failed model=%s", self.model_label)
                raise RuntimeError(f"Nudity detector load failed: {exc}") from exc

    def classify(self, image_bytes: bytes, threshold: float = 0.5) -> dict[str, Any]:
        """Score one encoded image; returns label, scores, and nsfw flag (medium or higher)."""
        if not image_bytes:
            raise NudityInputError("Nudity detection input is empty")
        self.load()
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise NudityInputError("Unsupported or corrupt image data") from exc

        inputs = self._transform(image).unsqueeze(0).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            logits = self._model(inputs)[0]
        probabilities = torch.softmax(logits.float(), dim=0).cpu().tolist()

        scored = sorted(
            (
                {"label": label, "score": round(float(score), 6)}
                for label, score in zip(LEVELS, probabilities, strict=True)
            ),
            key=lambda entry: entry["score"],
            reverse=True,
        )
        top = scored[0]
        nsfw_score = round(
            sum(float(score) for label, score in zip(LEVELS, probabilities, strict=True) if label in NSFW_LEVELS),
            6,
        )
        return {
            "label": top["label"],
            "score": top["score"],
            "nsfw": nsfw_score >= threshold,
            "nsfwScore": nsfw_score,
            "threshold": threshold,
            "labels": scored,
            "model": self.model_label,
        }
