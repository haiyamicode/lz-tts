"""Text embeddings for the ``text-embed`` task: multilingual-e5-small, on the CPU.

Lazybird's content store files each title under topics by comparing the vector of its text with
the vector of each topic. The model is 118M parameters: it runs on the CPU so it never competes
with a synthesis for GPU memory, loads on first use and stays (about 0.5 GB of RAM), and a batch
of a few dozen titles takes seconds. It returns vectors only; the topics and the maths are the
API's.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

_LOGGER = logging.getLogger(__name__)

MODEL_ID = "intfloat/multilingual-e5-small"
SNAPSHOT_DIR = "multilingual-e5-small"
DIMENSIONS = 384
MAX_TEXTS = 64
MAX_TEXT_CHARS = 6000
MAX_TOKENS = 512
BATCH_SIZE = 8
DECIMALS = 5


class TextToEmbed(BaseModel):
    model_config = {"extra": "forbid"}

    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class TextEmbedRequest(BaseModel):
    """Input for the ``text-embed`` operation."""

    model_config = {"extra": "forbid"}

    texts: list[TextToEmbed] = Field(min_length=1, max_length=MAX_TEXTS)
    # E5 is trained with a role in front of every text: what is searched for, and what is searched.
    role: Literal["passage", "query"] = "passage"


class TextEmbedInputError(ValueError):
    """A request the model cannot be asked."""


def with_role(role: str, text: str) -> str:
    return f"{role}: {' '.join(text.split())}"


def mean_pool(hidden: Any, mask: Any) -> Any:
    """Average of the token vectors that are not padding: (B, T, D) and (B, T) -> (B, D)."""
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)


class TextEmbedder:
    """A lazy multilingual sentence embedder; unit vectors out."""

    def __init__(self, model_root: str | Path | None = None):
        repo_root = Path(__file__).resolve().parents[2]
        self._model_root = Path(model_root) if model_root is not None else repo_root / "data" / "text-embed"
        self._lock = threading.Lock()
        self._loaded: tuple[Any, Any] | None = None

    def model_source(self) -> str:
        """Pre-baked snapshot when available, else the hub model id."""
        snapshot = self._model_root / SNAPSHOT_DIR
        if (snapshot / "config.json").exists():
            return str(snapshot)
        return MODEL_ID

    def _model(self) -> tuple[Any, Any]:
        with self._lock:
            if self._loaded is not None:
                return self._loaded
            try:
                from transformers import AutoModel, AutoTokenizer

                source = self.model_source()
                _LOGGER.info("Text embedder loading model=%s", source)
                tokenizer = AutoTokenizer.from_pretrained(source)
                model = AutoModel.from_pretrained(source)
                model.eval()
                self._loaded = (tokenizer, model)
                return self._loaded
            except Exception as exc:
                _LOGGER.exception("Text embedder load failed")
                raise RuntimeError(f"Text embedder load failed: {exc}") from exc

    def embed(self, request: TextEmbedRequest) -> dict[str, Any]:
        import torch

        tokenizer, model = self._model()
        texts = [with_role(request.role, item.text) for item in request.texts]
        vectors: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                batch = tokenizer(
                    texts[start : start + BATCH_SIZE],
                    max_length=MAX_TOKENS,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                pooled = mean_pool(model(**batch).last_hidden_state, batch["attention_mask"])
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.extend([round(float(x), DECIMALS) for x in row] for row in pooled.tolist())
        return {
            "model": MODEL_ID,
            "dimensions": DIMENSIONS,
            "role": request.role,
            "vectors": [{"id": item.id, "vector": vector} for item, vector in zip(request.texts, vectors, strict=True)],
        }
