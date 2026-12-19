import pytest
import torch
from pydantic import ValidationError

from src.api.text_embed import MAX_TEXTS, TextEmbedder, TextEmbedRequest, mean_pool, with_role


def test_role_goes_in_front_and_whitespace_is_squeezed():
    assert with_role("passage", "A  ghost\n story ") == "passage: A ghost story"


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 5.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert mean_pool(hidden, mask).tolist() == [[2.0, 3.0]]


def test_request_is_bounded():
    with pytest.raises(ValidationError):
        TextEmbedRequest(texts=[])
    with pytest.raises(ValidationError):
        TextEmbedRequest(texts=[{"id": str(i), "text": "x"} for i in range(MAX_TEXTS + 1)])
    with pytest.raises(ValidationError):
        TextEmbedRequest(texts=[{"id": "a", "text": ""}])
    with pytest.raises(ValidationError):
        TextEmbedRequest(texts=[{"id": "a", "text": "x"}], role="other")
    assert TextEmbedRequest(texts=[{"id": "a", "text": "x"}]).role == "passage"


def test_prebaked_snapshot_is_preferred(tmp_path):
    embedder = TextEmbedder(tmp_path)
    assert embedder.model_source() == "intfloat/multilingual-e5-small"
    snapshot = tmp_path / "multilingual-e5-small"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    assert embedder.model_source() == str(snapshot)
