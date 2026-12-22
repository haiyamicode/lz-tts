"""``separate-audio`` runs BS-RoFormer a block at a time and crossfades the seams: an hour fits in memory."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

import separation


class _Linear:
    """Stands in for BS-RoFormer: the vocal is a fixed share of the mix, so any seam error shows."""

    def __init__(self):
        self.blocks: list[int] = []

    def split_array(self, mix, on_progress=None):
        self.blocks.append(mix.shape[1])
        if on_progress:
            on_progress(1, 1)
        return mix * 0.25, mix * 0.75


def test_blocks_join_without_seams(tmp_path):
    rate = separation.SAMPLE_RATE
    rng = np.random.default_rng(0)
    mix = (0.3 * rng.standard_normal((int(rate * 7.3), 2))).astype(np.float32)
    sf.write(str(tmp_path / "in.wav"), mix, rate, subtype="PCM_16")
    mix = sf.read(str(tmp_path / "in.wav"), dtype="float32")[0]
    fake = _Linear()
    seen: list[tuple[int, int]] = []
    seconds = separation.separate_file(
        fake, tmp_path / "in.wav", tmp_path / "speech.flac", tmp_path / "back.flac",
        lambda done, total: seen.append((done, total)), block_seconds=2.0, overlap_seconds=0.5,
    )
    assert seconds == pytest.approx(7.3, abs=1e-3)
    assert len(fake.blocks) == 4 and max(fake.blocks) == int(2.5 * rate)
    speech, speech_rate = sf.read(str(tmp_path / "speech.flac"), dtype="float32")
    back, _ = sf.read(str(tmp_path / "back.flac"), dtype="float32")
    assert speech_rate == rate and speech.shape == mix.shape == back.shape
    # 16-bit FLAC: within a couple of LSBs of the exact share everywhere, seams included.
    assert np.abs(speech - 0.25 * mix).max() < 1e-4
    assert np.abs(back - 0.75 * mix).max() < 1e-4
    done = [d for d, _ in seen]
    assert done == sorted(done) and seen[-1] == (len(mix), len(mix))


def test_no_audio_is_a_request_error(tmp_path):
    (tmp_path / "x.txt").write_text("not media")
    with pytest.raises(ValueError):
        separation.decode_stereo(tmp_path / "x.txt", tmp_path / "out.wav")
