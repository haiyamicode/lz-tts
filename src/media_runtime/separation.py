"""BS-RoFormer vocal separation for the reference path.

Splits a generated song into the lead vocal (which Seed-VC converts) and the
accompaniment (mix minus vocal, so backing vocals and instruments are kept).
Vendored model code lives in vendor/yingmusic/separation; the checkpoint and
config are data/yingmusic-svc/bs_roformer.ckpt and config_bd_roformer.yaml.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import librosa
import numpy as np
import torch

from paths import VENDOR_SEPARATION_DIR, YINGMUSIC_DIR

SAMPLE_RATE = 44100

# The vendored code imports its own top-level ``utils`` and ``models``, names ComfyUI (loaded in this process for H3)
# also owns. Each side gets its own modules in sys.modules while it runs.
_VENDOR_PACKAGES = ("utils", "models")
_vendor_modules: dict = {}


def _owned(name: str) -> bool:
    return any(name == root or name.startswith(root + ".") for root in _VENDOR_PACKAGES)


@contextlib.contextmanager
def _vendor_imports():
    others = {name: sys.modules.pop(name) for name in list(sys.modules) if _owned(name)}
    sys.modules.update(_vendor_modules)
    sys.path.insert(0, str(VENDOR_SEPARATION_DIR))
    try:
        yield
    finally:
        sys.path.remove(str(VENDOR_SEPARATION_DIR))
        _vendor_modules.update({name: sys.modules.pop(name) for name in list(sys.modules) if _owned(name)})
        sys.modules.update(others)


class VocalSeparator:
    def __init__(self, model_dir: Path = YINGMUSIC_DIR, device: str = "cuda:0"):
        self.model_dir = Path(model_dir)
        self.device = device
        self._model = None
        self._config = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        with _vendor_imports():
            self._load()

    def _load(self) -> None:
        from utils.model_utils import load_start_checkpoint
        from utils.settings import get_model_from_config

        model, config = get_model_from_config("bs_roformer", str(self.model_dir / "config_bd_roformer.yaml"))
        checkpoint_path = str(self.model_dir / "bs_roformer.ckpt")
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        load_start_checkpoint(
            argparse.Namespace(start_check_point=checkpoint_path, model_type="bs_roformer", lora_checkpoint=None),
            model,
            checkpoint,
            type_="inference",
        )
        self._model = model.to(self.device).eval()
        self._config = config

    def unload(self) -> None:
        self._model = None
        self._config = None

    def split(
        self, audio_path: str | Path, on_progress: Callable[[int, int], None] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (vocal, accompaniment), both float32 (2, samples) at 44.1 kHz.
        ``on_progress(samples, total)`` is told how much of the mix is through the model."""
        self.load()
        with _vendor_imports():
            return self._split(audio_path, on_progress)

    def _split(
        self, audio_path: str | Path, on_progress: Callable[[int, int], None] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        mix, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=False)
        return self._split_array(mix, on_progress)

    def split_array(
        self, mix: np.ndarray, on_progress: Callable[[int, int], None] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """``split`` of a mix already in memory: float32 (2, samples) or (samples,) at 44.1 kHz."""
        self.load()
        with _vendor_imports():
            return self._split_array(np.asarray(mix, dtype=np.float32), on_progress)

    def _split_array(
        self, mix: np.ndarray, on_progress: Callable[[int, int], None] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        from utils.audio_utils import denormalize_audio, normalize_audio
        from utils.model_utils import demix

        config = self._config
        if mix.ndim == 1:
            mix = np.stack([mix, mix])
        mix_orig = mix.copy()

        normalized = bool(config.inference.get("normalize", False)) is True
        if normalized:
            mix, norm_params = normalize_audio(mix)

        with self._lock, torch.no_grad():
            stems = demix(config, self._model, mix, torch.device(self.device), model_type="bs_roformer", pbar=False,
                          on_progress=on_progress)
        vocal = stems["vocals"]
        if normalized:
            vocal = denormalize_audio(vocal, norm_params)
        vocal = np.asarray(vocal, dtype=np.float32)
        accompaniment = (mix_orig - vocal).astype(np.float32)
        return vocal, accompaniment


#: A long recording is separated a block at a time, so memory stays flat however long it is: the
#: model's own overlap-add works inside a block, and neighbouring blocks overlap by
#: ``SEPARATE_OVERLAP_SECONDS``, crossfaded, so a block boundary is never heard.
SEPARATE_BLOCK_SECONDS = 300.0
SEPARATE_OVERLAP_SECONDS = 4.0


def decode_stereo(input_path: str | Path, wav_path: str | Path) -> int:
    """Any file ffmpeg reads (a song, a video's soundtrack) as 16-bit stereo WAV at 44.1 kHz;
    returns its length in samples. Raises ValueError when there is no audio to read."""
    import subprocess

    import soundfile as sf

    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(input_path), "-vn", "-ac", "2",
         "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", str(wav_path)],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"the input has no audio ffmpeg can read: {proc.stderr.decode(errors='replace')[-300:]}")
    frames = sf.info(str(wav_path)).frames
    if frames <= 0:
        raise ValueError("the input's audio is empty")
    return frames


def separate_file(
    separator: VocalSeparator,
    wav_path: str | Path,
    speech_path: str | Path,
    background_path: str | Path,
    on_progress: Callable[[int, int], None] | None = None,
    block_seconds: float = SEPARATE_BLOCK_SECONDS,
    overlap_seconds: float = SEPARATE_OVERLAP_SECONDS,
) -> float:
    """Splits ``wav_path`` (from :func:`decode_stereo`) into its speech/vocals and everything else
    (music, effects: the mix minus the vocal), each written as 16-bit stereo FLAC at 44.1 kHz.
    ``on_progress(samples, total)``. Returns the length in seconds."""
    import soundfile as sf

    info = sf.info(str(wav_path))
    total = info.frames
    block = int(block_seconds * SAMPLE_RATE)
    overlap = int(overlap_seconds * SAMPLE_RATE)
    fade_in = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[None, :]
    tail_vocal = tail_back = None  # the previous block's overlapping end, to crossfade
    with sf.SoundFile(str(wav_path)) as source, \
            sf.SoundFile(str(speech_path), "w", SAMPLE_RATE, 2, subtype="PCM_16", format="FLAC") as speech, \
            sf.SoundFile(str(background_path), "w", SAMPLE_RATE, 2, subtype="PCM_16", format="FLAC") as background:
        start = 0
        while start < total:
            end = min(total, start + block + overlap)
            source.seek(start)
            mix = source.read(end - start, dtype="float32", always_2d=True).T  # (2, n)
            done_before = start

            def progress(done: int, _total: int, base: int = done_before, span: int = end - start) -> None:
                if on_progress and _total:
                    on_progress(base + int(span * done / _total), total)

            vocal, back = separator.split_array(mix, progress)
            if tail_vocal is not None:
                n = tail_vocal.shape[1]
                vocal[:, :n] = tail_vocal * (1.0 - fade_in[:, :n]) + vocal[:, :n] * fade_in[:, :n]
                back[:, :n] = tail_back * (1.0 - fade_in[:, :n]) + back[:, :n] * fade_in[:, :n]
            last = end >= total
            keep = vocal.shape[1] if last else vocal.shape[1] - overlap
            speech.write(np.clip(vocal[:, :keep].T, -1.0, 1.0))
            background.write(np.clip(back[:, :keep].T, -1.0, 1.0))
            if last:
                break
            tail_vocal, tail_back = vocal[:, keep:].copy(), back[:, keep:].copy()
            start += keep
    if on_progress:
        on_progress(total, total)
    return total / SAMPLE_RATE
