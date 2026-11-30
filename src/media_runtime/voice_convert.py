"""YingMusic-SVC: convert a sung vocal toward the voice in a reference clip.

The model code is vendored under vendor/yingmusic/svc (``my_inference``,
``mm4``, ``hf_utils``, ``modules``). Its CLI and the Remix accompaniment step
are removed; this module calls ``load_models_api`` and ``run_inference``
directly. Weights (``YingMusic-SVC-full.pt``, ``YingMusic-SVC.yml``) and the
offline Hugging Face cache (RMVPE, CAMPPlus, BigVGAN, Whisper) live in
data/yingmusic-svc.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from paths import VENDOR_SVC_DIR, YINGMUSIC_DIR

#: How much of the source vocal comes back where it sounds but has no pitch (consonants, breath),
#: which the converter blurs: on a Tsumugi A/B (2026-11-30) 0.8 took Whisper's lyric errors from
#: three to two, and 1.0, the source alone there, was no better.
PROTECT = 0.8
#: Quieter than this a frame is silence, left to the converter.
PROTECT_FLOOR_DB = -45.0
#: The frames the source's pitch is read in: RMVPE gives one a hop of 10 ms.
FRAMES_PER_SECOND = 100


def protect_unvoiced(converted: np.ndarray, source: np.ndarray, f0: np.ndarray, sample_rate: int, strength: float = PROTECT) -> np.ndarray:
    """``converted`` with ``source`` blended back in by ``strength`` on its unvoiced frames that sound.

    Both are mono at ``sample_rate`` and in time with each other; ``f0`` is the source's pitch, a value
    a frame, 0 where it has none. The blend ramps in and out over a few frames, so it never clicks."""
    n = min(len(converted), len(source))
    converted, source = converted[:n], source[:n]
    hop = sample_rate // FRAMES_PER_SECOND
    frames = -(-n // hop)
    rms = np.sqrt((np.pad(source, (0, frames * hop - n)).reshape(frames, hop) ** 2).mean(axis=1))
    f0 = np.pad(np.asarray(f0, dtype=np.float32), (0, max(0, frames - len(f0))))[:frames]
    unvoiced = ((f0 <= 1) & (rms > 10 ** (PROTECT_FLOOR_DB / 20))).astype(np.float32)
    ramp = np.hanning(7)
    weight = np.repeat(np.convolve(unvoiced, ramp / ramp.sum(), mode="same"), hop)[:n] * strength
    return ((1 - weight) * converted + weight * source).astype(np.float32)


class YingMusicConverter:
    """YingMusic-SVC loaded once; ``convert`` is serialized by a lock."""

    def __init__(
        self,
        model_dir: Path = YINGMUSIC_DIR,
        device: str = "cuda:0",
        fp16: bool = True,
        diffusion_steps: int = 100,
    ):
        self.model_dir = Path(model_dir)
        self.device = device
        self.fp16 = fp16
        self.diffusion_steps = diffusion_steps
        self._bundle = None
        self._mi = None
        self._lock = threading.Lock()

    def _args(self, **extra) -> argparse.Namespace:
        args = argparse.Namespace(
            checkpoint=str(self.model_dir / "YingMusic-SVC-full.pt"),
            config=str(self.model_dir / "YingMusic-SVC.yml"),
            cuda=self.device.split(":", 1)[-1] if ":" in self.device else 0,
            fp16=self.fp16,
            diffusion_steps=self.diffusion_steps,
            length_adjust=1.0,
            # How hard the reference's timbre is pushed. On a Tsumugi A/B (2026-11-30) 1.0 came closest
            # to her (CAM++ 0.83 against 0.80 at the vendor's 0.7) with no more lyric errors; 0.4 had more.
            inference_cfg_rate=1.0,
            f0_condition=True,
            semi_tone_shift=None,
        )
        for key, value in extra.items():
            setattr(args, key, value)
        return args

    def load(self) -> None:
        if self._bundle is not None:
            return
        if str(VENDOR_SVC_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_SVC_DIR))
        import my_inference

        args = self._args()
        self._bundle = my_inference.load_models_api(args, device=torch.device(self.device))
        self._mi = my_inference

    def unload(self) -> None:
        self._bundle = None
        self._mi = None

    def convert(
        self,
        source_path: str | Path,
        reference_path: str | Path,
        out_path: str | Path,
        on_progress: Callable[[float, int], None] | None = None,
    ) -> Path:
        """Re-voice the vocal at ``source_path`` with the timbre of ``reference_path``; writes ``out_path`` (WAV, 44.1 kHz mono).
        ``on_progress(frames, total)`` is told how much of the vocal is converted, from 0 once its conditioning is ready."""
        self.load()
        out_path = Path(out_path)
        with self._lock, tempfile.TemporaryDirectory(prefix="ymsvc-") as scratch:
            args = self._args(
                source=str(source_path),
                target=str(reference_path),
                output=scratch,
                expname="vc",
                uuid=uuid.uuid4().hex,
            )
            produced = self._mi.run_inference(args, self._bundle, device=torch.device(self.device), on_progress=on_progress)
            converted, sample_rate = sf.read(produced, dtype="float32")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), self._protect(converted, sample_rate, source_path), sample_rate, subtype="FLOAT")
        return out_path

    def _protect(self, converted: np.ndarray, sample_rate: int, source_path: str | Path) -> np.ndarray:
        """The converted vocal with the source's consonants laid back in (protect_unvoiced)."""
        source, source_rate = sf.read(str(source_path), dtype="float32", always_2d=True)
        source = source.mean(axis=1)
        if source_rate != sample_rate:
            source = torchaudio.functional.resample(torch.from_numpy(source), source_rate, sample_rate).numpy()
        f0_fn = self._bundle[2]
        wave_16k = torchaudio.functional.resample(torch.from_numpy(source), sample_rate, 16000)
        f0 = np.asarray(f0_fn(wave_16k.to(self.device), thred=0.03))
        return protect_unvoiced(converted, source, f0, sample_rate)
