"""Seed-VC singing (uvit-whisper-base f0 44k): convert a sung vocal toward the voice in a reference clip.

The weights are Seed-VC's singing checkpoint (``DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth``
with its config), run on YingMusic-SVC's code, a Seed-VC fork vendored under vendor/yingmusic/svc
(``my_inference``, ``mm4``, ``hf_utils``, ``modules``). It loads them unchanged: the checkpoint layers it has no
place for are ones Seed-VC never runs at inference either, and its additions (style residual, timbre shifter) stay
off without their config keys. Its CLI and the Remix accompaniment step are removed; this module calls
``load_models_api`` and ``run_inference`` directly. The weights and the offline Hugging Face cache (RMVPE,
CAMPPlus, BigVGAN, Whisper) live in data/yingmusic-svc.

Seed-VC replaced YingMusic-SVC's own checkpoint on 2026-12-06: on three production songs (Snoop Dogg, Miku,
Taylor Swift voices) it came about as close to the voice in half the GPU time (50 steps against 100),
closer on Miku and Taylor and further on Snoop. The YingMusic-era consonant blend (0.8 of the source vocal laid
back where it sounds without pitch) went with it: on Seed-VC it pulled every song back toward YuE2's singer
(ECAPA -0.04 Miku, -0.035 Taylor, -0.01 Snoop) for lyric errors that moved both ways.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

import soundfile as sf
import torch

from paths import VENDOR_SVC_DIR, YINGMUSIC_DIR

#: Seed-VC's singing checkpoint and its config, in data/yingmusic-svc.
CHECKPOINT = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
CONFIG = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"


class SeedVcConverter:
    """Seed-VC singing loaded once; ``convert`` is serialized by a lock."""

    def __init__(
        self,
        model_dir: Path = YINGMUSIC_DIR,
        device: str = "cuda:0",
        fp16: bool = True,
        diffusion_steps: int = 50,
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
            checkpoint=str(self.model_dir / CHECKPOINT),
            config=str(self.model_dir / CONFIG),
            cuda=self.device.split(":", 1)[-1] if ":" in self.device else 0,
            fp16=self.fp16,
            diffusion_steps=self.diffusion_steps,
            length_adjust=1.0,
            # Seed-VC's singing recipe: 50 steps at CFG 0.7.
            inference_cfg_rate=0.7,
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
        with self._lock, tempfile.TemporaryDirectory(prefix="seedvc-") as scratch:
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
            sf.write(str(out_path), converted, sample_rate, subtype="FLOAT")
        return out_path
