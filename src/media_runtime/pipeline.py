"""generate-music: YuE2 song, then YingMusic-SVC when there is a clone reference.

Without a reference the song is the YuE2 render, untouched.
Instrumental: YuE2 renders the song from section tags alone, and BS-RoFormer's
accompaniment (the mix less any vocal that slipped in) is the result.
With a reference: YuE2 renders the song, BS-RoFormer splits the lead vocal
from the rest, YingMusic-SVC re-voices the vocal toward the reference, and the
converted vocal is mixed back over the accompaniment. A staged job does that in two
steps, each a task of its own so other jobs take turns between them: the song
(no reference), then ``revoice`` on the song it rendered.
"""

from __future__ import annotations

import gc
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

import cancel
import progress
from separation import SAMPLE_RATE, VocalSeparator
from song import SongRequest, YuE2Song
from voice_convert import YingMusicConverter

PEAK_CEILING = 0.98


@dataclass
class RenderResult:
    path: Path
    seed: int | None  # None for a revoice, which renders no song of its own
    mode: str  # "prompt" (YuE2 only), "clone" (YuE2 + YingMusic-SVC) or "instrumental" (YuE2 + BS-RoFormer)


def mix_over_accompaniment(vocal_path: Path, accompaniment: np.ndarray, out_path: Path) -> Path:
    """Sum a mono vocal onto a (2, samples) accompaniment at 44.1 kHz and write 16-bit WAV."""
    vocal, sr = sf.read(str(vocal_path), dtype="float32", always_2d=False)
    if vocal.ndim == 2:
        vocal = vocal.mean(axis=1)
    if sr != SAMPLE_RATE:
        vocal = librosa.resample(vocal, orig_sr=sr, target_sr=SAMPLE_RATE)

    backing = np.asarray(accompaniment, dtype=np.float32).T  # (samples, 2)
    n = backing.shape[0]
    vocal = vocal[:n]
    if vocal.shape[0] < n:
        vocal = np.pad(vocal, (0, n - vocal.shape[0]))

    mixed = backing + vocal[:, None]
    peak = float(np.abs(mixed).max()) if mixed.size else 0.0
    if peak > PEAK_CEILING:
        mixed *= PEAK_CEILING / peak

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mixed, SAMPLE_RATE, subtype="PCM_16")
    return out_path


def write_accompaniment(accompaniment: np.ndarray, out_path: Path) -> Path:
    """Write a (2, samples) 44.1 kHz accompaniment as 16-bit WAV, peak-limited like a mix."""
    backing = np.asarray(accompaniment, dtype=np.float32).T  # (samples, 2)
    peak = float(np.abs(backing).max()) if backing.size else 0.0
    if peak > PEAK_CEILING:
        backing *= PEAK_CEILING / peak
    sf.write(str(out_path), backing, SAMPLE_RATE, subtype="PCM_16")
    return out_path


class MusicPipeline:
    """One model group on the GPU at a time: YuE2 ("song"), BS-RoFormer + YingMusic-SVC ("voice"),
    or BS-RoFormer alone ("split", for an instrumental).

    YuE2 peaks near 11 GB and the voice models take ~8 GB; one group at a time keeps the
    runtime inside a single smaller GPU. A clone job loads YuE2, renders, unloads it, then loads
    the two voice models. A model group stays resident until the other one is needed.
    """

    def __init__(self, device: str = "cuda:0", fp16: bool = True):
        self.song = YuE2Song(device=device)
        self.separator = VocalSeparator(device=device)
        self.converter = YingMusicConverter(device=device, fp16=fp16)
        self._resident: str | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load YuE2 so /health reports ok only when it can generate (the voice models load on first clone)."""
        with self._lock:
            self._activate("song")

    def release(self) -> None:
        """Unload whichever group is resident, so another runtime (H3) can have the GPU."""
        with self._lock:
            self._activate(None)

    def _activate(self, group: str | None) -> None:
        if self._resident == group:
            return
        if self._resident == "song":
            self.song.unload()
        elif self._resident in ("voice", "split"):
            self.separator.unload()
            self.converter.unload()
        self._resident = None
        gc.collect()
        torch.cuda.empty_cache()
        if group is None:
            return
        started = time.monotonic()
        if group == "song":
            self.song.load()
        else:
            self.separator.load()
            if group == "voice":
                self.converter.load()
        self._resident = group
        print(f"[timing] load {group}: {time.monotonic() - started:.1f}s", flush=True)

    def render(
        self,
        request: SongRequest,
        output_dir: Path,
        reference_path: Path | None = None,
        instrumental: bool = False,
    ) -> RenderResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with self._lock, tempfile.TemporaryDirectory(prefix="music-", dir=output_dir) as work_dir:
            work = Path(work_dir)
            progress.report("preparing")
            self._activate("song")
            started = time.monotonic()
            # YuE2 writes the whole song in one pass, so the stages are the progress there is.
            progress.report("rendering")
            song_path, seed = self.song.generate(request, work / "song.wav")
            print(f"[timing] yue2 generate: {time.monotonic() - started:.1f}s", flush=True)
            progress.report("finishing")
            cancel.check()
            if instrumental:
                self._activate("split")
                started = time.monotonic()
                _, accompaniment = self.separator.split(song_path)
                print(f"[timing] separate: {time.monotonic() - started:.1f}s", flush=True)
                final = write_accompaniment(accompaniment, output_dir / f"song-{seed}.wav")
                return RenderResult(path=final, seed=seed, mode="instrumental")
            final = output_dir / f"song-{seed}.wav"
            if reference_path is None:
                shutil.move(str(song_path), final)
                return RenderResult(path=final, seed=seed, mode="prompt")
            self._revoice(song_path, reference_path, work, final)
            return RenderResult(path=final, seed=seed, mode="clone")

    def revoice(self, song_path: Path, reference_path: Path, output_dir: Path) -> RenderResult:
        """A song already rendered (a staged job's first step), its lead vocal re-voiced toward the reference."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with self._lock, tempfile.TemporaryDirectory(prefix="revoice-", dir=output_dir) as work_dir:
            progress.report("preparing")
            self._activate("voice")
            progress.report("rendering")
            final = self._revoice(Path(song_path), reference_path, Path(work_dir), output_dir / "song.wav")
            progress.report("finishing")
            return RenderResult(path=final, seed=None, mode="clone")

    def _revoice(self, song_path: Path, reference_path: Path, work: Path, final: Path) -> Path:
        """BS-RoFormer splits the lead vocal off, YingMusic-SVC converts it, and it goes back over the rest."""
        self._activate("voice")
        started = time.monotonic()
        vocal, accompaniment = self.separator.split(song_path)
        print(f"[timing] separate: {time.monotonic() - started:.1f}s", flush=True)
        cancel.check()
        started = time.monotonic()
        vocal_path = work / "vocal.wav"
        sf.write(str(vocal_path), vocal.T, SAMPLE_RATE, subtype="FLOAT")
        converted = self.converter.convert(vocal_path, reference_path, work / "converted.wav")
        print(f"[timing] convert: {time.monotonic() - started:.1f}s", flush=True)
        return mix_over_accompaniment(converted, accompaniment, final)
