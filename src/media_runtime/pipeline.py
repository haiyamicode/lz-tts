"""generate-music: YuE2 song, then Seed-VC when there is a clone reference.

Without a reference the song is the YuE2 render, untouched.
Instrumental: YuE2 renders the song from section tags alone, and BS-RoFormer's
accompaniment (the mix less any vocal that slipped in) is the result.
With a reference: YuE2 renders the song, BS-RoFormer splits the lead vocal
from the rest, Seed-VC re-voices the vocal toward the reference, and the
converted vocal is mixed back over the accompaniment. A staged job does that in two
steps, each a task of its own so other jobs take turns between them: the song
(no reference), then ``revoice`` on the song it rendered.
"""

from __future__ import annotations

import contextlib
import functools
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
from voice_convert import SeedVcConverter

PEAK_CEILING = 0.98

# What the steps around YuE2 take on the 3090 that renders songs (2026-11-30, a 46 s and a 183 s
# song), so a job's progress moves with its time (progress.Timeline); YuE2's own are in song.py.
#: A model group onto the GPU, the one before it off (the workers' logs: song 20-33 s, voice 21.5 s, split 5-6 s).
GROUP_LOAD_SECONDS = {"song": 23.0, "voice": 21.5, "split": 6.0}
SPLITTING = "split"
CONVERTING = "convert"
MIXING = "mix"


#: Seed-VC converts in 30 s windows that each start with the reference (its first 25 s at most), so a
#: longer reference leaves less of every window for the vocal and the same song takes more windows.
WINDOW_SECONDS = 30.0
REFERENCE_SECONDS = 25.0


def revoice_seconds(song_seconds: float, reference_seconds: float = REFERENCE_SECONDS) -> dict[str, float]:
    """What re-voicing a song this long toward a reference this long should take, step by step."""
    window = WINDOW_SECONDS - min(reference_seconds, REFERENCE_SECONDS) - 0.2  # 0.2 s of each is the crossfade
    return {
        # BS-RoFormer: the song read in, then 0.09-0.11 s a second of it (5.1 s, 16.9 s).
        SPLITTING: 2.0 + 0.1 * song_seconds,
        # Seed-VC, 50 steps on the 3090: 4 s a window and 0.07 s a second of vocal. A 25 s reference:
        # 39.6 s for a 46 s song, 201.6 s for 225 s; a 10 s one: 12 s, 57 s.
        CONVERTING: 0.07 * song_seconds + 4.0 * song_seconds / window,
        MIXING: 0.1 + 0.003 * song_seconds,
    }


def _reference_seconds(path: Path) -> float:
    """How long the reference is; one soundfile cannot read (the converter's loader can) counts as the longest."""
    try:
        return sf.info(str(path)).duration
    except sf.LibsndfileError:
        return REFERENCE_SECONDS


def _counted(timeline: progress.Timeline, phase: str):
    """A progress callback (done, total) moving ``phase``, where a cancel stops the work too."""

    def report(done: float, total: float) -> None:
        cancel.check()
        if total:
            timeline.advance(phase, done / total)

    return report


@dataclass
class RenderResult:
    path: Path
    seed: int | None  # None for a revoice, which renders no song of its own
    mode: str  # "prompt" (YuE2 only), "clone" (YuE2 + Seed-VC) or "instrumental" (YuE2 + BS-RoFormer)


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
    """One model group on the GPU at a time: YuE2 ("song"), BS-RoFormer + Seed-VC ("voice"),
    or BS-RoFormer alone ("split", for an instrumental).

    YuE2 peaks near 11 GB and the voice models take ~8 GB; one group at a time keeps the
    runtime inside a single smaller GPU. A clone job loads YuE2, renders, unloads it, then loads
    the two voice models. A model group stays resident until the other one is needed.
    """

    def __init__(self, device: str = "cuda:0", fp16: bool = True):
        self.song = YuE2Song(device=device)
        self.separator = VocalSeparator(device=device)
        self.converter = SeedVcConverter(device=device, fp16=fp16)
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

    def _activate(self, group: str | None, timeline: progress.Timeline | None = None) -> None:
        if self._resident == group:
            return
        with timeline.phase(f"load {group}", timed=True) if timeline and group else contextlib.nullcontext():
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

    def _loads(self, group: str) -> list[tuple[str, float]]:
        """The phase of loading ``group``, unless it is resident."""
        return [] if group == self._resident else [(f"load {group}", GROUP_LOAD_SECONDS[group])]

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
            # The steps after the song, laid out for a song as long as it should come to.
            if instrumental:
                then = ("split",)
                after = lambda seconds: {SPLITTING: revoice_seconds(seconds)[SPLITTING]}  # noqa: E731
            elif reference_path is not None:
                then = ("voice",)
                after = functools.partial(revoice_seconds, reference_seconds=_reference_seconds(reference_path))
            else:
                then, after = (), lambda seconds: {}  # noqa: E731
            song_seconds = YuE2Song.estimate(request)[1]
            timeline = progress.Timeline(
                [
                    *self._loads("song"),
                    *YuE2Song.phases(request),
                    # After the song, its group always gives way to the next.
                    *((f"load {group}", GROUP_LOAD_SECONDS[group]) for group in then),
                    *after(song_seconds).items(),
                ]
            )
            self._activate("song", timeline)
            started = time.monotonic()
            song_path, seed = self.song.generate(request, work / "song.wav", timeline=timeline, after=after)
            print(f"[timing] yue2 generate: {time.monotonic() - started:.1f}s", flush=True)
            cancel.check()
            if instrumental:
                self._activate("split", timeline)
                started = time.monotonic()
                with timeline.phase(SPLITTING):
                    _, accompaniment = self.separator.split(song_path, on_progress=_counted(timeline, SPLITTING))
                print(f"[timing] separate: {time.monotonic() - started:.1f}s", flush=True)
                final = write_accompaniment(accompaniment, output_dir / f"song-{seed}.wav")
                timeline.finish()
                return RenderResult(path=final, seed=seed, mode="instrumental")
            final = output_dir / f"song-{seed}.wav"
            if reference_path is None:
                shutil.move(str(song_path), final)
                timeline.finish()
                return RenderResult(path=final, seed=seed, mode="prompt")
            self._revoice(song_path, reference_path, work, final, timeline)
            timeline.finish()
            return RenderResult(path=final, seed=seed, mode="clone")

    def revoice(self, song_path: Path, reference_path: Path, output_dir: Path) -> RenderResult:
        """A song already rendered (a staged job's first step), its lead vocal re-voiced toward the reference."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        song_path = Path(song_path)
        with self._lock, tempfile.TemporaryDirectory(prefix="revoice-", dir=output_dir) as work_dir:
            seconds = sf.info(str(song_path)).duration
            phases = revoice_seconds(seconds, _reference_seconds(reference_path))
            timeline = progress.Timeline([*self._loads("voice"), *phases.items()])
            final = self._revoice(song_path, reference_path, Path(work_dir), output_dir / "song.wav", timeline)
            timeline.finish()
            return RenderResult(path=final, seed=None, mode="clone")

    def _revoice(
        self, song_path: Path, reference_path: Path, work: Path, final: Path, timeline: progress.Timeline
    ) -> Path:
        """BS-RoFormer splits the lead vocal off, Seed-VC converts it, and it goes back over the rest."""
        self._activate("voice", timeline)
        started = time.monotonic()
        with timeline.phase(SPLITTING):
            vocal, accompaniment = self.separator.split(song_path, on_progress=_counted(timeline, SPLITTING))
        print(f"[timing] separate: {time.monotonic() - started:.1f}s", flush=True)
        started = time.monotonic()
        with timeline.phase(CONVERTING):
            vocal_path = work / "vocal.wav"
            sf.write(str(vocal_path), vocal.T, SAMPLE_RATE, subtype="FLOAT")
            converted = self.converter.convert(
                vocal_path, reference_path, work / "converted.wav", on_progress=_counted(timeline, CONVERTING)
            )
        print(f"[timing] convert: {time.monotonic() - started:.1f}s", flush=True)
        with timeline.phase(MIXING, timed=True):
            return mix_over_accompaniment(converted, accompaniment, final)
