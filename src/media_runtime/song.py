"""YuE2-3B: style + lyrics to a full song with vocals, prompt only.

The song length is not a request parameter: YuE2 plans the structure (intro,
verse, chorus...) from the lyrics sections and writes as much as they need.
YuE2 runs bf16 on Ampere or newer.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch

import cancel
import progress
from paths import YUE2_DIR

MIN_COMPUTE_CAPABILITY = (8, 0)


@dataclass
class SongRequest:
    style: str
    lyrics: str
    cot: str = "full"  # "full" plans melody and chords, "melody" melody only, "off" no plan
    cfg_scale: float | None = None
    seed: int | None = None
    abc: str | None = None  # your own ABC melody score (needs cot "melody" or "full"); skips the planning pass
    ode_steps: int | None = None  # flow-matching steps of the audio stage (model default 32)
    # Sampling overrides for the planning pass and the song-token pass: any of temperature, top_p,
    # top_k, repetition_penalty, penalty_window, min_tokens, max_tokens (about 25 song tokens per second).
    abc_sampling: dict | None = None
    semantic_sampling: dict | None = None


# What YuE2's stages take on the 3090 that renders songs (2026-11-30: a 46 s Japanese song and a
# 186 s English one), so a song's progress moves with its time (progress.Timeline). The two token
# passes are counted against what they should come to: the score at 21 tokens a bar, the song at
# 25 tokens a second of it; the ODE steps and the decoder's tiles count themselves.
#: Its weights onto the GPU, from disk after a swap or from the CPU after the last song's decode (7 s, 4 s).
MODEL_LOAD_SECONDS = 6.0
#: The audio decoder onto the GPU, for every song (6.4 s, 5.6 s).
DECODER_LOAD_SECONDS = 6.0
SCORE_TOKENS_PER_BAR = 21
SCORE_TOKENS_PER_SECOND = 105
SCORE_FIRST_TOKEN_SECONDS = 0.8
SONG_TOKENS_PER_AUDIO_SECOND = 25
SONG_TOKENS_PER_SECOND = 103
#: Until the score is planned, how long a song is from its lyrics: bars a sung line takes (24 bars for
#: 8 lines, 94 for 20 with an intro, interludes and an outro), at 4/4 and 120 bpm.
BARS_PER_LYRIC_LINE = 3.8
SECONDS_PER_BAR = 2.0

# YuE2's own stages, as its pipeline names them (yue2-infer 0.1.5); a stage is one phase of a song's timeline.
LOADING_MODEL = "Loading model"
PLANNING = "Planning score"
SINGING = "Generating song"
SYNTHESIZING = "Synthesizing audio"
LOADING_DECODER = "Loading audio decoder"
DECODING = "Decoding audio"
#: Stages with nothing to count, moved by their clock.
TIMED_STAGES = frozenset({LOADING_MODEL, LOADING_DECODER})


def score_bars_seconds(abc: str) -> tuple[int, float] | None:
    """The bars of a planned ABC score (its longest voice; ``Z4`` rests four) and how long they last
    at its meter (``M:``) and tempo (``Q:``); None when it names neither."""
    meter = re.search(r"^M:\s*(\d+)/(\d+)", abc, re.M)
    tempo = re.search(r"^Q:\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+)", abc, re.M)
    if not meter or not tempo:
        return None
    bars: dict[str, int] = {}
    voice = ""
    for line in abc.splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if re.match(r"^[A-Za-z]:", line):
            if line.startswith("V:"):
                voice = line[2:].split()[0] if line[2:].split() else ""
            continue
        for measure in line.split("|"):
            measure = measure.strip(" :[]")
            if not measure:
                continue
            rest = re.fullmatch(r"Z(\d*)", measure)
            bars[voice] = bars.get(voice, 0) + (int(rest.group(1) or 1) if rest else 1)
    if not bars:
        return None
    count = max(bars.values())
    beat = int(tempo.group(1) or 1) / int(tempo.group(2) or 4)
    whole_notes_per_minute = int(tempo.group(3)) * beat
    bar = int(meter.group(1)) / int(meter.group(2))
    return count, count * bar / whole_notes_per_minute * 60.0 if whole_notes_per_minute else None


def lyric_lines(lyrics: str) -> int:
    """The sung lines of ``lyrics``: not blank, not a ``[section]`` tag."""
    return sum(1 for line in lyrics.splitlines() if line.strip() and not line.strip().startswith("["))


def song_stage_seconds(song_seconds: float) -> dict[str, float]:
    """What the stages after the score should take, for a song this long."""
    return {
        SINGING: song_seconds * SONG_TOKENS_PER_AUDIO_SECOND / SONG_TOKENS_PER_SECOND,
        # Its attention grows with the song: 5.5 s for 46 s, 31 s for 186 s.
        SYNTHESIZING: 0.106 * song_seconds + 0.000332 * song_seconds**2,
        LOADING_DECODER: DECODER_LOAD_SECONDS,
        DECODING: 0.3 + 0.009 * song_seconds,
    }


class _StageCount:
    """One of YuE2's stages, standing in for its progress stage (it takes the same calls): what it
    counts moves the timeline phase it is. A stage with no total of its own (a token pass) is counted
    against the tokens it is expected to come to, holding short of its end until it is over."""

    def __init__(self, timeline: progress.Timeline, name: str, total: int | None, expected: float | None):
        self.timeline, self.name, self.total, self.expected = timeline, name, total, expected
        self.completed = 0

    def update(self, completed, total=None):
        self.completed = completed
        if total is not None:
            self.total = total
        if self.total:
            self.timeline.advance(self.name, completed / self.total)
        elif self.expected:
            self.timeline.advance(self.name, min(progress.TIMED_HOLD, completed / self.expected))

    def advance(self, count=1):
        self.update(self.completed + count)

    def set_total(self, total):
        self.total = total

    def token(self, phase, token):
        self.advance()

    def finish(self, status="completed"):
        pass


def _reporting_pipeline():
    """YuE2's pipeline with its stages moving the job's timeline. Its stage reports all go through
    ``_status`` (yue2-infer 0.1.5, pinned), which otherwise writes them to stderr."""
    from yue2 import YuE2Pipeline

    class ReportingPipeline(YuE2Pipeline):
        timeline: progress.Timeline | None = None
        expected_tokens: dict[str, float] = {}

        @contextlib.contextmanager
        def _status(self, label, *, total=None, unit=None):
            timeline = self.timeline
            if timeline is None:
                yield _StageCount(progress.Timeline([]), label, total, None)
                return
            with timeline.phase(label, timed=label in TIMED_STAGES):
                yield _StageCount(timeline, label, total, self.expected_tokens.get(label))

    return ReportingPipeline


class YuE2Song:
    def __init__(self, model_dir: Path = YUE2_DIR, device: str = "cuda:0"):
        self.model_dir = Path(model_dir)
        self.device = device
        self._pipe = None
        self._base_config = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        capability = torch.cuda.get_device_capability(torch.device(self.device))
        if capability < MIN_COMPUTE_CAPABILITY:
            raise RuntimeError(
                f"YuE2 needs bf16 (compute capability >= {MIN_COMPUTE_CAPABILITY[0]}.{MIN_COMPUTE_CAPABILITY[1]}); "
                f"{self.device} is {capability[0]}.{capability[1]}"
            )
        self._pipe = _reporting_pipeline().from_pretrained(
            "m-a-p/YuE2-3B",
            device=self.device,
            cache_dir=str(self.model_dir / "hf_cache"),
            local_files_only=True,
            # Its stages report to the timeline (_status); only loading itself still writes a line to stderr.
            progress=True,
        )
        self._base_config = self._pipe.generation_config

    def unload(self) -> None:
        pipe, self._pipe = self._pipe, None
        if pipe is not None:
            pipe.close()
        del pipe
        gc.collect()

    @staticmethod
    def estimate(request: SongRequest) -> tuple[float, float]:
        """The bars and seconds ``request``'s song should come to, before its score is planned:
        from the score it brings, or guessed from its lyrics."""
        given = score_bars_seconds(request.abc) if request.abc else None
        if given and given[1]:
            return given
        bars = max(1.0, lyric_lines(request.lyrics) * BARS_PER_LYRIC_LINE)
        return bars, bars * SECONDS_PER_BAR

    @staticmethod
    def phases(request: SongRequest) -> list[tuple[str, float]]:
        """YuE2's stages for ``request`` and what each should take, for a song of :meth:`estimate`'s length."""
        bars, seconds = YuE2Song.estimate(request)
        planning = 0.0 if request.cot == "off" or request.abc else (
            SCORE_FIRST_TOKEN_SECONDS + bars * SCORE_TOKENS_PER_BAR / SCORE_TOKENS_PER_SECOND
        )
        return [(LOADING_MODEL, MODEL_LOAD_SECONDS), (PLANNING, planning), *song_stage_seconds(seconds).items()]

    def generate(
        self,
        request: SongRequest,
        out_path: str | Path,
        timeline: progress.Timeline | None = None,
        after: Callable[[float], dict[str, float]] | None = None,
    ) -> tuple[Path, int]:
        """Render the song to ``out_path`` (48 kHz WAV). Returns (path, seed used).
        ``timeline`` has :meth:`phases`, which its stages move as they go; once the score says how
        long the song is, they and the phases ``after`` lays out for a song that long are expected anew."""
        self.load()
        seed = request.seed if request.seed is not None else random.randrange(2**31 - 1)
        pipe = self._pipe
        base = self._base_config
        pipe.generation_config = (
            base if request.ode_steps is None else dataclasses.replace(base, ode_steps=request.ode_steps)
        )
        phases = dict(self.phases(request))
        pipe.timeline = timeline
        pipe.expected_tokens = {
            PLANNING: (phases[PLANNING] - SCORE_FIRST_TOKEN_SECONDS) * SCORE_TOKENS_PER_SECOND,
            SINGING: phases[SINGING] * SONG_TOKENS_PER_SECOND,
        }
        # Checked on every token and ODE step; YuE2 raises InterruptedError.
        cancelled = cancel.is_cancelled
        try:
            plan = pipe.plan(
                style=request.style,
                lyrics=request.lyrics,
                cot=request.cot,
                cfg_scale=request.cfg_scale,
                seed=seed,
                abc=request.abc,
                abc_sampling=request.abc_sampling,
                cancelled=cancelled,
            )
            # The planned score says how long the song will be; the rest is laid out again by it.
            planned = score_bars_seconds(plan.abc) if plan.abc else None
            if planned and planned[1]:
                pipe.expected_tokens[SINGING] = planned[1] * SONG_TOKENS_PER_AUDIO_SECOND
                if timeline is not None:
                    timeline.expect({**song_stage_seconds(planned[1]), **(after(planned[1]) if after else {})})
            semantic = pipe.generate_semantic(plan, sampling=request.semantic_sampling, cancelled=cancelled)
            latents = pipe.synthesize(semantic, cancelled=cancelled)
            if cancelled():
                raise InterruptedError("Cancelled before VAE")
            audio = pipe.decode(latents)
        finally:
            pipe.timeline = None
        out_path = Path(out_path)
        sf.write(str(out_path), audio, 48000, subtype="PCM_16")
        return out_path, seed
