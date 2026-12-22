"""The two readings a dub is built on: ``separate-audio`` and ``diarize``.

``separate-audio`` (a media task, on the media runtime's GPU): a recording, audio or video, split into
its speech and everything else (music, effects), so the speech can be replaced and laid back over
the rest. BS-RoFormer, a block at a time (``src/media_runtime/separation.py``).

``diarize`` (CPU, ONNX, in this process): who speaks when, over every second of speech, and for each
speaker the cleanest stretches to clone a voice from. The cleandet coverage diarizer, vendored in
``src/cleandet_lite`` from the cleandet repo (``scripts/vendor_lztts.py`` there).
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, model_validator

_LOGGER = logging.getLogger(__name__)

#: The largest recording either task fetches: an hour of 1080p video is ~2-4 GB.
MAX_DUB_INPUT_BYTES = 6 * 1024 * 1024 * 1024
#: The longest recording diarized, seconds (the decoded audio is held: 4 h = 920 MB at 16 kHz).
MAX_DIARIZE_SECONDS = 4 * 3600
DOWNLOAD_TIMEOUT_SECONDS = 600.0


class SeparateAudioRequest(BaseModel):
    """``separate-audio``: the speech stem goes to the lease's artifact, the background stem to
    ``backgroundArtifactId`` (or ``artifactIds.background``)."""

    model_config = {"extra": "forbid"}

    audio_url: str = Field(min_length=1, description="An audio or video file")


class DiarizeReference(BaseModel):
    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, max_length=200)
    audio_url: str = Field(min_length=1)


class SampleSeconds(BaseModel):
    model_config = {"extra": "forbid"}

    min: float = Field(default=4.0, gt=0, le=60)
    max: float = Field(default=15.0, gt=0, le=120)

    @model_validator(mode="after")
    def _ordered(self) -> "SampleSeconds":
        if self.max < self.min:
            raise ValueError("sample_seconds.max is below min")
        return self


class DiarizeRequest(BaseModel):
    model_config = {"extra": "forbid"}

    audio_url: str = Field(min_length=1, description="Audio or video; best the separated speech stem")
    num_speakers: int | None = Field(default=None, ge=1, le=50)
    min_speakers: int | None = Field(default=None, ge=1, le=50)
    max_speakers: int | None = Field(default=None, ge=1, le=50)
    references: list[DiarizeReference] = Field(default_factory=list, max_length=20)
    exclusive: bool = True
    sample_seconds: SampleSeconds = Field(default_factory=SampleSeconds)
    preset: str = Field(default="balanced", pattern="^(strict|balanced|loose)$")

    @model_validator(mode="after")
    def _counts(self) -> "DiarizeRequest":
        if self.min_speakers and self.max_speakers and self.min_speakers > self.max_speakers:
            raise ValueError("min_speakers is above max_speakers")
        return self


class DiarizeConfig(BaseModel):
    """The ``diarize`` task: the cleandet coverage diarizer on ONNX, in the worker process."""

    enabled: bool = False
    onnx_dir: str = "data/cleandet-onnx"
    #: ORT threads per model (the box's other work keeps the rest).
    threads: int = Field(default=6, ge=1)
    #: ``cpu`` (~7 s per minute of audio at 16 threads), or ``cuda`` (the worker's own GPU, ~1.1 GB peak:
    #: ~2.5 s per minute, VAD stays on CPU).
    device: str = Field(default="cpu", pattern="^(cpu|cuda)$")
    #: Two at once at most: each holds its decoded audio.
    concurrency: int = Field(default=2, ge=1)


class Diarization:
    """The loaded diarizer, shared by every ``diarize`` task of the process."""

    def __init__(self, config: DiarizeConfig, project_root: Path) -> None:
        self.config = config
        onnx_dir = Path(config.onnx_dir)
        self.onnx_dir = onnx_dir if onnx_dir.is_absolute() else project_root / onnx_dir
        self._models = None
        self._load_lock = threading.Lock()
        self._slots = asyncio.Semaphore(config.concurrency)

    def _diarizer(self):
        from ..cleandet_lite import diarization

        with self._load_lock:
            if self._models is None:
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if self.config.device == "cuda"
                    else ["CPUExecutionProvider"]
                )
                self._models = diarization.Models(self.onnx_dir, providers, self.config.threads)
        return diarization.Diarizer(self._models)

    def load(self) -> None:
        """Loads the models now (startup), so the first task doesn't pay for it."""
        self._diarizer()

    async def run(
        self,
        request: DiarizeRequest,
        fetch: Callable[[str, Path, str], Any],
        progress: Callable[[str, int | None, int | None], None] | None = None,
    ) -> dict[str, Any]:
        """Fetches the audio (and any references) with ``fetch(url, dest, url_name)`` and diarizes it."""
        from ..cleandet_lite import diarization

        async with self._slots:
            with tempfile.TemporaryDirectory(prefix="diarize-") as work:
                work_dir = Path(work)
                if progress is not None:
                    progress("preparing", None, None)
                source = await fetch(request.audio_url, work_dir / "input", "audio_url")
                audio = await asyncio.to_thread(diarization.decode_audio, source)
                Path(source).unlink(missing_ok=True)
                if len(audio) > MAX_DIARIZE_SECONDS * diarization.SAMPLE_RATE:
                    raise ValueError(f"the recording is longer than {MAX_DIARIZE_SECONDS // 3600} hours")
                references = []
                for index, ref in enumerate(request.references):
                    path = await fetch(ref.audio_url, work_dir / f"reference-{index}", f"references[{index}].audio_url")
                    references.append(
                        diarization.Reference(ref.name, await asyncio.to_thread(diarization.decode_audio, path))
                    )
                config = diarization.config_for(
                    request.preset,
                    num_speakers=request.num_speakers,
                    min_speakers=request.min_speakers,
                    max_speakers=request.max_speakers,
                    exclusive=request.exclusive,
                    sample_min_sec=request.sample_seconds.min,
                    sample_max_sec=request.sample_seconds.max,
                )
                loop = asyncio.get_running_loop()
                # Stages in thousandths of the whole: VAD 5%, segmentation 35%, embedding 50%, the rest 10%.
                spans = {"vad": (0, 50), "segmentation": (50, 400), "embedding": (400, 900), "done": (900, 1000)}

                def report(stage: str, fraction: float) -> None:
                    if progress is None:
                        return
                    low, high = spans.get(stage, (900, 1000))
                    done = int(low + (high - low) * max(0.0, min(1.0, fraction)))
                    loop.call_soon_threadsafe(progress, "rendering", done, 1000)

                diarizer = await asyncio.to_thread(self._diarizer)
                result = await asyncio.to_thread(diarizer.run, audio, config, references, report)
                if progress is not None:
                    progress("finishing", None, None)
                _LOGGER.info(
                    "Diarized seconds=%.1f speakers=%d turns=%d timings=%s",
                    result.duration,
                    len(result.speakers),
                    len(result.turns),
                    {key: round(value, 2) for key, value in result.timings.items()},
                )
                return result.to_dict()
