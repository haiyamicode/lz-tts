"""The dubbing readings: ``separate-audio`` (media runtime) and ``diarize`` (CPU ONNX, in process)."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from .api.dubbing import DiarizeRequest, Diarization, DiarizeConfig, SeparateAudioRequest
from .api.server import InferenceResult, ResultFile
from .taskflow_worker import _LeaseWork, _upload_result, served_task_types, task_groups

ROOT = Path(__file__).resolve().parents[1]
ONNX_DIR = ROOT / "data" / "cleandet-onnx"
AMI_CLIP = Path.home() / "Projects/cleandet/local/eval_diar/ami/ES2004a.wav"


def test_requests_validate():
    assert SeparateAudioRequest(audio_url="https://x/a.mp4").audio_url
    with pytest.raises(ValidationError):
        SeparateAudioRequest(audio_url="https://x/a.mp4", extra=1)
    request = DiarizeRequest(audio_url="https://x/a.wav")
    assert request.exclusive and request.preset == "balanced"
    assert (request.sample_seconds.min, request.sample_seconds.max) == (4.0, 15.0)
    for bad in (
        {"min_speakers": 3, "max_speakers": 2},
        {"num_speakers": 0},
        {"sample_seconds": {"min": 10, "max": 5}},
        {"preset": "wild"},
        {"references": [{"name": "", "audio_url": "u"}]},
    ):
        with pytest.raises(ValidationError):
            DiarizeRequest(audio_url="https://x/a.wav", **bad)


def test_types_follow_config(monkeypatch):
    from .api import server

    monkeypatch.setenv("LZAI_SERVER_CONFIG", "configs/server/base.yml")
    monkeypatch.setenv(
        "LZAI_SERVER_CONFIG_YAML",
        "{engines: {pipertts: false, voxcpm: false, seed_vc: false}, voxcpm: {enabled: false},"
        " transcribe: {enabled: false}, media: {music: false, videogen: false, lipsync: false, imagegen: false}}",
    )
    monkeypatch.delenv("LZAI_MODELS", raising=False)
    served = served_task_types(server._load_config())
    assert "separate-audio" not in served and "diarize" not in served

    monkeypatch.setenv(
        "LZAI_SERVER_CONFIG_YAML",
        "{engines: {pipertts: false, voxcpm: false, seed_vc: false}, voxcpm: {enabled: false},"
        " transcribe: {enabled: false}, media: {music: true, separation: true}, diarize: {enabled: true}}",
    )
    config = server._load_config()
    assert "separation" in config.media.features()
    served = served_task_types(config)
    assert {"separate-audio", "diarize", "generate-music"} <= set(served)
    groups = {group.task_types: group.concurrency for group in task_groups(served, 4)}
    media = next(types for types in groups if "separate-audio" in types)
    assert "generate-music" in media and groups[media] == 1  # one GPU job at a time
    assert groups[("diarize",)] == 1  # its own group


class _Taskflow:
    def __init__(self, lease_id: str):
        self.active_lease_ids = {lease_id}
        self.uploads: dict[str, int] = {}

    async def upload(self, lease, artifact_id, source):
        self.uploads[artifact_id] = Path(source).stat().st_size

    async def deliver_media(self, lease, completion):
        pass


def _stems() -> tuple[Path, Path, Path]:
    scratch = Path(tempfile.mkdtemp(prefix="separate-test-"))
    t = np.arange(44100) / 44100
    for name, freq in (("speech.flac", 220), ("background.flac", 110)):
        tone = 0.2 * np.sin(2 * np.pi * freq * t)
        sf.write(str(scratch / name), np.stack([tone, tone], 1), 44100, subtype="PCM_16", format="FLAC")
    return scratch, scratch / "speech.flac", scratch / "background.flac"


@pytest.mark.parametrize("by", ["backgroundArtifactId", "artifactIds"])
def test_background_stem_goes_to_its_own_artifact(by):
    scratch, speech, background = _stems()
    speech_id, background_id = "a" * 64, "b" * 64
    payload = {"artifactId": speech_id}
    payload.update(
        {"backgroundArtifactId": background_id} if by == "backgroundArtifactId" else {"artifactIds": {"background": background_id}}
    )
    lease = {"id": "lease-1", "runId": "run-1", "payload": payload}
    work = _LeaseWork(lease=lease, operation="separate-audio", request={}, task_type="separate-audio", started_at=time.time())
    result = InferenceResult(
        kind="audio",
        content_type="audio/flac",
        file=ResultFile("audio/flac", path=speech),
        files={"background": ResultFile("audio/flac", path=background)},
        data={"duration": 1.0},
        scratch=scratch,
    )
    taskflow = _Taskflow("lease-1")
    done = asyncio.run(_upload_result(taskflow, work, result, None))
    completion = done.completion
    assert completion["kind"] == "artifact" and completion["contentType"] == "audio/flac"
    assert completion["artifactId"] == speech_id and completion["bytes"] == speech.stat().st_size
    assert completion["backgroundArtifactId"] == background_id
    assert completion["backgroundBytes"] == background.stat().st_size
    assert abs(completion["duration"] - 1.0) < 0.05
    assert taskflow.uploads == {speech_id: speech.stat().st_size, background_id: background.stat().st_size}
    result.release()
    shutil.rmtree(scratch, ignore_errors=True)


def test_background_without_an_id_fails():
    scratch, speech, background = _stems()
    lease = {"id": "lease-2", "payload": {"artifactId": "a" * 64}}
    work = _LeaseWork(lease=lease, operation="separate-audio", request={}, task_type="separate-audio", started_at=time.time())
    result = InferenceResult(
        kind="audio",
        content_type="audio/flac",
        file=ResultFile("audio/flac", path=speech),
        files={"background": ResultFile("audio/flac", path=background)},
        scratch=scratch,
    )
    taskflow = _Taskflow("lease-2")
    done = asyncio.run(_upload_result(taskflow, work, result, None))
    assert isinstance(done.error, ValueError) and "background" in str(done.error)
    assert done.completion is None and not taskflow.uploads
    result.release()


@pytest.mark.skipif(not (ONNX_DIR / "campplus_sv.onnx").exists(), reason="cleandet ONNX models not vendored")
@pytest.mark.skipif(not AMI_CLIP.exists(), reason="no multi-speaker clip on this box")
def test_diarize_a_meeting(tmp_path):
    clip = tmp_path / "meeting.wav"
    audio, rate = sf.read(str(AMI_CLIP), start=16000 * 240, stop=16000 * 330)
    sf.write(str(clip), audio, rate)

    async def fetch(url, dest, url_name):
        shutil.copy(url, dest)
        return dest

    reports: list[tuple[str, int | None]] = []
    diarization = Diarization(DiarizeConfig(enabled=True, threads=4), ROOT)
    data = asyncio.run(
        diarization.run(
            DiarizeRequest(audio_url=str(clip), max_speakers=6, sample_seconds={"min": 2, "max": 8}),
            fetch,
            lambda stage, done, total: reports.append((stage, done)),
        )
    )
    assert set(data) == {"duration", "speakers", "turns"} and abs(data["duration"] - 90) < 0.1
    assert 2 <= len(data["speakers"]) <= 6
    assert data["turns"] and {t["speaker"] for t in data["turns"]} == {s["id"] for s in data["speakers"]}
    assert reports[0][0] == "preparing" and reports[-1][0] == "finishing"
    done = [d for stage, d in reports if stage == "rendering"]
    assert done == sorted(done) and done[-1] == 1000
