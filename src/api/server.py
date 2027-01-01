"""FastAPI server for Sparrow/VITS TTS inference."""

from __future__ import annotations

import base64
import asyncio
import contextlib
import gc
import hashlib
import io
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
import uuid
import threading
import time
import unicodedata
import contextvars
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Awaitable, Callable, Literal, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np
import torch
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from rapidfuzz.distance import Levenshtein

from ..multilingual_splitter import MultilingualSplitter, SplitResult
from ..multilingual_splitter.multilingual_splitter import CLD2_LANGUAGE_CODES
from ..piper import PiperInference
from ..piper.ipa_symbols import sparrow_ipa_symbols
from ..heap_trim import IdleHeapTrimmer
from .. import machine_fitness, model_sets, server_config
from ..machine_check import CHECK_PATH as MACHINE_CHECK_PATH
from ..process_guard import hard_exit
from ..ctc_forced_alignment import CtcLanguageSpan
from ..aligned_pauses import ResolvedPause, insert_resolved_pauses
from ..ssml import BreakOperation, PronunciationOperation, SSMLDocument, parse_ssml
from ..ssml_postprocessing import (
    insert_ssml_breaks,
    resolve_ssml_breaks,
)
from ..text_splitter import count_cl100k_tokens
from ..voxcpm_ipa_adapter import approximate_ipa_spelling, resolve_ipa_control_schedules
from .audio_utils import _audio_to_mp3_bytes, _audio_to_pcm16, _audio_to_wav_bytes, _resample_audio
from .audio_adjustments import AudioEffect, adjust_audio
from .take_stream import OrderedChunkAudio, StreamingMp3Encoder
from .locale_utils import normalize_locale as _normalize_locale_with_region
from .model_workers import speech_worker_main, transcribe_worker_main
from .downloads import (
    MAX_MEDIA_BYTES,
    MAX_REFERENCE_BYTES,
    DownloadError,
    fetch_bytes,
    fetch_to_file,
)
from .media import (
    H3Pace,
    ImagegenRequest,
    LipsyncRequest,
    LipsyncStageRequest,
    MediaCancelled,
    MediaInputError,
    MediaRuntime,
    MediaStalled,
    MediaTimedOut,
    MediaTooSlow,
    MusicRequest,
    MusicRevoiceRequest,
    VideogenChainDecodeRequest,
    VideogenRequest,
    fetch_reference,
)
from .seed_vc_backend import (
    SeedVCBackend as _SeedVCBackend,
    SeedVCBatchRequest,
    SeedVCRequest,
)
from .text_chunking import (
    batch_groups_by_weight,
    chunk_source_ranges,
    chunk_synthesis_texts,
    concat_chunk_audios,
    expand_chunks,
    sparrow_batch_weights,
)
from .dubbing import (
    MAX_DUB_INPUT_BYTES,
    DOWNLOAD_TIMEOUT_SECONDS,
    DiarizeConfig,
    DiarizeRequest,
    Diarization,
    SeparateAudioRequest,
)
from .language_id import MAX_SECONDS as LANGUAGE_MAX_SECONDS
from .language_id import LanguageDetectRequest, LanguageInputError, SpokenLanguageIdentifier
from .media_stream import RemoteMedia, UndecodableMedia, boundary_cut, decode_window
from .text_match import text_positions
from .speech_duration import SpeechDurationRequest
from .text_embed import TextEmbedder, TextEmbedRequest
from .transcribe import (
    SAMPLE_RATE as TRANSCRIBE_SAMPLE_RATE,
    TranscribeInputError,
    ForceAlignRequest,
    TranscribeRequest,
    decode_transcribe_audio,
    shift_words,
)
from .reference_cache import ReferenceAudio, ReferenceBucket, reference_bucket
from .residency import SWAPPABLE_ENGINES, EngineResidency, ResidencyJob, ResidencySnapshot
from .gpu_render import DOWNLOAD_TIMEOUT_SECONDS as GPU_RENDER_DOWNLOAD_SECONDS
from .gpu_render import MAX_FILE_BYTES, MAX_FILES_BYTES, GpuRender, GpuRenderConfig, GpuRenderRequest
from .face_detection import FaceDetector, FaceDetectRequest, FaceInputError
from .job_progress import ProgressSink, listening as listening_for_progress
from .nudity_detection import NudityDetectRequest, NudityDetector, NudityInputError
from .voice_anchor import ANCHOR_SEED, LANGUAGE_ANCHORS, VoiceAnchorRequest, anchor_language
from .voice_change import VoiceChangeInputError, VoiceChangeRequest, decode_song, decode_speech
from .voice_enhance import VoiceEnhanceRequest, VoiceEnhancer, fetch_sample as fetch_voice_sample
from .voxcpm_runtime import VoxCPMRuntime
from .worker_common import ChildWorkerDied, EngineClient, WorkerProcessClient

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
_LOGGER = logging.getLogger(__name__)
load_dotenv()

BINARY_RESPONSE_HEADERS = {"Content-Encoding": "identity"}


def _process_exit_description(exitcode: int | None) -> str:
    if exitcode is None:
        return "exitcode unknown"
    if exitcode < 0:
        signum = -exitcode
        try:
            signame = signal.Signals(signum).name
        except ValueError:
            signame = f"signal {signum}"
        return f"exitcode {exitcode} ({signame})"
    return f"exitcode {exitcode}"


def _binary_response(content: bytes, media_type: str, headers: dict[str, str] | None = None) -> Response:
    response_headers = dict(BINARY_RESPONSE_HEADERS)
    response_headers.update(headers or {})
    response_headers.setdefault("Content-Encoding", "identity")
    return Response(content=content, media_type=media_type, headers=response_headers)

# Default paths
DATA_DIR = Path("data")
DEFAULT_MODEL = "lzspeech-sparrow"
PUBLIC_SPARROW_MODEL = "sparrow"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED_VC_ROOT = PROJECT_ROOT / "data" / "seed-vc"
SEED_VC_RUNTIME_ROOT = PROJECT_ROOT / "src" / "seed_vc_runtime"


@contextlib.contextmanager
def _logged_startup_step(name: str, **details: Any):
    detail_text = " ".join(f"{key}={value}" for key, value in details.items() if value is not None)
    if detail_text:
        _LOGGER.info("Loading %s %s", name, detail_text)
    else:
        _LOGGER.info("Loading %s", name)
    started = time.perf_counter()
    try:
        yield
    except Exception:
        _LOGGER.exception("Failed loading %s elapsed=%.2fs", name, time.perf_counter() - started)
        raise
    _LOGGER.info("Loaded %s elapsed=%.2fs", name, time.perf_counter() - started)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Process-wide readiness flag driven by the worker's Taskflow join lifecycle.
# Surfaced through the in-process HTTP server's /health endpoint so container
# orchestrators / load balancers can avoid routing traffic to a worker that
# hasn't joined the cluster yet.
#
#   starting -- process is up, models may still be loading, no cluster join yet.
#   ok       -- joined the Taskflow cluster and the inference runtime is healthy.
#   error    -- joined but currently unhealthy (lost the Taskflow session, the
#               inference runtime threw, etc.). Orchestrators should pull
#               traffic; the worker recovers to ``ok`` once it reconnects.
_HEALTH_STATUS: dict[str, str] = {"status": "starting", "reason": ""}
_VALID_HEALTH_STATUSES = {"starting", "ok", "error"}


def get_health_status() -> dict[str, str]:
    return {
        "status": _HEALTH_STATUS.get("status", "starting"),
        "reason": _HEALTH_STATUS.get("reason", ""),
    }


def set_status(status: str, reason: str = "") -> None:
    """Set the worker's /health status. Unknown values are coerced to ``error``."""
    if status not in _VALID_HEALTH_STATUSES:
        status = "error"
    _HEALTH_STATUS["status"] = status
    _HEALTH_STATUS["reason"] = reason


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _configured_api_key() -> str:
    return os.environ.get("API_KEY", "").strip()


def _request_api_key(request: Request) -> str:
    return (request.headers.get("X-Api-Key") or request.query_params.get("api_key") or "").strip()


def _scrub_api_key_query_param(request: Request) -> None:
    query_string = request.scope.get("query_string", b"")
    if b"api_key=" not in query_string:
        return
    query_items = [
        (key, value)
        for key, value in parse_qsl(query_string.decode("latin1"), keep_blank_values=True)
        if key != "api_key"
    ]
    request.scope["query_string"] = urlencode(query_items, doseq=True).encode("latin1")

class ModelConfig(BaseModel):
    """Per-model configuration override."""

    # Speaker mappings: {"speaker_label": speaker_id_or_null}
    # Use null for single-speaker models that don't need a speaker ID
    speakers: dict[str, Optional[int]] = Field(default_factory=dict)
    # Override espeak voice for phonemization (e.g., "en-us", "en-gb")
    phoneme_voice: Optional[str] = None


class SparrowVoiceAdapterConfig(BaseModel):
    """An adapter artifact bound to one persistent Sparrow base model."""

    path: str
    model: str


class RootVoiceConfig(BaseModel):
    """A configured public voice id backed directly by a Sparrow model."""

    voice_id: str
    model: str
    speaker: Optional[str] = None
    languages: Optional[list[str]] = None
    adapter: Optional[str] = None


class EngineEnableConfig(BaseModel):
    """Global engine switches. Disabled engines are not mounted or loaded."""

    pipertts: bool = Field(default_factory=lambda: _env_bool("PIPER_TTS_ENABLED", True))
    voxcpm: bool = Field(default_factory=lambda: _env_bool("VOXCPM_ENABLED", False))
    seed_vc: bool = Field(default_factory=lambda: _env_bool("SEED_VC_ENABLED", True))


class PiperTTSConfig(BaseModel):
    """Sparrow/VITS model cache and routing configuration."""

    enabled: bool = Field(default_factory=lambda: _env_bool("PIPER_TTS_ENABLED", True))
    default_model: str = DEFAULT_MODEL
    models: list[str] = Field(default_factory=list)
    max_models_in_cache: int = Field(1, ge=1)
    preload_models: list[str] = Field(default_factory=list)
    text_preprocessor_device: str = "cuda:0"
    model_priority: list[str] = Field(default_factory=list)
    lang_speaker_map: dict[str, str] = Field(default_factory=dict)
    root_voices: dict[str, RootVoiceConfig] = Field(default_factory=dict)
    voice_adapter_cache_size: int = Field(1, ge=1)
    max_batch_items: int = Field(
        default_factory=lambda: int(os.environ.get("SPARROW_MAX_BATCH_ITEMS", "8")),
        ge=1,
    )
    voice_adapters: dict[str, SparrowVoiceAdapterConfig] = Field(default_factory=dict)
    model_config_overrides: dict[str, ModelConfig] = Field(default_factory=dict, alias="model_config")

    @model_validator(mode="after")
    def validate_voice_adapters(self) -> "PiperTTSConfig":
        for root_name, root_voice in self.root_voices.items():
            if root_voice.adapter is None:
                continue
            adapter = self.voice_adapters.get(root_voice.adapter)
            if adapter is None:
                raise ValueError(
                    f"Root voice {root_name!r} uses unknown Sparrow adapter "
                    f"{root_voice.adapter!r}"
                )
            if adapter.model != root_voice.model:
                raise ValueError(
                    f"Root voice {root_name!r} model {root_voice.model!r} does not "
                    f"match adapter {root_voice.adapter!r} model {adapter.model!r}"
                )
        return self


class VoxCPMDurationBudgetConfig(BaseModel):
    """Sparrow deterministic-DP settings for VoxCPM generation limits."""

    enabled: bool = True
    preload: bool = True
    use_bert: bool = False
    checkpoint: str = "data/lzspeech-sparrow/model.ckpt"
    config_path: Optional[str] = None
    device: str = "auto"
    language: str = "multilingual"
    length_scale: float = Field(default=1.0, gt=0)
    token_rate: float = Field(default=6.25, gt=0)
    min_margin: float = Field(default=1.0, ge=0)
    max_margin: float = Field(default=1.35, ge=0)
    min_extra_tokens: int = Field(default=0, ge=0)
    max_extra_tokens: int = Field(default=38, ge=0)
    # The shortest take, as a share of its predicted length: VoxCPM2 can stop early (a
    # premature EOS) and drop the end of a line, so it may not stop before this.
    min_generate_share: float = Field(default=0.5, ge=0, le=1)
    soft_text_token_limit: int = Field(default=64, ge=1)
    hard_text_token_limit: int = Field(default=80, ge=1)
    include_word_spans: bool = True
    language_profiles: dict[str, dict[str, float | int]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_text_token_limits(self) -> "VoxCPMDurationBudgetConfig":
        if self.hard_text_token_limit < self.soft_text_token_limit:
            raise ValueError(
                "hard_text_token_limit must be greater than or equal to "
                "soft_text_token_limit"
            )
        return self


class VoxCPMConfig(BaseModel):
    """Optimized nano-vLLM VoxCPM2 serving configuration."""

    enabled: bool = Field(default_factory=lambda: _env_bool("VOXCPM_ENABLED", False))
    preload: bool = Field(default_factory=lambda: _env_bool("VOXCPM_PRELOAD", True))
    model_id: Literal["voxcpm"] = "voxcpm"
    model_path: str = Field(default_factory=lambda: os.environ.get("VOXCPM_MODEL_PATH", "data/lzspeech-falcon-v1.2"))
    device: int = Field(default_factory=lambda: int(os.environ.get("VOXCPM_DEVICE", "1")), ge=0)
    dtype: Literal["auto", "bfloat16", "float16"] = Field(
        default_factory=lambda: os.environ.get("VOXCPM_DTYPE", "auto")
    )
    inference_timesteps: int = Field(default=16, ge=1)
    # True: one conditional DiT pass per step, no CFG, cfg_value ignored (what a model with CFG folded into its DiT,
    # Falcon v1.2, needs). False: the two-pass CFG solver. None: the model's config.json `guidance_folded`.
    guidance_folded: bool | None = None
    # The text front end before VoxCPM reads a text (text_norm.spoken.front_end): every number spelled out
    # (it reads written digits unreliably), all-caps words cased and word slashes read, each the way the
    # data/semantic-classifier picks from its context. Languages without spoken rules keep their digits.
    verbalize_numbers: bool = True
    max_num_batched_tokens: int = Field(default=8192, ge=1)
    max_num_seqs: int = Field(default=8, ge=1)
    max_model_len: int = Field(default=4096, ge=1)
    gpu_memory_utilization: float = Field(default=0.62, gt=0, le=1)
    num_kvcache_blocks: int = Field(default=192, ge=1)
    enforce_eager: bool = False
    ipa_adapter_path: str | None = None
    # An applicable_loras name: SSML <phoneme> spans are written into the text as /ipa/ and read by this LoRA in
    # one pass (no baseline, no IPA adapter). None keeps the adapter path.
    ipa_text_lora: str | None = None
    fallback_max_generate_length: int = Field(default=4096, ge=1)
    duration_budget: VoxCPMDurationBudgetConfig = Field(default_factory=VoxCPMDurationBudgetConfig)
    temperature: float = Field(default=1.0, ge=0)
    cfg_value: float = Field(default=2.0, ge=0)
    # Encoded references kept in memory, by bucket (reference_cache.py): about 160 KB each.
    reference_cache_sizes: dict[ReferenceBucket, Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: {"official": 384, "saved": 128, "direct": 32}
    )
    # Downloaded reference_url audio, kept on disk across restarts (LRU by mtime,
    # shared by every worker process in this checkout); each bucket but "saved" in a folder of its own.
    reference_disk_cache_path: str = "cache/voxcpm-references"
    reference_disk_cache_files: dict[ReferenceBucket, Annotated[int, Field(ge=1)]] = Field(
        default_factory=lambda: {"official": 1000, "saved": 500, "direct": 200}
    )
    max_reference_seconds: float = Field(default=25.0, gt=0)
    supported_languages: list[str] = Field(default_factory=lambda: [
        "ar", "da", "de", "el", "en", "es", "fi", "fil", "fr", "he", "hi",
        "id", "it", "ja", "km", "ko", "lo", "ms", "my", "nb", "nl", "pl",
        "pt", "ru", "sv", "sw", "th", "tr", "ur", "vi", "wuu", "yue", "zh",
    ])
    default_locales: list[str] = Field(default_factory=list)
    locale_loras: dict[str, str] = Field(default_factory=dict)
    applicable_loras: dict[str, str] = Field(default_factory=dict)
    max_concurrent_loras: int = Field(default=3, ge=1)
    max_loras_per_request: int = Field(default=2, ge=1)
    lora_composition_cache_path: str = "cache/voxcpm-lora-compositions"

    @model_validator(mode="after")
    def validate_locale_policy(self) -> "VoxCPMConfig":
        supported = {item.lower().split("-", 1)[0] for item in self.supported_languages}
        configured_locales = [*self.default_locales, *self.locale_loras]
        unsupported = sorted(
            locale
            for locale in configured_locales
            if locale.lower().split("-", 1)[0] not in supported
        )
        if unsupported:
            raise ValueError(f"VoxCPM locale policy contains unsupported locales: {unsupported}")
        unknown_loras = sorted(set(self.locale_loras.values()) - set(self.applicable_loras))
        if unknown_loras:
            raise ValueError(f"VoxCPM locale policy contains unknown LoRAs: {unknown_loras}")
        if self.ipa_text_lora is not None and self.ipa_text_lora not in self.applicable_loras:
            raise ValueError(f"VoxCPM ipa_text_lora {self.ipa_text_lora!r} is not in applicable_loras")
        return self


class SeedVCConfig(BaseModel):
    """Embedded Seed-VC voice conversion configuration."""

    enabled: bool = Field(default_factory=lambda: _env_bool("SEED_VC_ENABLED", True))
    preload: bool = Field(default_factory=lambda: _env_bool("SEED_VC_PRELOAD", False))
    device: str = Field(default_factory=lambda: os.environ.get("SEED_VC_DEVICE", "cuda:0"))
    runtime_root: str = Field(default_factory=lambda: os.environ.get("SEED_VC_RUNTIME_ROOT", "src/seed_vc_runtime"))
    root: str = Field(default_factory=lambda: os.environ.get("SEED_VC_ROOT", "data/seed-vc"))
    embeddings_hdf5_path: str = Field(
        default_factory=lambda: os.environ.get(
            "SEED_VC_EMBEDDINGS_HDF5",
            "data/seed-vc/embeddings/vtts_embeddings_sparrow_fallback.h5",
        )
    )
    tmp_dir: str = Field(default_factory=lambda: os.environ.get("SEED_VC_TMP_DIR", "data/seed-vc/tmp"))
    output_dir: str = Field(default_factory=lambda: os.environ.get("SEED_VC_OUTPUT_DIR", "data/seed-vc/output"))
    voice_samples_dir: str = Field(
        default_factory=lambda: os.environ.get("SEED_VC_VOICE_SAMPLES_DIR", "data/seed-vc/voice-samples")
    )
    fp16: bool = Field(default_factory=lambda: _env_bool("SEED_VC_FP16", True))
    embedding_cache_size: int = Field(
        default_factory=lambda: int(os.environ.get("SEED_VC_EMBEDDING_CACHE_SIZE", "64")),
        ge=1,
    )
    estimator_cache_batch_size: int = Field(
        default_factory=lambda: int(os.environ.get("SEED_VC_ESTIMATOR_CACHE_BATCH_SIZE", "8")),
        ge=1,
    )
    estimator_cache_seq_length: int = Field(
        default_factory=lambda: int(os.environ.get("SEED_VC_ESTIMATOR_CACHE_SEQ_LENGTH", "4096")),
        ge=1,
    )
    max_chunk_batch_size: int = Field(
        default_factory=lambda: int(os.environ.get("SEED_VC_MAX_CHUNK_BATCH_SIZE", "1")),
        ge=1,
    )


class SynthesisChunkingConfig(BaseModel):
    """Bound how much text one backend generation call sees.

    Long inputs are split on text boundaries with the shared recursive
    splitter and the generated audio is concatenated, so every generation
    stays inside the model's own limits instead of failing or running for
    minutes.
    """

    enabled: bool = True
    soft_text_token_limit: int = Field(default=100, ge=1)
    hard_text_token_limit: int = Field(default=150, ge=1)

    @model_validator(mode="after")
    def validate_limits(self) -> "SynthesisChunkingConfig":
        if self.hard_text_token_limit < self.soft_text_token_limit:
            raise ValueError(
                "hard_text_token_limit must be greater than or equal to "
                "soft_text_token_limit"
            )
        return self


class AlignerConfig(BaseModel):
    """CTC forced aligner: word timings on synthesized audio (SSML operations, synthesize timestamps)."""

    model: str = "MahmoudAshraf/mms-300m-1130-forced-aligner"
    device: str = Field(default_factory=lambda: os.environ.get("ALIGNER_DEVICE", "cuda:0"))
    dtype: str = Field(default_factory=lambda: os.environ.get("ALIGNER_DTYPE", "float16"))


class NudityConfig(BaseModel):
    """The ``detect-nudity`` classifier (src/api/nudity_detection.py), in the worker process.

    CPU by default (~1 s a picture) so it takes no VRAM from the rented 16 GB GPUs; a worker with
    VRAM to spare sets ``cuda:N`` (~540 MB in bf16, 10-30 ms a picture). ``preload`` loads it at
    start and keeps it resident; otherwise the first detection loads it.
    """

    device: str = Field(default_factory=lambda: os.environ.get("NUDITY_DEVICE", "cpu"))
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        default_factory=lambda: os.environ.get("NUDITY_DTYPE", "auto")
    )
    preload: bool = Field(default_factory=lambda: _env_bool("NUDITY_PRELOAD", False))


class TranscribeConfig(BaseModel):
    """Qwen3-ASR speech-to-text (the ``transcribe`` task), hosted in its own GPU process."""

    enabled: bool = False
    model: str = "data/qwen3-asr-0.6b"
    device: str = "cuda:0"
    dtype: str = "float16"


class MediaConfig(BaseModel):
    """The media runtime (src/media_runtime): its own venv and process, one GPU, one model group at a time.

    ``music`` = YuE2 + Seed-VC (``generate-music``), ``videogen`` = H3 video,
    ``lipsync`` = H3 lipsync, ``imagegen`` = H3 stills. Each enabled operation's task type is
    advertised to Taskflow.
    """

    music: bool = False
    videogen: bool = False
    lipsync: bool = False
    imagegen: bool = False
    # BS-RoFormer speech / background split (``separate-audio``), for dubbing.
    separation: bool = False
    python: str = "src/media_runtime/.venv/bin/python"
    runtime_dir: str = "src/media_runtime"
    # Where a finished render waits to be uploaded. Keep it on the filesystem the runtime renders
    # on (``H3_DATA_DIR``, else ``<runtime_dir>/.cache/h3``): the runtime moves the file here, and
    # across filesystems a move is a copy of every byte of a gigabyte video.
    scratch_dir: str = "src/media_runtime/.cache/results"
    # CUDA_VISIBLE_DEVICES for the runtime (PCI-order index or UUID). One GPU, Ampere or newer
    # (YuE2 and H3 need bf16; H3 wants a 24 GB card); the runtime holds one model group at a time.
    gpu: str | None = None
    # Host RAM the runtime may use, GB, page cache and every helper it starts included, and no swap: it
    # runs in a systemd user scope with MemoryMax (needs `systemd-run --user` with the memory controller
    # delegated; the runtime does not start without it). ComfyUI reads the scope's limit, so it pins H3
    # weights only up to the limit minus its headroom (`H3_PIN_RAM_HEADROOM_GB`, default 20% of the
    # limit, >= 8) and reads the rest from disk. Unset = no limit: on a disk ComfyUI calls slow (SATA)
    # it pins until host RAM available falls to that headroom and keeps the pins while idle, which
    # starves anything else on the box (a TTS worker beside it).
    memory_limit_gb: float | None = Field(default=None, gt=0)
    ready_timeout_seconds: float = Field(default=1800.0, gt=0)
    music_timeout_seconds: float = Field(default=3600.0, gt=0)
    videogen_timeout_seconds: float = Field(default=1800.0, gt=0)
    lipsync_timeout_seconds: float = Field(default=7200.0, gt=0)
    imagegen_timeout_seconds: float = Field(default=900.0, gt=0)
    # An H3 job (videogen, lipsync, imagegen) fails, and is retried, once the runtime has said nothing
    # for this long: each sampler step and chunk reports progress, a cold model load takes ~2 min from
    # a SATA SSD, so 10 min of silence is a stuck machine (2026-12-12), not a slow job. None = off.
    h3_stall_seconds: float | None = Field(default=600.0, gt=0)
    # On a rented machine (LZAI_MACHINE_CHECK=1), how fast an H3 job must sample, by operation: a job
    # slower than this is stopped and retried elsewhere, and the machine stops taking H3 work and fails
    # its machine check, so maydeploy bans it (src/machine_fitness). Our own boxes are never limited.
    # imagegen (2026-12-13): healthy 3090s take 0.3-0.9 s a step (SaladCloud 12-06, 50 steps in
    # 17-47 s; home 0.8 s) and 43-105 s from taking the GPU to the first step done; the bad machine
    # took 590 s over its second step. videogen and lipsync have no limit until we have their numbers.
    h3_pace: dict[Literal["videogen", "lipsync", "imagegen"], H3Pace] = Field(
        default_factory=lambda: {"imagegen": H3Pace(first_step_seconds=300.0, step_seconds=30.0)}
    )
    # On a rented machine, render one still (machine_fitness.H3_TEST_STILL) under the imagegen pace before
    # pulling any H3 work: a machine too slow for H3 fails the still instead of a customer's job.
    h3_fitness_test: bool = True
    # An hour of recording separates in ~4 min on the 3090; the rest is a slow disk's margin.
    separation_timeout_seconds: float = Field(default=3600.0, gt=0)

    def features(self) -> list[str]:
        return [name for name in ("music", "videogen", "lipsync", "imagegen", "separation") if getattr(self, name)]


class SSMLConfig(BaseModel):
    """Settings for SSML operations (breaks, IPA pronunciations)."""

    enabled: bool = True
    voxcpm_ipa_stop_cushion_patches: int = Field(default=1, ge=0)
    voxcpm_ipa_max_length_cushion_patches: int = Field(default=12, ge=1)
    voxcpm_ipa_alignment_tolerance_patches: int = Field(default=2, ge=0)
    voxcpm_ipa_refinement_passes: int = Field(default=1, ge=0)


_DEFAULT_FOOTPRINTS_GB = {"speech": 2.5, "aligner": 1.5, "voxcpm": 10.0, "transcribe": 4.0, "gpu_render": 3.0}


class LoadConfig(BaseModel):
    """When the swappable engines (speech, aligner, voxcpm, transcribe, gpu_render, media) load.

    ``all`` (default): every enabled engine loads at startup and stays (a dedicated worker).
    ``on-demand`` (a flex worker on one GPU): they start unloaded and load when a job needs one,
    unloading idle ones (least recently used first) so the loaded ones stay within
    ``budget_gb``; see ``src/api/residency.py``. ``speech`` is Sparrow + Seed-VC and ``aligner``
    the CTC aligner + the semantic classifier (timestamps, the VoxCPM text front end); both live in the
    speech process, whose bare CUDA context (~0.3 GB) is all that stays: ``budget_gb`` is the
    VRAM beside it (~22 on a 24 GB card). Env ``LZAI_LOAD_MODE`` and ``LZAI_VRAM_BUDGET_GB``
    override the mode and the budget.
    """

    mode: Literal["all", "on-demand"] = "all"
    budget_gb: float | None = Field(default=None, gt=0)
    # Peak VRAM of each engine, GB, measured on the 3090 with the server config defaults: voxcpm
    # preallocates gpu_memory_utilization x the GPU (0.4 x 24 GB), transcribe 3.9 GB, speech
    # 2.0 loaded (Sparrow 1.0 + Seed-VC 1.1) and aligner 1.2 (CTC 0.7 + semantic classifier 0.6), plus room
    # to run. gpu_render 3.0: Chrome drawing a heavy 1080p scene, its speech neighbours unharmed with the
    # rest of the card filled (2026-12-31). An engine left out uses the whole budget less the pinned engines: media (ComfyUI
    # keeps models cached in whatever is free, 20.4 GB measured), so it shares the GPU only with
    # pinned engines.
    # A server config value overrides these per engine (the others keep their defaults).
    footprints_gb: dict[str, float] = Field(default_factory=lambda: dict(_DEFAULT_FOOTPRINTS_GB))
    # Engines to load at startup in on-demand mode (the rest load when a job needs them;
    # "speech" brings "aligner" along, as in ``pinned``).
    preload: list[Literal["speech", "aligner", "voxcpm", "transcribe", "gpu_render", "media"]] = Field(default_factory=list)
    # On-demand engines that load at startup and are never unloaded: their footprints come off
    # the budget the others share (an engine with no footprint, media, gets what is left).
    # Pinning "speech" pins "aligner" too (synthesis times its words with it); "aligner" pins
    # alone. Disabled engines are ignored. In mode "all" every engine stays loaded anyway.
    pinned: list[Literal["speech", "aligner", "voxcpm", "transcribe", "gpu_render", "media"]] = Field(default_factory=list)

    @field_validator("footprints_gb")
    @classmethod
    def _default_footprints(cls, footprints: dict[str, float]) -> dict[str, float]:
        return {**_DEFAULT_FOOTPRINTS_GB, **footprints}

    @field_validator("preload", "pinned")
    @classmethod
    def _speech_includes_aligner(cls, engines: list[str]) -> list[str]:
        if "speech" in engines and "aligner" not in engines:
            return [*engines, "aligner"]
        return engines


class ServerConfig(BaseModel):
    """Server configuration."""

    engines: EngineEnableConfig = Field(default_factory=EngineEnableConfig)
    chunking: SynthesisChunkingConfig = Field(default_factory=SynthesisChunkingConfig)
    pipertts: PiperTTSConfig = Field(default_factory=PiperTTSConfig)
    voxcpm: VoxCPMConfig = Field(default_factory=VoxCPMConfig)
    seed_vc: SeedVCConfig = Field(default_factory=SeedVCConfig)
    ssml: SSMLConfig = Field(default_factory=SSMLConfig)
    aligner: AlignerConfig = Field(default_factory=AlignerConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    nudity: NudityConfig = Field(default_factory=NudityConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)
    gpu_render: GpuRenderConfig = Field(default_factory=GpuRenderConfig)
    diarize: DiarizeConfig = Field(default_factory=DiarizeConfig)
    load: LoadConfig = Field(default_factory=LoadConfig)


class SparrowSynthesizeOptions(BaseModel):
    """Sparrow/VITS-specific synthesis controls."""

    model_config = {"extra": "forbid"}

    acoustic_noise_scale: Optional[float] = Field(None, description="Acoustic decoder sampling noise")
    length_scale: Optional[float] = Field(None, description="Speech rate multiplier (>1 = slower)")
    duration_noise_scale: Optional[float] = Field(None, description="Stochastic duration predictor noise")
    duration_sdp_ratio: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Duration predictor blend: 0 = deterministic DP, 1 = stochastic DP; default model config is 0.2",
    )


_VOXCPM_INSTRUCTION_BRACKETS_RE = re.compile(r"[()\[\]]")


def _voxcpm_instruction(text: str) -> str:
    """Make a voice description or acting instruction safe to wrap in VoxCPM2's
    ``(instruction)`` prefix: a bracket inside it would end the instruction early
    and leak the rest into the spoken text. Empty when no words are left.
    """
    return " ".join(_VOXCPM_INSTRUCTION_BRACKETS_RE.sub(" ", text).split())


def _validate_voxcpm_prompts(request: "SynthesizeRequest | BatchSynthesizeInputItem") -> None:
    if (request.anchor_url is None) != (request.anchor_text is None):
        raise ValueError("anchor_url and anchor_text go together")
    if (request.continuation_url is None) != (request.continuation_text is None):
        raise ValueError("continuation_url and continuation_text go together")
    if request.continuation and request.continuation_url is None:
        raise ValueError("continuation needs continuation_url and continuation_text")
    if request.instruction is not None:
        request.instruction = _voxcpm_instruction(request.instruction)
        if not request.instruction:
            raise ValueError("instruction must contain words")


class SynthesizeRequest(BaseModel):
    """Request body for text synthesis."""

    model_config = {"populate_by_name": True, "extra": "forbid"}

    text: Optional[str] = Field(None, description="Plain text to synthesize (mutually exclusive with ssml)")
    ssml: Optional[str] = Field(None, description="SSML to synthesize, must be wrapped in <speak> tags (mutually exclusive with text)")
    voice_id: Optional[str] = Field(None, description="Opaque product voice id")
    reference_url: Optional[str] = Field(
        None,
        description="Reference sample URL; used natively by VoxCPM or for Seed-VC conversion with Sparrow",
    )
    reference_language: Optional[str] = Field(
        None,
        description="Language/locale spoken by the reference sample",
    )
    language: Optional[str] = Field(
        None,
        description="Language/locale routing hint; forced for the entire input only when language_override is true",
    )
    language_override: bool = Field(
        False,
        description="Whether language was explicitly selected rather than detected",
    )
    anchor_url: Optional[str] = Field(
        None,
        description="VoxCPM language anchor (a voice-anchor take); every chunk continues from it so the accent holds. "
        "Other backends ignore it",
    )
    anchor_text: Optional[str] = Field(None, min_length=1, description="Text spoken in anchor_url")
    instruction: Optional[str] = Field(
        None,
        description="VoxCPM acting instruction, e.g. 'whispering, nervous' (VoxCPM2 '(instruction)text'); "
        "applies to every chunk and is never spoken. Other backends ignore it",
    )
    continuation: bool = Field(
        False,
        description="VoxCPM ultimate cloning: every chunk continues from continuation_url (prompt continuation), "
        "so its voice and delivery carry over; replaces the anchor. Other backends ignore it",
    )
    continuation_url: Optional[str] = Field(
        None,
        description="Audio to continue from when continuation is on; only its first max_reference_seconds are used",
    )
    continuation_text: Optional[str] = Field(None, min_length=1, description="Text spoken in continuation_url")
    model: Optional[str] = Field(None, description="Public model family, e.g. sparrow or voxcpm")
    seed: Optional[int] = Field(
        None,
        ge=0,
        description="Optional VoxCPM sampling seed; the other backends ignore it",
    )
    voxcpm_loras: list[str] = Field(
        default_factory=list,
        description="Configured VoxCPM LoRA names to apply",
    )
    options: Optional[SparrowSynthesizeOptions] = Field(None, description="Sparrow/VITS-specific synthesis options")
    format: Literal["wav", "mp3"] = Field("wav", description="Output audio format (wav or mp3)")
    neural: bool = Field(True, description="Use neural heteronym disambiguation for more accurate pronunciation of ambiguous words")
    speed: float = Field(1.0, gt=0, description="Playback speed ratio")
    pitch: float = Field(1.0, gt=0, description="Pitch ratio without changing duration")
    volume: float = Field(1.0, ge=0.0, description="Output volume multiplier")
    pause_before: float = Field(0.0, ge=0.0, description="Seconds of silence added before the speech")
    pause_after: float = Field(0.0, ge=0.0, description="Seconds of silence added after the speech")
    effect: Optional[AudioEffect] = Field(
        None,
        description="Sound effect on the finished speech: robot, deep, monster, echo, radio or phone",
    )
    timestamps: bool = Field(
        False,
        description="Also return word timestamps, force-aligned (CTC) on the finished audio",
    )

    @model_validator(mode="after")
    def validate_voxcpm_prompts(self) -> "SynthesizeRequest":
        _validate_voxcpm_prompts(self)
        return self


# SynthesizeRequest fields applied to the finished audio (_apply_audio_adjustments,
# _add_word_timestamps), not passed to the synthesis backends.
_FINISHED_AUDIO_FIELDS = {
    "speed",
    "pitch",
    "volume",
    "pause_before",
    "pause_after",
    "effect",
    "timestamps",
}


class VoiceDesignRequest(BaseModel):
    """Request body for the ``voice-design`` operation (VoxCPM2 voice design).

    Speaks ``text`` in a new voice generated from a natural-language
    ``description`` alone, with no reference audio.
    """

    model_config = {"extra": "forbid"}

    description: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Voice description, e.g. 'A young woman, gentle and sweet voice'",
    )
    text: str = Field(..., min_length=1, description="Text to speak in the designed voice")
    language: Optional[str] = Field(
        None,
        description="Locale of the text; forced for text normalization and the locale LoRA when set",
    )
    seed: Optional[int] = Field(
        None,
        ge=0,
        description="Sampling seed; a random one is chosen (and returned) when omitted",
    )
    format: Literal["wav", "mp3"] = Field("wav", description="Output audio format (wav or mp3)")


class BatchSynthesizeInputItem(BaseModel):
    """One item in a /synthesize/batch request."""

    model_config = {"populate_by_name": True, "extra": "forbid"}

    text: Optional[str] = Field(None, description="Plain text to synthesize")
    ssml: Optional[str] = Field(None, description="SSML input is not supported for batched synthesis")
    voice_id: Optional[str] = Field(None, description="Opaque product voice id")
    reference_url: Optional[str] = Field(
        None,
        description="Reference sample URL; used natively by VoxCPM or for Seed-VC conversion with Sparrow",
    )
    reference_language: Optional[str] = Field(
        None,
        description="Language/locale spoken by the reference sample",
    )
    language: Optional[str] = Field(
        None,
        description="Language/locale routing hint; forced for this item only when language_override is true",
    )
    language_override: bool = Field(
        False,
        description="Whether language was explicitly selected rather than detected",
    )
    anchor_url: Optional[str] = Field(
        None,
        description="VoxCPM language anchor (a voice-anchor take); every chunk continues from it so the accent holds. "
        "Other backends ignore it",
    )
    anchor_text: Optional[str] = Field(None, min_length=1, description="Text spoken in anchor_url")
    instruction: Optional[str] = Field(
        None,
        description="VoxCPM acting instruction, e.g. 'whispering, nervous' (VoxCPM2 '(instruction)text'); "
        "applies to every chunk and is never spoken. Other backends ignore it",
    )
    continuation: bool = Field(
        False,
        description="VoxCPM ultimate cloning: every chunk continues from continuation_url (prompt continuation), "
        "so its voice and delivery carry over; replaces the anchor. Other backends ignore it",
    )
    continuation_url: Optional[str] = Field(
        None,
        description="Audio to continue from when continuation is on; only its first max_reference_seconds are used",
    )
    continuation_text: Optional[str] = Field(None, min_length=1, description="Text spoken in continuation_url")
    model: Optional[str] = Field(None, description="Public model family, e.g. sparrow or voxcpm")
    seed: Optional[int] = Field(
        None,
        ge=0,
        description="Optional VoxCPM sampling seed; the other backends ignore it",
    )
    voxcpm_loras: list[str] = Field(
        default_factory=list,
        description="Configured VoxCPM LoRA names to apply",
    )
    options: Optional[SparrowSynthesizeOptions] = Field(None, description="Sparrow/VITS-specific synthesis options")
    format: Literal["wav", "mp3"] = Field("wav", description="Output audio encoding")
    neural: bool = Field(True, description="Use neural heteronym disambiguation")

    @model_validator(mode="after")
    def validate_voxcpm_prompts(self) -> "BatchSynthesizeInputItem":
        _validate_voxcpm_prompts(self)
        return self


class BatchSynthesizeRequest(BaseModel):
    """Request body for real batched synthesis with per-item /synthesize inputs."""

    model_config = {"extra": "forbid"}

    items: list[BatchSynthesizeInputItem] = Field(..., min_length=1, description="Synthesize inputs")


@dataclass(frozen=True)
class _SharedBatchSynthesizeRequest:
    texts: list[str]
    seeds: list[int | None] | None = None
    voice_id: str | None = None
    reference_url: str | None = None
    reference_language: str | None = None
    language: str | None = None
    language_override: bool = False
    languages: list[str | None] | None = None
    anchor_url: str | None = None
    anchor_text: str | None = None
    instruction: str | None = None
    continuation: bool = False
    continuation_url: str | None = None
    continuation_text: str | None = None
    model: str | None = None
    voxcpm_loras: tuple[str, ...] = ()
    options: SparrowSynthesizeOptions | None = None
    format: Literal["wav", "mp3"] = "wav"
    neural: bool = True


@dataclass(frozen=True)
class _BatchCompatibilityKey:
    """Collision-safe identity for one backend-compatible request configuration."""

    digest: str
    canonical_config: str

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> _BatchCompatibilityKey:
        canonical_config = json.dumps(
            config,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()
        return cls(digest=digest, canonical_config=canonical_config)


@dataclass(frozen=True)
class _SynthesisBatchPlan:
    """One ordered group that can share a backend inference call."""

    compatibility_key: _BatchCompatibilityKey
    pipeline: str
    records: list[tuple[int, BatchSynthesizeInputItem, str]]


class BatchSynthesizeItem(BaseModel):
    text: str
    audio_base64: str
    sample_rate: int
    audio_seconds: float


class BatchSynthesizeResponse(BaseModel):
    items: list[BatchSynthesizeItem]
    count: int
    model: str
    speaker: Optional[str]
    wall_seconds: float
    audio_seconds_total: float
    rtf: float


class SynthesisCapabilitiesResponse(BaseModel):
    """Model capabilities needed by the task dispatcher."""

    locales: list[str]
    rootVoiceIds: list[str]


def _text_length(value: str | None) -> int:
    return len(value.strip()) if value else 0


def _log_synthesize_request(
    *,
    route: str,
    method: str,
    status: str,
    started: float,
    count: int,
    text_chars: int,
    ssml_chars: int = 0,
    input_data: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    log_data = {
        "route": route,
        "method": method,
        "status": status,
        "wall_seconds": round(time.perf_counter() - started, 6),
        "count": count,
        "text_chars": text_chars,
        "ssml_chars": ssml_chars,
        "input": input_data or {},
    }
    if error is not None:
        log_data["error"] = error
    _LOGGER.info("Synthesize request: %s", json.dumps(log_data, ensure_ascii=False))


def _request_model_input(request: BaseModel, **query_fields: Any) -> dict[str, Any]:
    input_data = request.model_dump(by_alias=True)
    input_data.update({key: value for key, value in query_fields.items() if value is not None})
    return input_data


def _log_synthesize_batch_stage(stage: str, **data: Any) -> None:
    _LOGGER.info(
        "Synthesize stage: %s",
        json.dumps({"stage": stage, **data}, ensure_ascii=False, default=str),
    )


def _log_synthesize_batch_summary(**data: Any) -> None:
    _LOGGER.info(
        "Synthesize batch summary: %s",
        json.dumps(data, ensure_ascii=False, default=str),
    )


async def _synthesize_sparrow_batch(
    inference: Any,
    texts: Sequence[str],
    *,
    speaker: str | Sequence[str | None] | None = None,
    **synth_kwargs: Any,
) -> list[np.ndarray]:
    """Synthesize Sparrow texts in batches bounded by their weighted size.

    Each 500 characters of text count as one batch item, so a long text
    occupies the batch slots its cost implies rather than a single slot, and no
    model call sees more than ``pipertts.max_batch_items`` weighted items.
    """
    text_items = [str(text) for text in texts]
    weights = sparrow_batch_weights(text_items)
    max_batch_items = int(_server_config.pipertts.max_batch_items)
    groups = batch_groups_by_weight(weights, max_batch_items)
    if len(groups) == 1:
        return await asyncio.to_thread(
            inference.synthesize_batch,
            text_items,
            speaker=speaker,
            batch_size=len(text_items),
            **synth_kwargs,
        )

    _log_synthesize_batch_stage(
        "sparrow_sub_batches",
        item_count=len(text_items),
        weighted_item_count=sum(weights),
        max_batch_items=max_batch_items,
        sub_batch_count=len(groups),
        sub_batch_items=[sum(weights[index] for index in group) for group in groups],
    )
    outputs: list[np.ndarray] = []
    for group in groups:
        group_texts = [text_items[index] for index in group]
        group_speaker = (
            [speaker[index] for index in group]
            if isinstance(speaker, Sequence) and not isinstance(speaker, str)
            else speaker
        )
        outputs.extend(
            await asyncio.to_thread(
                inference.synthesize_batch,
                group_texts,
                speaker=group_speaker,
                batch_size=len(group_texts),
                **synth_kwargs,
            )
        )
    return outputs


def _chunk_voxcpm_texts(texts: list[str]) -> tuple[list[str], list[int]]:
    """Split long VoxCPM inputs on cl100k-token boundaries."""
    chunking = _server_config.chunking
    if not chunking.enabled:
        return list(texts), [1] * len(texts)
    return chunk_synthesis_texts(
        texts,
        length_function=count_cl100k_tokens,
        soft_limit=chunking.soft_text_token_limit,
        hard_limit=chunking.hard_text_token_limit,
    )


def _sparrow_chunk_segments(segments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand planned Sparrow segments into chunks inside the text token budget."""
    chunking = _server_config.chunking
    if not chunking.enabled:
        return list(segments)

    pieces: list[dict[str, Any]] = []
    for segment in segments:
        text = str(segment["text"])
        chunk_texts, chunk_counts = chunk_synthesis_texts(
            [text],
            length_function=count_cl100k_tokens,
            soft_limit=chunking.soft_text_token_limit,
            hard_limit=chunking.hard_text_token_limit,
        )
        if chunk_counts[0] > 1:
            _log_synthesize_batch_stage(
                "text_chunking",
                backend="sparrow",
                language=segment.get("lang"),
                model=segment.get("model"),
                chunk_count=chunk_counts[0],
                chunk_token_counts=[count_cl100k_tokens(chunk) for chunk in chunk_texts],
                text_chars=len(text),
                hard_text_token_limit=chunking.hard_text_token_limit,
            )
        pieces.extend({**segment, "text": chunk_text} for chunk_text in chunk_texts)
    return pieces


# Global state
_inference_cache: OrderedDict[str, PiperInference] = OrderedDict()
_server_config: ServerConfig = ServerConfig()
# The ``diarize`` task's diarizer, when the config enables it (made at startup).
_diarization: Diarization | None = None
_speaker_routes: dict[str, tuple[str, Optional[int]]] = {}  # speaker -> (model, speaker_id or None)
_lang_speaker_map: dict[str, str] = {}  # canonical locale -> speaker
_splitter: MultilingualSplitter | None = None
_splitter_languages: tuple[str, ...] | None = None
_APPLICATION_LANGUAGE_CODES = {detector: application for application, detector in CLD2_LANGUAGE_CODES.items()}
_seed_vc_backend: "_SeedVCBackend | None" = None
_speech_worker: WorkerProcessClient | None = None
_sparrow_worker: EngineClient | None = None
_sparrow_model_info: dict[str, dict[str, Any]] = {}
_transcribe_worker: WorkerProcessClient | None = None
_media_runtime: MediaRuntime | None = None
_gpu_render: GpuRender | None = None
_gpu_render_check: asyncio.Task[None] | None = None
_seed_vc_worker: EngineClient | None = None
_seed_vc_info: dict[str, Any] = {}
_voxcpm_runtime: VoxCPMRuntime | None = None
_voxcpm_reference_download_tasks: dict[str, asyncio.Task[tuple[bytes, str]]] = {}
_startup_loader_task: asyncio.Task | None = None
# Engines whose model sets were still downloading at startup; loaded once their markers clear.
_deferred_engines: set[str] = set()
_deferred_loader_task: asyncio.Task | None = None
_DEFERRED_POLL_SECONDS = 5.0
# load.mode on-demand: what keeps voxcpm / transcribe / media inside the VRAM budget (None = all loaded).
_residency: EngineResidency | None = None


@dataclass
class _EngineLoadState:
    name: str
    ready: threading.Event
    status: str = "disabled"
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None


_engine_load_states: dict[str, _EngineLoadState] = {
    name: _EngineLoadState(name=name, ready=threading.Event())
    for name in ("pipertts", "voxcpm", "seed_vc", "aligner", "transcribe", "gpu_render", "media")
}

# On-demand residency groups: Sparrow and Seed-VC load and unload together as "speech"; every
# other engine is its own group (the aligner state covers the CTC aligner + semantic classifier).
_RESIDENCY_GROUPS = {"pipertts": "speech", "seed_vc": "speech"}


def _residency_group(engine: str) -> str:
    return _RESIDENCY_GROUPS.get(engine, engine)


def _group_engines(group: str) -> tuple[str, ...]:
    """The engine states a residency group loads (the enabled ones)."""
    members = [engine for engine, name in _RESIDENCY_GROUPS.items() if name == group] or [group]
    return tuple(engine for engine in members if _engine_enabled(engine))  # type: ignore[arg-type]

_inference_counter = 0
_CLEANUP_EVERY = 1


def _maybe_cleanup_gpu() -> None:
    """Call torch.cuda.empty_cache() + gc.collect() every N inference requests."""
    global _inference_counter
    _inference_counter += 1
    if _inference_counter % _CLEANUP_EVERY == 0:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _release_gpu_cache() -> None:
    """Drop this process' cached CUDA blocks before (re)loading an engine.

    PyTorch's caching allocator keeps freed blocks in the process, and a
    half-failed load can leave unreachable model graphs alive until a
    collection. A fresh worker process (manual restart) starts from an empty
    allocator; an in-process engine reload has to do this explicitly, or the
    reload peaks against memory that a manual restart would have discarded.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _extract_locale_from_voice_id(voice_id: str) -> str | None:
    parts = voice_id.split(".")
    if len(parts) < 2:
        return None
    candidate = parts[1]
    if candidate == "en":
        return "en-US"
    if "-" in candidate:
        return _normalize_locale_with_region(candidate)
    return None


def _is_supported_sparrow_locale(locale: str) -> bool:
    """Return True if Sparrow can resolve this locale to a configured route."""
    if not locale:
        return False
    normalized = _normalize_locale_with_region(locale)
    resolved_speaker = _lang_speaker_map.get(normalized, normalized)
    return resolved_speaker in _speaker_routes


def _supported_sparrow_locales() -> set[str]:
    """Return all locale labels that can be forced to Sparrow."""
    locales: set[str] = set()
    for locale, speaker in _lang_speaker_map.items():
        normalized_locale = _normalize_locale_with_region(locale)
        if "-" in normalized_locale and speaker in _speaker_routes:
            locales.add(normalized_locale)

    for speaker in _speaker_routes.keys():
        if not speaker:
            continue
        normalized_speaker = _normalize_locale_with_region(speaker)
        if "-" in normalized_speaker:
            locales.add(normalized_speaker)

    return locales


def _supported_sparrow_language_codes() -> set[str]:
    """Return base language codes routable by the configured Sparrow models."""
    languages: set[str] = set()
    for locale in _supported_sparrow_locales():
        languages.add(_get_base_language(locale))
    for speaker in _speaker_routes.keys():
        if speaker:
            languages.add(_get_base_language(speaker))
    return {language for language in languages if language and language != "und"}


def _get_multilingual_splitter() -> MultilingualSplitter:
    """Build a splitter constrained to languages supported by Sparrow routing."""
    global _splitter, _splitter_languages
    languages = tuple(sorted(_supported_sparrow_language_codes()))
    if _splitter is None or _splitter_languages != languages:
        _splitter = MultilingualSplitter(languages=list(languages) if languages else None)
        _splitter_languages = languages
    return _splitter


def _split_multilingual_text(text: str, language_hint: str | None = None) -> SplitResult:
    """Split text while using a routable locale only as the primary-language hint."""
    hinted_main_language = (
        _get_base_language(_normalize_locale_with_region(language_hint))
        if language_hint
        else None
    )
    if hinted_main_language not in _supported_sparrow_language_codes():
        hinted_main_language = None
    return _get_multilingual_splitter().split(text, main_lang=hinted_main_language)


def _routable_detected_language(language: str, main_lang: str) -> str:
    """Clamp auto-detected language to a Sparrow-routable language."""
    normalized = _normalize_locale_with_region(language)
    if _is_supported_sparrow_locale(normalized):
        return normalized
    normalized_main = _normalize_locale_with_region(main_lang)
    if _is_supported_sparrow_locale(normalized_main):
        return normalized_main
    if _is_supported_sparrow_locale("en"):
        return "en"
    return next(iter(_speaker_routes.keys()), "en")


def _resolve_forced_language(locale: str) -> tuple[str, str, str]:
    """Resolve a forced locale into speaker/model tuple and return normalized locale.

    A regional locale without its own Sparrow speaker (e.g. es-CL) falls back
    to its base language's speaker; only unknown languages are rejected.
    """
    normalized = _normalize_locale_with_region(locale)
    if not _is_supported_sparrow_locale(normalized):
        base_language = _get_base_language(normalized)
        if _is_supported_sparrow_locale(base_language):
            normalized = base_language
    speaker, model_name = _resolve_speaker_and_model(normalized, explicit=True)
    return normalized, speaker, model_name


def _get_base_language(speaker_or_locale: str) -> str:
    """Extract base language from a speaker/locale string (e.g., 'en-GB' -> 'en')."""
    return speaker_or_locale.lower().split("-")[0]


def _load_config() -> ServerConfig:
    """The server config ``LZAI_SERVER_CONFIG`` composes (``src/server_config.py``), env overrides applied."""
    data, files = server_config.load()
    _LOGGER.info("Server config from %s", ", ".join(map(str, files)) or "no file (code defaults)")
    for key in _unknown_config_keys(ServerConfig, data):
        _LOGGER.warning("Server config key %s is not a setting; ignored", key)
    return _apply_load_env(_restrict_to_model_sets(ServerConfig(**data)))


def _unknown_config_keys(model: type[BaseModel], data: dict, prefix: str = "") -> list[str]:
    """Keys of ``data`` that no field of ``model`` (or of its nested config models) takes."""
    fields = {(field.alias or name): field for name, field in model.model_fields.items()}
    fields.update(model.model_fields)
    unknown = []
    for key, value in data.items():
        field = fields.get(key)
        if field is None:
            unknown.append(f"{prefix}{key}")
        elif isinstance(value, dict) and isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
            unknown += _unknown_config_keys(field.annotation, value, f"{prefix}{key}.")
    return unknown


def _apply_load_env(config: ServerConfig) -> ServerConfig:
    """``LZAI_LOAD_MODE`` / ``LZAI_VRAM_BUDGET_GB`` override the server config ``load``."""
    mode = os.environ.get("LZAI_LOAD_MODE", "").strip()
    budget = os.environ.get("LZAI_VRAM_BUDGET_GB", "").strip()
    if mode or budget:
        config.load = LoadConfig.model_validate(
            {
                **config.load.model_dump(),
                **({"mode": mode} if mode else {}),
                **({"budget_gb": float(budget)} if budget else {}),
            }
        )
    if config.load.mode == "on-demand" and config.load.budget_gb is None:
        raise ValueError("load.mode on-demand needs load.budget_gb (or LZAI_VRAM_BUDGET_GB)")
    return config


def _restrict_to_model_sets(config: ServerConfig) -> ServerConfig:
    """Disable the engines whose model set ``LZAI_MODELS`` leaves out (unset: config as is)."""
    selected = model_sets.explicit_selection()
    if selected is None:
        return config
    for engine, set_name in model_sets.ENGINE_SETS.items():
        if set_name in selected:
            continue
        if engine == "transcribe":
            config.transcribe.enabled = False
        else:
            setattr(config.engines, engine, False)
    for name in model_sets.MEDIA_SETS:
        if name not in selected:
            setattr(config.media, name, False)
    return config


def _engine_pending_sets(engine: str, config: ServerConfig | None = None) -> set[str]:
    """Model sets this engine needs that are still downloading (data/.pending markers)."""
    cfg = config or _server_config
    pending = model_sets.pending_sets()
    if not pending:
        return set()
    if engine == "media":
        needed = {*cfg.media.features(), model_sets.MEDIA_VENV_MARKER}
    else:
        needed = {model_sets.ENGINE_SETS[engine]} if engine in model_sets.ENGINE_SETS else set()
    return needed & pending


def _engine_enabled(
    engine: Literal["pipertts", "voxcpm", "seed_vc", "aligner", "speech", "transcribe", "gpu_render", "media"],
    config: ServerConfig | None = None,
) -> bool:
    cfg = config or _server_config
    if engine == "aligner":
        return True  # timestamps, force-align and number reading need it on every worker
    if engine == "speech":
        return bool(cfg.engines.pipertts or cfg.engines.seed_vc)
    if engine == "transcribe":
        return bool(cfg.transcribe.enabled)
    if engine == "gpu_render":
        return bool(cfg.gpu_render.enabled)
    if engine == "media":
        return bool(cfg.media.features())
    return bool(getattr(cfg.engines, engine))


def _is_voxcpm_model(model: str | None) -> bool:
    if model is None:
        return False
    return model.strip().lower() == _server_config.voxcpm.model_id


def _public_model_name(model: str) -> str:
    """Collapse internal Sparrow checkpoints into one public model family."""
    return PUBLIC_SPARROW_MODEL if model in _allowed_models() else model


def _public_model_names(models: list[str]) -> list[str]:
    return list(dict.fromkeys(_public_model_name(model) for model in models))


def _resolve_api_model(model: str | None) -> str | None:
    """Resolve a public API model family to its internal serving model."""
    if model is None:
        return None

    normalized = model.strip().lower()
    if normalized in {PUBLIC_SPARROW_MODEL, DEFAULT_MODEL}:
        return PUBLIC_SPARROW_MODEL
    if _is_voxcpm_model(normalized):
        return _server_config.voxcpm.model_id
    if model in _allowed_models():
        raise HTTPException(
            status_code=400,
            detail=(
                f"Internal Sparrow model {model!r} is not exposed; use model='sparrow' "
                "with language or voice_id routing"
            ),
        )
    raise HTTPException(
        status_code=400,
        detail=f"Unsupported model {model!r}; supported public models: ['sparrow', '{_server_config.voxcpm.model_id}']",
    )


def _resolved_synthesize_model(body_model: str | None, query_model: str | None) -> str | None:
    resolved_body = _resolve_api_model(body_model)
    resolved_query = _resolve_api_model(query_model)
    if resolved_body and resolved_query and resolved_body != resolved_query:
        raise HTTPException(
            status_code=400,
            detail="Conflicting 'model' values in request body and query string",
        )
    return resolved_body or resolved_query


def _engine_state(engine: str) -> _EngineLoadState:
    return _engine_load_states[engine]


def _mark_engine_disabled(engine: str) -> None:
    state = _engine_state(engine)
    state.status = "disabled"
    state.error = None
    state.started_at = None
    state.finished_at = None
    state.ready.clear()


def _mark_engine_loading(engine: str) -> None:
    state = _engine_state(engine)
    state.status = "loading"
    state.error = None
    state.started_at = time.perf_counter()
    state.finished_at = None
    state.ready.clear()


def _mark_engine_ready(engine: str) -> None:
    state = _engine_state(engine)
    state.status = "ready"
    state.error = None
    state.finished_at = time.perf_counter()
    state.ready.set()


def _mark_engine_unloaded(engine: str) -> None:
    """On-demand mode: enabled but not loaded; the next job that needs it loads it."""
    state = _engine_state(engine)
    state.status = "unloaded"
    state.error = None
    state.started_at = None
    state.finished_at = None
    state.ready.clear()


def _mark_engine_failed(engine: str, exc: BaseException) -> None:
    state = _engine_state(engine)
    state.status = "error"
    state.error = str(exc)
    state.finished_at = time.perf_counter()
    state.ready.set()


def _engine_status(engine: str) -> dict[str, Any]:
    state = _engine_state(engine)
    elapsed = None
    if state.started_at is not None:
        end = state.finished_at or time.perf_counter()
        elapsed = round(end - state.started_at, 3)
    return {
        "status": state.status,
        "ready": state.status == "ready",
        "loading_seconds": elapsed,
        **({"error": state.error} if state.error else {}),
    }


def _wait_for_engine_ready(engine: str, *, timeout: float | None = None) -> None:
    if not _engine_enabled(engine):  # type: ignore[arg-type]
        raise HTTPException(status_code=503, detail=f"{engine} backend is disabled")

    state = _engine_state(engine)
    if state.status == "ready":
        return
    if state.status == "disabled":
        raise HTTPException(status_code=503, detail=f"{engine} backend is disabled")
    if state.status == "unloaded":
        raise HTTPException(status_code=503, detail=f"{engine} backend is unloaded")

    if state.status == "loading":
        _LOGGER.info("Waiting for %s backend readiness", engine)
        if not state.ready.wait(timeout=timeout):
            elapsed = time.perf_counter() - state.started_at if state.started_at is not None else None
            elapsed_text = f" after {elapsed:.1f}s" if elapsed is not None else ""
            raise HTTPException(
                status_code=503,
                detail=f"{engine} backend is still loading{elapsed_text}",
            )

    if state.status == "ready":
        return
    if state.status == "error":
        raise HTTPException(status_code=503, detail=f"{engine} backend failed to load: {state.error}")
    raise HTTPException(status_code=503, detail=f"{engine} backend is still loading")


class _EngineHolds:
    """The engines one job (or one backend batch) keeps loaded until it finishes (on-demand mode)."""

    def __init__(self, job: ResidencyJob) -> None:
        self.job = job
        self.engines: set[str] = set()
        self.stack = contextlib.AsyncExitStack()


# The residency groups each operation may use (on-demand admission; see residency.py). Synthesis
# may route to VoxCPM or Sparrow (+ Seed-VC) and times or verbalizes with the aligner.
_OPERATION_CLAIMS: dict[str, tuple[str, ...]] = {
    "synthesize": ("voxcpm", "speech", "aligner"),
    "voice-anchor": ("voxcpm", "aligner"),
    "voice-design": ("voxcpm", "aligner"),
    "transcribe": ("transcribe", "aligner"),
    "force-align": ("aligner",),
    "generate-music": ("media",),
    "videogen": ("media",),
    "videogen-chain-decode": ("media",),
    "imagegen": ("media",),
    "lipsync": ("media",),
    "separate-audio": ("media",),
    "voice-change": ("speech",),
    "gpu-render": ("gpu_render",),
}


_VOXCPM_SYNTHESIS_CLAIM = ("voxcpm", "aligner")
_SPARROW_SYNTHESIS_CLAIM = ("speech", "aligner")


def _synthesis_claim(request_data: dict[str, Any]) -> tuple[str, ...]:
    """The groups one synthesize request may use: its route's, not the whole stack's, so a VoxCPM
    job on an on-demand worker never waits for room for Sparrow. SSML pronunciations on VoxCPM
    without the IPA-text LoRA take the adapter path, which times chunks with Sparrow."""
    try:
        request = SynthesizeRequest.model_validate(request_data)
        model = _resolve_api_model(request.model)
    except (ValidationError, HTTPException):
        return _OPERATION_CLAIMS["synthesize"]  # rejected in the job itself
    if not _request_routes_to_voxcpm(request, model):
        return _SPARROW_SYNTHESIS_CLAIM
    if request.ssml is not None and not _server_config.voxcpm.ipa_text_lora:
        return _OPERATION_CLAIMS["synthesize"]
    return _VOXCPM_SYNTHESIS_CLAIM


_engine_holds: contextvars.ContextVar[_EngineHolds | None] = contextvars.ContextVar("engine_holds", default=None)


@contextlib.asynccontextmanager
async def _engine_hold_scope(claim: Iterable[str] = ()):
    """Engines the body waits for (``_await_engine_ready``) stay loaded until it ends.

    ``claim``: every residency group the body may wait for (``_OPERATION_CLAIMS``); the job is
    admitted once they all fit, so it never waits for memory another job holds. Wrap one job,
    or one backend batch, never several jobs.
    """
    if _residency is None:
        yield
        return
    holds = _EngineHolds(_residency.job(claim))
    token = _engine_holds.set(holds)
    try:
        async with holds.stack:
            yield
    finally:
        _engine_holds.reset(token)


async def _hold_engine(group: str) -> None:
    """On-demand mode: load residency ``group`` if needed and keep it for the current hold scope."""
    holds = _engine_holds.get()
    if holds is None:
        # Not inside a job scope (a direct route): make sure it is loaded; it may be
        # swapped out again once another job needs the memory.
        _LOGGER.warning("%s requested outside an engine hold scope; loading without holding it", group)
        async with _residency.hold(group):
            return
    if group in holds.engines:
        return
    holds.engines.add(group)
    try:
        await holds.stack.enter_async_context(_residency.hold(group, holds.job))
    except BaseException:
        holds.engines.discard(group)
        raise


_member_load_tasks: dict[str, asyncio.Task[None]] = {}


async def _load_group_member(engine: str) -> None:
    """Load one engine of a resident group that the group's load skipped (its model sets were
    still downloading then). Its memory is already in the group's footprint."""
    task = _member_load_tasks.get(engine)
    if task is None or task.done():
        _mark_engine_loading(engine)
        task = asyncio.get_running_loop().create_task(_run_engine_loader(engine, _ENGINE_LOADERS[engine]))
        _member_load_tasks[engine] = task
    await asyncio.shield(task)


async def _await_engine_ready(engine: str, *, timeout: float | None = None) -> None:
    group = _residency_group(engine)
    if _residency is not None and group in SWAPPABLE_ENGINES and _engine_enabled(engine):  # type: ignore[arg-type]
        try:
            await _hold_engine(group)
            if _engine_state(engine).status == "unloaded" and engine not in _deferred_engines:
                await _load_group_member(engine)
        except ChildWorkerDied:
            raise
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"{engine} backend failed to load: {exc}") from exc
    while True:
        try:
            await asyncio.to_thread(_wait_for_engine_ready, engine, timeout=timeout)
            return
        except HTTPException:
            # An engine that failed to load (or whose child died while loading)
            # is retried on the next request instead of staying broken forever.
            if not _engine_reload_due(engine):
                raise
            _schedule_engine_reload(engine)


def _worker_settings_data() -> dict[str, Any]:
    return _server_config.model_dump(mode="json")


def _ensure_speech_worker() -> WorkerProcessClient:
    """The one GPU process hosting Sparrow, Seed-VC, the CTC aligner and the semantic classifier."""
    global _speech_worker
    if _speech_worker is None:
        _speech_worker = WorkerProcessClient(
            name="speech",
            target=speech_worker_main,
            args=(_worker_settings_data(),),
        )
    return _speech_worker


def _ensure_sparrow_worker() -> EngineClient:
    global _sparrow_worker
    if _sparrow_worker is None:
        _sparrow_worker = EngineClient(_ensure_speech_worker(), "sparrow")
    return _sparrow_worker


def _ensure_seed_vc_worker() -> EngineClient:
    global _seed_vc_worker
    if _seed_vc_worker is None:
        _seed_vc_worker = EngineClient(_ensure_speech_worker(), "seed_vc")
    return _seed_vc_worker


def _aligner_client() -> EngineClient:
    return EngineClient(_ensure_speech_worker(), "ctc")


def _semantic_client() -> EngineClient:
    return EngineClient(_ensure_speech_worker(), "semantic")


def _ensure_transcribe_worker() -> WorkerProcessClient:
    """Qwen3-ASR's own GPU process (the ``transcribe`` task)."""
    global _transcribe_worker
    if _transcribe_worker is None:
        _transcribe_worker = WorkerProcessClient(
            name="transcribe",
            target=transcribe_worker_main,
            args=(_worker_settings_data(),),
        )
    return _transcribe_worker


def _media_scratch_root() -> Path:
    root = Path(_server_config.media.scratch_dir)
    return root if root.is_absolute() else PROJECT_ROOT / root


def _media_scratch_dir(prefix: str) -> Path:
    """A directory of its own for one job's result, on the filesystem the runtime renders on."""
    root = _media_scratch_root()
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=root))


def _clear_media_scratch() -> None:
    """Drops what an earlier process left: renders it died on (a whole video would otherwise sit on
    the disk for good) and inputs it staged. Called once as the process starts, before it takes a job,
    so nothing in it is rendering, staged or waiting to be uploaded."""
    shutil.rmtree(_media_scratch_root(), ignore_errors=True)


def _ensure_media_runtime() -> MediaRuntime:
    """YuE2 / Seed-VC / ComfyUI-H3 in their own venv and process (music, videogen, lipsync)."""
    global _media_runtime
    if _media_runtime is None:
        config = _server_config.media
        _media_runtime = MediaRuntime(
            python=config.python,
            runtime_dir=config.runtime_dir,
            gpu=config.gpu,
            ready_timeout_seconds=config.ready_timeout_seconds,
            features=config.features(),
            memory_limit_gb=config.memory_limit_gb,
        )
    return _media_runtime


def gpu_render_problem() -> str | None:
    """Why this machine cannot take gpu-render work (or cannot say yet); None when it can."""
    return _gpu_render.problem if _gpu_render is not None else "not started"


def _start_gpu_render() -> None:
    """Finds out in the background whether Chrome draws on this machine's card."""
    global _gpu_render, _gpu_render_check
    _gpu_render = GpuRender(_server_config.gpu_render)
    _gpu_render_check = asyncio.get_running_loop().create_task(_gpu_render.check())


def _worker_name_to_engines(name: str) -> tuple[str, ...]:
    if name == "speech":
        return ("pipertts", "seed_vc", "aligner")
    if name == "voxcpm":
        return ("voxcpm",)
    if name == "transcribe":
        return ("transcribe",)
    return ()


def _mark_engine_failed_from_child(worker_name: str, exc: BaseException) -> None:
    """Recover from a backend child process that died mid-request.

    The request that hit the dead child fails with its error, and the engine is
    reloaded so the next lease gets a fresh process (with freshly allocated GPU
    memory) instead of a permanently broken backend.
    """
    for engine in _worker_name_to_engines(worker_name):
        if engine not in _engine_load_states or _engine_state(engine).status == "disabled":
            continue
        _LOGGER.error("Backend %s worker died (%s); reloading %s backend", worker_name, exc, engine)
        _schedule_engine_reload(engine)


def _stop_model_workers() -> None:
    global _speech_worker, _sparrow_worker, _seed_vc_worker, _media_runtime
    for worker in (_speech_worker, _transcribe_worker):
        if worker is not None:
            worker.stop()
    if _media_runtime is not None:
        _media_runtime.stop()
    _media_runtime = None
    _speech_worker = None
    _sparrow_worker = None
    _seed_vc_worker = None


def _find_checkpoint(model_dir: Path) -> Path | None:
    """Find the most recent checkpoint in a model directory."""
    if not model_dir.exists():
        return None
    checkpoints = list(model_dir.glob("*.ckpt"))
    if checkpoints:
        checkpoints.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return checkpoints[0]
    return None


def _list_available_models() -> list[str]:
    """List all available models in the data directory."""
    if not DATA_DIR.exists():
        return []
    models = []
    for d in DATA_DIR.iterdir():
        if d.is_dir() and (d / "config.json").exists():
            models.append(d.name)
    return sorted(models)


def _allowed_models() -> list[str]:
    """Configured Sparrow/VITS models."""
    if not _engine_enabled("pipertts"):
        return []
    return _server_config.pipertts.models or _list_available_models()


def _is_model_allowed(model: str) -> bool:
    """Check whether a model is configured for this server."""
    return model in _allowed_models()


def _append_unique(items: list[str], value: str | None) -> None:
    if value and value not in items:
        items.append(value)


def _preloaded_piper_models() -> list[str]:
    """Configured Sparrow/VITS models to make resident at startup."""
    if not _engine_enabled("pipertts"):
        return []

    models: list[str] = []
    for model in _server_config.pipertts.preload_models:
        if not _is_model_allowed(model):
            raise ValueError(f"Preloaded model is not configured for this server: {model}")
        _append_unique(models, model)
    return models


def _get_model_speakers(model: str) -> dict[str, int]:
    """Read a model's native speaker map from config without loading weights."""
    config_path = DATA_DIR / model / "config.json"
    if not config_path.exists():
        raise ValueError(f"Model config not found: {model}")

    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return {str(label): int(sid) for label, sid in (data.get("speaker_id_map") or {}).items()}


def _make_cache_room() -> None:
    """Evict LRU models before loading another complete model stack."""
    limit = _server_config.pipertts.max_models_in_cache
    while len(_inference_cache) >= limit:
        evicted, inference = _inference_cache.popitem(last=False)
        _LOGGER.info("Evicted model from cache: %s", evicted)
        del inference
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _configure_model_voice_adapters(model: str, inference: PiperInference) -> None:
    adapters = {
        name: _resolve_project_path(config.path)
        for name, config in _server_config.pipertts.voice_adapters.items()
        if config.model == model
    }
    if adapters:
        inference.configure_voice_adapters(
            adapters,
            cache_size=_server_config.pipertts.voice_adapter_cache_size,
        )


def _load_model(model: str) -> PiperInference:
    """Load a model (used internally, raises ValueError instead of HTTPException)."""
    if not _engine_enabled("pipertts"):
        raise ValueError("PiperTTS backend is disabled")
    if not _is_model_allowed(model):
        raise ValueError(f"Model is not configured for this server: {model}")

    model_dir = DATA_DIR / model
    config_path = model_dir / "config.json"
    checkpoint_path = _find_checkpoint(model_dir)

    if not config_path.exists():
        raise ValueError(f"Model config not found: {model}")
    if checkpoint_path is None:
        raise ValueError(f"No checkpoint found for model: {model}")

    _make_cache_room()
    _LOGGER.info(
        "Loading Sparrow model model=%s checkpoint=%s config=%s",
        model,
        checkpoint_path,
        config_path,
    )
    started = time.perf_counter()
    try:
        inference = PiperInference(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
        )
        _configure_model_voice_adapters(model, inference)
    except Exception:
        _LOGGER.exception("Failed loading Sparrow model model=%s elapsed=%.2fs", model, time.perf_counter() - started)
        raise
    _inference_cache[model] = inference
    _LOGGER.info(
        "Loaded Sparrow model model=%s speakers=%d elapsed=%.2fs",
        model,
        len(getattr(inference, "speakers", {}) or {}),
        time.perf_counter() - started,
    )
    return inference


class _SparrowInferenceProxy:
    """Parent-process stand-in for a Sparrow model owned by the worker."""

    def __init__(self, model: str, info: dict[str, Any]):
        self.model = model
        self.sample_rate = int(info.get("sample_rate") or 22050)
        self.speakers = dict(info.get("speakers") or {})
        self.use_bert = bool(info.get("use_bert", False))

    def synthesize_batch(
        self,
        texts: list[str],
        *,
        speaker: Any = None,
        batch_size: int = 1,
        neural: bool = True,
        voice_adapter: str | None = None,
        **synth_kwargs: Any,
    ) -> list[np.ndarray]:
        response = _ensure_sparrow_worker().call(
            "synthesize_batch",
            {
                "model": self.model,
                "texts": texts,
                "speaker": speaker,
                "batch_size": batch_size,
                "neural": neural,
                "voice_adapter": voice_adapter,
                "synth_kwargs": synth_kwargs,
            },
        )
        data = response.get("data") or {}
        self.sample_rate = int(data.get("sample_rate") or self.sample_rate)
        return list(data.get("audios") or [])

    def synthesize_span(
        self,
        text: str,
        *,
        speaker: Any = None,
        neural: bool = True,
        voice_adapter: str | None = None,
        **synth_kwargs: Any,
    ) -> np.ndarray:
        response = _ensure_sparrow_worker().call(
            "synthesize_span",
            {
                "model": self.model,
                "text": text,
                "speaker": speaker,
                "neural": neural,
                "voice_adapter": voice_adapter,
                "synth_kwargs": synth_kwargs,
            },
        )
        data = response.get("data") or {}
        self.sample_rate = int(data.get("sample_rate") or self.sample_rate)
        return data.get("audio")

    def synthesize_with_ipa_overrides(
        self,
        text: str,
        overrides: Any,
        *,
        speaker: Any = None,
        neural: bool = True,
        voice_adapter: str | None = None,
        **synth_kwargs: Any,
    ) -> np.ndarray:
        response = _ensure_sparrow_worker().call(
            "synthesize_with_ipa_overrides",
            {
                "model": self.model,
                "text": text,
                "overrides": list(overrides),
                "speaker": speaker,
                "neural": neural,
                "voice_adapter": voice_adapter,
                "synth_kwargs": synth_kwargs,
            },
        )
        data = response.get("data") or {}
        self.sample_rate = int(data.get("sample_rate") or self.sample_rate)
        return data.get("audio")

    def predict_ipa_override_timestamps(
        self,
        text: str,
        overrides: Any,
        *,
        speaker: Any = None,
        neural: bool = True,
        voice_adapter: str | None = None,
        **synth_kwargs: Any,
    ) -> list[dict]:
        response = _ensure_sparrow_worker().call(
            "predict_ipa_override_timestamps",
            {
                "model": self.model,
                "text": text,
                "overrides": list(overrides),
                "speaker": speaker,
                "neural": neural,
                "voice_adapter": voice_adapter,
                "synth_kwargs": synth_kwargs,
            },
        )
        data = response.get("data") or {}
        return list(data.get("timestamps") or [])


def _get_inference(model: str) -> PiperInference:
    """Get a Sparrow model, loading it on demand when necessary."""
    if not _engine_enabled("pipertts"):
        raise HTTPException(status_code=503, detail="PiperTTS backend is disabled")
    _wait_for_engine_ready("pipertts")
    if _sparrow_worker is not None:
        if model in _sparrow_model_info:
            return _SparrowInferenceProxy(model, _sparrow_model_info[model])
        if _is_model_allowed(model):
            config_path = DATA_DIR / model / "config.json"
            if not config_path.exists():
                raise HTTPException(status_code=503, detail=f"Model config not found: {model}")
            with config_path.open("r", encoding="utf-8") as handle:
                model_config = json.load(handle)
            return _SparrowInferenceProxy(
                model,
                {
                    "sample_rate": (model_config.get("audio") or {}).get("sample_rate", 22050),
                    "speakers": model_config.get("speaker_id_map") or {},
                },
            )
        raise HTTPException(status_code=404, detail=f"Model is not configured for this server: {model}")
    if model in _inference_cache:
        inference = _inference_cache.pop(model)
        _inference_cache[model] = inference
        return inference
    if _is_model_allowed(model):
        return _load_model(model)
    raise HTTPException(status_code=404, detail=f"Model is not configured for this server: {model}")


def _preload_models(models: list[str], *, strict: bool = False) -> None:
    """Preload specified models into the cache."""
    errors: list[str] = []
    for model in models:
        if model in _inference_cache:
            _LOGGER.info("Model already loaded: %s", model)
            continue
        _LOGGER.info("Preloading model: %s", model)
        try:
            _load_model(model)
            _LOGGER.info("Loaded model: %s", model)
        except ValueError as e:
            message = f"{model}: {e}"
            if strict:
                errors.append(message)
            else:
                _LOGGER.warning("Failed to preload model %s: %s", model, e)
    if errors:
        raise RuntimeError("Failed to preload Sparrow models: " + "; ".join(errors))


def _preload_piper_text_models() -> None:
    """Load Sparrow text-side runtime models required by normal synthesis."""
    semantic_count = 0
    for inference in _inference_cache.values():
        if getattr(inference, "use_bert", False):
            inference.warmup_semantic()
            semantic_count += 1

    device = _server_config.pipertts.text_preprocessor_device

    from ..piper.heteronym import get_resolver

    resolver = get_resolver(device=device)
    resolver.load()

    try:
        from ..piper.context_replacer import get_replacer
        replacer = get_replacer(device=device)
        replacer.load()
        _LOGGER.info("Loaded context replacer")
    except FileNotFoundError:
        _LOGGER.info("Context replacement rules or semantic classifier not found, skipping")
    except Exception:
        _LOGGER.debug("Context replacer not available", exc_info=True)

    _LOGGER.info(
        "Loaded Sparrow text models semantic_models=%d heteronym_device=%s",
        semantic_count,
        device,
    )


def _build_speaker_routes(model_priority: list[str]) -> dict[str, tuple[str, Optional[int]]]:
    """Build speaker routing table based on model priority.

    For each speaker, the first model in the priority list that has that speaker wins.
    Uses model_config overrides first, then falls back to model config metadata.
    """
    routes: dict[str, tuple[str, Optional[int]]] = {}

    for model_name in model_priority:
        if not _is_model_allowed(model_name):
            raise RuntimeError(f"Model {model_name!r} is in priority list but not configured for this server")

        # Check for config override first (useful for single-speaker models with empty labels)
        model_cfg = _server_config.pipertts.model_config_overrides.get(model_name)
        if model_cfg and model_cfg.speakers:
            for speaker, speaker_id in model_cfg.speakers.items():
                if speaker not in routes:
                    routes[speaker] = (model_name, speaker_id)
                    _LOGGER.debug("Routing speaker '%s' -> model '%s' (id=%s) [config override]", speaker, model_name, speaker_id)
        else:
            # Use model's native speaker map
            speakers = _get_model_speakers(model_name)

            for speaker, speaker_id in speakers.items():
                if speaker and speaker not in routes:  # Skip empty speaker labels
                    routes[speaker] = (model_name, speaker_id)
                    _LOGGER.debug("Routing speaker '%s' -> model '%s' (id=%d)", speaker, model_name, speaker_id)

    return routes


def _resolve_speaker_and_model(input_speaker: str | None, *, explicit: bool = False) -> tuple[str | None, str]:
    """Resolve speaker to actual speaker label and model name.

    Simple two-step lookup:
    1. Check lang_speaker_map for alias resolution (e.g., "en-US" → "en")
    2. Check speaker_routes for model selection

    Returns (speaker, model_name).

    If ``explicit`` is True, unresolved speakers/locales are rejected with 400.
    """
    if input_speaker is None:
        return None, _server_config.pipertts.default_model

    # Step 1: Resolve alias through lang_speaker_map
    normalized = _normalize_locale_with_region(input_speaker)
    speaker = _lang_speaker_map.get(normalized, normalized)

    # Step 2: Find model in speaker_routes
    if speaker in _speaker_routes:
        model_name, _ = _speaker_routes[speaker]
        return speaker, model_name

    if explicit:
        supported = sorted(set(_speaker_routes.keys()) | set(_lang_speaker_map.keys()))
        if not supported:
            detail = f"Unsupported speaker or locale {input_speaker!r}; no Piper speakers are available"
        else:
            detail = (
                f"Unsupported speaker or locale {input_speaker!r}; "
                f"supported speakers/locales: {supported}"
            )
        raise HTTPException(status_code=400, detail=detail)

    # Fallback to default model
    return speaker, _server_config.pipertts.default_model


def _validate_language_speaker_routes() -> None:
    """Fail startup when a configured locale points at no loaded Sparrow speaker."""
    unresolved = sorted(
        {
            speaker
            for speaker in _lang_speaker_map.values()
            if speaker not in _speaker_routes
        }
    )
    if unresolved:
        raise RuntimeError(
            "PiperTTS lang_speaker_map contains unresolved speakers: "
            + ", ".join(unresolved)
        )


def _synthesize_multilingual(
    text: str,
    primary_speaker: Optional[str] = None,
    language_hint: Optional[str] = None,
    forced_language: Optional[str] = None,
    noise_scale: Optional[float] = None,
    length_scale: Optional[float] = None,
    noise_w: Optional[float] = None,
    sdp_ratio: Optional[float] = None,
    neural: bool = True,
) -> tuple[np.ndarray, int]:
    """Synthesize multilingual text using multiple models.

    Args:
        text: Text to synthesize.
        primary_speaker: If set, use this speaker for segments matching its base language
                        (e.g., "en-GB" applies to "en" segments only).
        language_hint: Preferred locale for ambiguous same-script text.
        forced_language: If set, force the whole text to this locale.

    Returns (audio, sample_rate).
    """
    if forced_language is not None:
        _resolve_forced_language(forced_language)

    synth_kwargs = {}
    if noise_scale is not None:
        synth_kwargs["noise_scale"] = noise_scale
    if length_scale is not None:
        synth_kwargs["length_scale"] = length_scale
    if noise_w is not None:
        synth_kwargs["noise_w"] = noise_w
    if sdp_ratio is not None:
        synth_kwargs["sdp_ratio"] = sdp_ratio

    # First pass: compute routing plan
    routing_plan, _ = _plan_text_segments(
        text,
        primary_speaker,
        language_hint=language_hint,
        forced_language=forced_language,
        validate_primary_speaker=primary_speaker is not None,
    )

    _LOGGER.info("Multilingual routing: %s", json.dumps([
        {**p, "text": p["text"][:50] + ("..." if len(p["text"]) > 50 else "")}
        for p in routing_plan
    ], ensure_ascii=False))

    # Second pass: synthesize, expanding each segment into phoneme-window pieces
    routing_plan = _sparrow_chunk_segments(routing_plan)
    audio_parts: list[np.ndarray] = []
    sample_rate = 22050

    for plan in routing_plan:
        seg_text = plan["text"]
        speaker = plan["speaker"]
        model_name = plan["model"]

        inference = _get_inference(model_name)
        sample_rate = inference.sample_rate

        internal_speaker = _resolve_internal_speaker(model_name, speaker, inference)

        audio = inference.synthesize_span(seg_text, speaker=internal_speaker, neural=neural, **synth_kwargs)
        audio_parts.append(audio)

    if not audio_parts:
        return np.array([], dtype=np.int16), sample_rate

    if len(audio_parts) == 1:
        return audio_parts[0], sample_rate

    return np.concatenate(audio_parts, axis=0), sample_rate


def _configured_root_voice_for_voice_id(voice_id: str | None) -> RootVoiceConfig | None:
    if not voice_id:
        return None
    for config in _server_config.pipertts.root_voices.values():
        if config.voice_id == voice_id:
            return config
    return None


def _configured_voice_language(voice_id: str | None, language: str | None) -> str | None:
    """Resolve the configured default locale of a locale-specific root voice."""
    if language is not None:
        return language
    root_voice = _configured_root_voice_for_voice_id(voice_id)
    if root_voice and root_voice.languages and len(root_voice.languages) == 1:
        return root_voice.languages[0]
    return None


def _explicit_language(language: str | None, language_override: bool) -> str | None:
    """Return the locale only when the caller explicitly requested it."""
    return language if language_override else None


def _default_root_voice() -> RootVoiceConfig | None:
    for config in _server_config.pipertts.root_voices.values():
        if config.languages is None:
            return config
    return None


def _root_voice_can_synthesize_language(config: RootVoiceConfig, language: str | None) -> bool:
    if config.languages is None:
        return True
    if language is None:
        return False

    normalized = _normalize_locale_with_region(language)
    base_language = _get_base_language(normalized)

    for config_language in config.languages:
        config_language = _normalize_locale_with_region(config_language)
        config_base_language = _get_base_language(config_language)
        if "-" in config_language:
            if normalized == config_language or normalized == config_base_language:
                return True
        elif base_language == config_base_language:
            return True

    return False


def _build_synthesis_capabilities() -> SynthesisCapabilitiesResponse:
    locales = {
        locale
        for locale in _supported_sparrow_locales()
        if _is_supported_sparrow_locale(locale)
    }
    locales.update(_server_config.voxcpm.supported_languages)
    locales.update(_server_config.voxcpm.default_locales)
    locales.update(_server_config.voxcpm.locale_loras)
    return SynthesisCapabilitiesResponse(
        locales=sorted(locales),
        rootVoiceIds=sorted(
            config.voice_id for config in _server_config.pipertts.root_voices.values()
        ),
    )


def _synth_kwargs_from_request(request: SynthesizeRequest | BatchSynthesizeInputItem | _SharedBatchSynthesizeRequest) -> dict[str, float]:
    synth_kwargs: dict[str, float] = {}
    if request.options is None:
        return synth_kwargs
    if request.options.acoustic_noise_scale is not None:
        synth_kwargs["noise_scale"] = request.options.acoustic_noise_scale
    if request.options.length_scale is not None:
        synth_kwargs["length_scale"] = request.options.length_scale
    if request.options.duration_noise_scale is not None:
        synth_kwargs["noise_w"] = request.options.duration_noise_scale
    if request.options.duration_sdp_ratio is not None:
        synth_kwargs["sdp_ratio"] = request.options.duration_sdp_ratio
    return synth_kwargs


def _seed_vc_reference_id(reference_url: str) -> str:
    identity = reference_url
    return f"synthesize-sample-{hashlib.sha256(identity.encode()).hexdigest()[:16]}"


def _seed_vc_chunk_batch_size(backend: _SeedVCBackend) -> int:
    return max(1, int(backend.settings.max_chunk_batch_size))


def _assemble_pcm_item_audio(parts: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, int]:
    """Concatenate audio parts with different rates/dtypes into one pcm16 array.

    Generated parts may mix int16 (Sparrow/VITS decodes) with float32 in
    [-1, 1] (Seed-VC output decoded from WAV). ``np.concatenate`` promotes the
    dtype while keeping the raw magnitude values, so a later re-encode of the
    promoted float array double-scales the int16 parts into a saturated wall.
    Normalize every part to pcm16 (float parts scaled by their [-1, 1] range)
    before concatenating at the first part's sample rate.
    """
    target_rate = parts[0][1]
    normalized = [
        _audio_to_pcm16(_resample_audio(audio, source_rate, target_rate))
        for audio, source_rate in parts
    ]
    return np.concatenate(normalized, axis=0), target_rate


async def _fetch_recording(url: str, dest: Path) -> Path:
    """A recording of the user's for the voice changer, fetched to ``dest``."""
    try:
        return await fetch_to_file(
            url, dest, MAX_DUB_INPUT_BYTES, url_name="audio_url", timeout_seconds=DOWNLOAD_TIMEOUT_SECONDS
        )
    except DownloadError as exc:
        raise InferenceOperationError(exc.status_code, str(exc)) from exc


async def _fetch_song(url: str, scratch: Path) -> Path:
    """A song of the user's for the voice changer, as the WAV the media runtime reads."""
    source = await _fetch_recording(url, scratch / "song-input")
    try:
        return await asyncio.to_thread(decode_song, source, scratch / "song-input.wav")
    except VoiceChangeInputError as exc:
        raise InferenceOperationError(400, str(exc)) from exc
    finally:
        source.unlink(missing_ok=True)


async def _convert_generated_audio_to_sample_batch(
    *,
    source_audios: list[np.ndarray],
    source_sample_rates: list[int],
    reference_url: str,
    output_format: Literal["wav", "mp3"],
) -> tuple[list[tuple[bytes, float]], int]:
    await _await_engine_ready("seed_vc")
    backend = _get_seed_vc_backend()
    sample_request = SeedVCRequest(
        audio="",
        reference_url=reference_url,
        id=_seed_vc_reference_id(reference_url),
        style="general",
        intensity=1.0,
    )
    reference_path = await backend._fetch_sample(sample_request)
    vc_source_rate = backend.sample_rate
    vc_source_audios = [
        _resample_audio(audio, source_rate, vc_source_rate)
        for audio, source_rate in zip(source_audios, source_sample_rates)
    ]
    vc_started = time.perf_counter()
    _log_synthesize_batch_stage(
        "seed_vc_sample_batch_start",
        count=len(vc_source_audios),
        reference_url=reference_url,
        output_format=output_format,
        source_sample_rates=source_sample_rates,
    )
    converted = await asyncio.to_thread(
        backend.convert_generated_audio_reference_batch,
        vc_source_audios,
        vc_source_rate,
        reference_path,
        None,
        output_format,
        _seed_vc_chunk_batch_size(backend),
    )
    _log_synthesize_batch_stage(
        "seed_vc_sample_batch_done",
        count=len(converted),
        wall_seconds=round(time.perf_counter() - vc_started, 6),
        output_sample_rate=backend.sample_rate,
    )
    return converted, backend.sample_rate


def _resolve_internal_speaker(model_name: str, speaker: str | None, inference: PiperInference) -> str | None:
    if speaker is None or not str(speaker).strip() or str(speaker).lower() == "und":
        return None
    model_cfg = _server_config.pipertts.model_config_overrides.get(model_name)
    if model_cfg and speaker in model_cfg.speakers:
        return None if model_cfg.speakers[speaker] is None else speaker
    if speaker in inference.speakers:
        return speaker
    raise HTTPException(status_code=500, detail=f"Speaker {speaker!r} is not available in loaded model {model_name!r}")


def _plan_text_segments(
    text: str,
    primary_speaker: str | None,
    language_hint: str | None = None,
    forced_language: str | None = None,
    *,
    validate_primary_speaker: bool = False,
) -> tuple[list[dict[str, Any]], set[str]]:
    if forced_language is not None:
        forced_locale, forced_speaker, forced_model = _resolve_forced_language(forced_language)
        source_start = len(text) - len(text.lstrip())
        source_end = len(text.rstrip())
        segment_text = text[source_start:source_end]
        segments: list[dict[str, Any]] = []
        if segment_text:
            segments.append({
                "lang": forced_locale,
                "speaker": forced_speaker,
                "model": forced_model,
                "text": segment_text,
                "source_start": source_start,
                "source_end": source_end,
            })
        return segments, {forced_locale}

    result = _split_multilingual_text(text, language_hint)
    main_lang = result.effective_main_language(language_hint or "en-us")
    primary_lang = _get_base_language(primary_speaker) if primary_speaker else None
    if primary_speaker is not None and validate_primary_speaker:
        _resolve_speaker_and_model(primary_speaker, explicit=True)

    segments = []
    languages: set[str] = set()

    for segment in result.segments:
        source_start = int(segment.start)
        source_end = int(segment.end)
        while source_start < source_end and text[source_start].isspace():
            source_start += 1
        while source_end > source_start and text[source_end - 1].isspace():
            source_end -= 1
        segment_text = text[source_start:source_end]
        if not segment_text:
            continue
        detected_language = (segment.language if segment.language and segment.language != "und" else main_lang) or "en"
        language = _routable_detected_language(detected_language, main_lang)
        languages.add(language)
        if primary_speaker and _get_base_language(language) == primary_lang:
            speaker, model_name = _resolve_speaker_and_model(
                primary_speaker,
                explicit=validate_primary_speaker,
            )
        else:
            speaker, model_name = _resolve_speaker_and_model(language)
        segments.append(
            {
                "lang": language,
                "speaker": speaker,
                "model": model_name,
                "text": segment_text,
                "source_start": source_start,
                "source_end": source_end,
            }
        )

    return segments, languages or {main_lang}


async def synthesize_configured_voice_batch(request: _SharedBatchSynthesizeRequest) -> BatchSynthesizeResponse:
    if request.voice_id is None:
        raise HTTPException(status_code=400, detail="voice_id is required for root voice synthesis")

    root_voice = _configured_root_voice_for_voice_id(request.voice_id)
    if root_voice is None:
        raise HTTPException(status_code=400, detail=f"Voice {request.voice_id!r} is not a Sparrow root voice")

    if not _engine_enabled("pipertts"):
        raise HTTPException(status_code=503, detail="PiperTTS backend is disabled")

    texts = [text.strip() for text in request.texts]
    if any(not text for text in texts):
        raise HTTPException(status_code=400, detail="all texts must be non-empty")

    await _await_engine_ready("pipertts")
    forced_language = _resolve_sparrow_forced_language(
        _explicit_language(request.language, request.language_override)
    )

    primary_speaker: str | None = (
        forced_language
        if forced_language is not None
        else root_voice.speaker if root_voice is not None else None
    )
    started = time.perf_counter()
    synth_kwargs = _synth_kwargs_from_request(request)
    item_segments: list[list[dict[str, Any]]] = []
    segment_groups: OrderedDict[
        tuple[str, str | None], list[dict[str, Any]]
    ] = OrderedDict()

    for item_idx, text in enumerate(texts):
        segments, _ = _plan_text_segments(
            text,
            primary_speaker,
            language_hint=request.language,
            forced_language=forced_language,
            validate_primary_speaker=False,
        )
        for segment in segments:
            segment["voice_adapter"] = None
        if root_voice is not None:
            for segment in segments:
                if _root_voice_can_synthesize_language(root_voice, segment["lang"]):
                    if root_voice.speaker is not None:
                        segment["speaker"] = root_voice.speaker
                    segment["model"] = root_voice.model
                    segment["voice_adapter"] = root_voice.adapter
                    segment["voice_conversion"] = False
                else:
                    # The voice cannot speak this language: the segment is
                    # synthesized with the generic speaker and converted to
                    # the voice afterwards with Seed-VC (see convert step).
                    segment["voice_conversion"] = True
        pieces = _sparrow_chunk_segments(segments)
        item_segments.append(pieces)
        for segment_idx, segment in enumerate(pieces):
            record = {**segment, "item_idx": item_idx, "segment_idx": segment_idx}
            group_key = (segment["model"], segment["voice_adapter"])
            segment_groups.setdefault(group_key, []).append(record)

    _log_synthesize_batch_stage(
        "configured_voice_routing",
        voice_id=request.voice_id,
        forced_language=forced_language,
        root_voice=bool(root_voice),
        root_voice_id=root_voice.voice_id if root_voice is not None else None,
        root_voice_model=root_voice.model if root_voice is not None else None,
        root_voice_speaker=root_voice.speaker if root_voice is not None else None,
        root_voice_languages=root_voice.languages if root_voice is not None else None,
        primary_speaker=primary_speaker,
        item_count=len(texts),
        item_segment_counts=[len(segments) for segments in item_segments],
        convert_indices=[
            [int(record["item_idx"]), int(record["segment_idx"])]
            for records in segment_groups.values()
            for record in records
            if record.get("voice_conversion")
        ],
        model_groups=[
            {
                "model": model_name,
                "voice_adapter": voice_adapter,
                "segment_count": len(records),
                "item_indices": sorted({int(record["item_idx"]) for record in records}),
                "speakers": sorted({str(record["speaker"]) for record in records}),
                "languages": sorted({str(record["lang"]) for record in records}),
            }
            for (model_name, voice_adapter), records in segment_groups.items()
        ],
    )

    generated_segments: list[list[tuple[np.ndarray, int] | None]] = [
        [None for _ in segments]
        for segments in item_segments
    ]

    for (model_name, voice_adapter), records in segment_groups.items():
        inference = _get_inference(model_name)
        model_sample_rate = inference.sample_rate
        batch_texts = [record["text"] for record in records]
        batch_speakers = [
            _resolve_internal_speaker(model_name, record["speaker"], inference)
            for record in records
        ]
        batch_started = time.perf_counter()
        _log_synthesize_batch_stage(
            "sparrow_batch_start",
            pipeline="configured_voice",
            voice_id=request.voice_id,
            model=model_name,
            voice_adapter=voice_adapter,
            item_count=len(texts),
            segment_count=len(batch_texts),
            batch_size=len(batch_texts),
            speakers=sorted({str(speaker) for speaker in batch_speakers}),
            neural=request.neural,
            synth_kwargs=synth_kwargs,
        )
        batch_audios = await _synthesize_sparrow_batch(
            inference,
            batch_texts,
            speaker=batch_speakers,
            neural=request.neural,
            voice_adapter=voice_adapter,
            **synth_kwargs,
        )
        audio_seconds = sum(float(len(audio)) / model_sample_rate for audio in batch_audios) if model_sample_rate else 0.0
        elapsed = time.perf_counter() - batch_started
        _log_synthesize_batch_stage(
            "sparrow_batch_done",
            pipeline="configured_voice",
            voice_id=request.voice_id,
            model=model_name,
            voice_adapter=voice_adapter,
            output_count=len(batch_audios),
            audio_seconds=round(audio_seconds, 6),
            wall_seconds=round(elapsed, 6),
            rtf=round(elapsed / audio_seconds, 6) if audio_seconds else 0.0,
            sample_rate=model_sample_rate,
        )
        for record, audio in zip(records, batch_audios):
            generated_segments[record["item_idx"]][record["segment_idx"]] = (audio, model_sample_rate)

    # Segments whose language the root voice cannot speak were synthesized
    # with the generic speaker; convert them to the voice with Seed-VC.
    convert_records = [
        record
        for records in segment_groups.values()
        for record in records
        if record.get("voice_conversion")
    ]
    if convert_records:
        if request.reference_url is None:
            _LOGGER.warning(
                "Skipping Seed-VC voice conversion for %d Sparrow segment(s): no reference_url",
                len(convert_records),
            )
        elif not _engine_enabled("seed_vc"):
            _LOGGER.warning(
                "Skipping Seed-VC voice conversion for %d Sparrow segment(s): seed_vc engine disabled",
                len(convert_records),
            )
        else:
            convert_started = time.perf_counter()
            converted_batch, _backend_rate = await _convert_generated_audio_to_sample_batch(
                source_audios=[
                    generated_segments[int(record["item_idx"])][int(record["segment_idx"])][0]
                    for record in convert_records
                ],
                source_sample_rates=[
                    generated_segments[int(record["item_idx"])][int(record["segment_idx"])][1]
                    for record in convert_records
                ],
                reference_url=request.reference_url,
                output_format="wav",
            )
            for record, (audio_bytes, _size) in zip(convert_records, converted_batch, strict=True):
                audio, audio_rate = _decode_wav_bytes(audio_bytes)
                generated_segments[int(record["item_idx"])][int(record["segment_idx"])] = (
                    audio,
                    audio_rate,
                )
            _maybe_cleanup_gpu()
            _log_synthesize_batch_stage(
                "configured_voice_seed_vc_done",
                voice_id=request.voice_id,
                reference_url=request.reference_url,
                segment_count=len(convert_records),
                wall_seconds=round(time.perf_counter() - convert_started, 6),
            )

    item_audios: list[np.ndarray] = []
    item_source_sample_rates: list[int] = []
    for item_idx, segments in enumerate(generated_segments):
        parts = [segment for segment in segments if segment is not None]
        if not parts:
            item_audios.append(np.zeros(0, dtype=np.int16))
            item_source_sample_rates.append(22050)
        elif len(parts) == 1:
            audio, source_rate = parts[0]
            item_audios.append(audio)
            item_source_sample_rates.append(source_rate)
        else:
            # Different-script segments keep their own detected language; the
            # converted (Seed-VC) parts arrive as float32 in [-1, 1] while the
            # native Sparrow parts are int16. Normalize before concatenating.
            audio, rate = _assemble_pcm_item_audio(parts)
            item_audios.append(audio)
            item_source_sample_rates.append(rate)

    encoded_items: list[bytes | None] = [None for _ in item_audios]
    item_sample_rates = list(item_source_sample_rates)
    item_audio_seconds = [
        (float(len(audio)) / item_sample_rates[idx] if item_sample_rates[idx] else 0.0)
        for idx, audio in enumerate(item_audios)
    ]

    for idx, audio in enumerate(item_audios):
        if encoded_items[idx] is not None:
            continue
        encoded_items[idx] = (
            _audio_to_mp3_bytes(audio, item_source_sample_rates[idx])
            if request.format == "mp3"
            else _audio_to_wav_bytes(audio, item_source_sample_rates[idx])
        )

    items: list[BatchSynthesizeItem] = []
    audio_seconds_total = 0.0
    for text, audio_bytes, item_sample_rate, audio_seconds in zip(texts, encoded_items, item_sample_rates, item_audio_seconds):
        audio_seconds_total += audio_seconds
        items.append(
            BatchSynthesizeItem(
                text=text,
                audio_base64=base64.b64encode(audio_bytes or b"").decode("ascii"),
                sample_rate=item_sample_rate,
                audio_seconds=audio_seconds,
            )
        )

    wall_seconds = time.perf_counter() - started
    response = BatchSynthesizeResponse(
        items=items,
        count=len(items),
        model=_public_model_name(root_voice.model) if root_voice is not None else PUBLIC_SPARROW_MODEL,
        speaker=primary_speaker,
        wall_seconds=wall_seconds,
        audio_seconds_total=audio_seconds_total,
        rtf=(wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
    )
    return response


async def _synthesize_configured_voice(request: SynthesizeRequest) -> Response:
    if not request.text:
        raise HTTPException(status_code=400, detail="text is required for voice-id synthesis")
    batch_result = await synthesize_configured_voice_batch(
        _SharedBatchSynthesizeRequest(
            texts=[request.text],
            seeds=[request.seed],
            voice_id=request.voice_id,
            reference_url=request.reference_url,
            reference_language=request.reference_language,
            language=request.language,
            language_override=request.language_override,
            voxcpm_loras=tuple(request.voxcpm_loras),
            options=request.options,
            format=request.format,
            neural=request.neural,
        )
    )
    audio_bytes = base64.b64decode(batch_result.items[0].audio_base64)
    media_type = "audio/mpeg" if request.format == "mp3" else "audio/wav"
    return _binary_response(audio_bytes, media_type)


def _decode_wav_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, dtype=np.float32)
    else:
        audio = audio[:, 0]
    return audio.astype(np.float32, copy=False), int(sample_rate)


def _ssml_language_plan(
    text: str,
    language_hint: str | None,
    forced_language: str | None,
) -> tuple[str, list[CtcLanguageSpan]]:
    if forced_language:
        language = _normalize_locale_with_region(forced_language)
        return language, [CtcLanguageSpan(0, len(text), language)]

    result = _split_multilingual_text(text, language_hint)
    main_language = result.effective_main_language(language_hint or "en-us")
    spans: list[CtcLanguageSpan] = []
    cursor = 0

    def append_span(start: int, end: int, language: str) -> None:
        if end <= start:
            return
        if spans and spans[-1].source_end == start and spans[-1].language == language:
            previous = spans[-1]
            spans[-1] = CtcLanguageSpan(previous.source_start, end, language)
        else:
            spans.append(CtcLanguageSpan(start, end, language))

    for segment in sorted(result.segments, key=lambda item: item.start):
        if segment.start > cursor:
            append_span(cursor, segment.start, main_language)
        detected = segment.language if segment.language and segment.language != "und" else main_language
        language = _routable_detected_language(detected, main_language)
        append_span(segment.start, segment.end, language)
        cursor = max(cursor, segment.end)
    if cursor < len(text):
        append_span(cursor, len(text), main_language)
    if not spans:
        spans = [CtcLanguageSpan(0, len(text), main_language)]
    return main_language, spans


async def _align_words(
    text: str,
    audio: np.ndarray,
    sample_rate: int,
    language_hint: str | None,
    forced_language: str | None,
) -> list[dict[str, Any]]:
    """When each word of ``text`` is said in ``audio``, by the CTC aligner.

    Timings are never worth failing a take over: when the aligner can't time the
    text (junk text, a take that can't say it, an aligner error), the words are
    spread over the audio by their length (``_estimated_word_timestamps``). Only a
    dead aligner process (or one that never loads) propagates, so the job is retried.
    """
    await _await_engine_ready("aligner")
    try:
        language, language_spans = _ssml_language_plan(
            text,
            language_hint,
            forced_language,
        )
        response = await asyncio.to_thread(
            _aligner_client().call,
            "align_words",
            {
                "text": text,
                "audio": audio,
                "sample_rate": sample_rate,
                "language": language,
                "language_spans": language_spans,
            },
        )
        result = response.get("data") or {}
        if not result.get("valid"):
            if result.get("reason") == "empty_transcript":
                # Nothing in the text tokenizes as a word (punctuation-only or
                # symbol-only), so there is no word to align. The audio was still
                # synthesized: there are no word timings (SSML pauses go on the
                # audio boundaries) instead of failing the whole task.
                return []
            raise ValueError(f"aligner: {result.get('reason') or 'unknown error'}")
        if not result.get("word_timestamps"):
            raise ValueError("aligner returned no word timestamps")
        return list(result["word_timestamps"])
    except ChildWorkerDied:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        words = _estimated_word_timestamps(text, audio, sample_rate)
        _LOGGER.warning(
            "Word alignment failed (%s); estimated %d words over %.2f s of audio",
            exc,
            len(words),
            len(audio) / sample_rate if sample_rate else 0.0,
        )
        return words


_ESTIMATE_FRAME_SECONDS = 0.02
_ESTIMATE_QUIET_DB = 40.0


def _estimated_word_timestamps(
    text: str,
    audio: np.ndarray,
    sample_rate: int,
) -> list[dict[str, Any]]:
    """Words of ``text`` spread over the voiced part of ``audio`` by their length.

    The fallback when the aligner can't time a take: each word (a run between
    spaces, or one CJK character) gets a share of the time from the first to the
    last frame within 40 dB of the loudest, in proportion to its characters.
    """
    spans = [match.span() for match in _TIMESTAMP_TOKEN_RE.finditer(text)]
    if not spans:
        return []
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration = len(samples) / sample_rate if sample_rate else 0.0
    start, end = 0.0, duration
    frame = max(1, int(sample_rate * _ESTIMATE_FRAME_SECONDS))
    frames = len(samples) // frame
    if frames:
        rms = np.sqrt(np.mean(samples[: frames * frame].reshape(frames, frame) ** 2, axis=1))
        loud = np.flatnonzero(rms > rms.max() * 10 ** (-_ESTIMATE_QUIET_DB / 20)) if rms.max() > 0 else []
        if len(loud):
            start = float(loud[0]) * frame / sample_rate
            end = float(loud[-1] + 1) * frame / sample_rate
    weights = np.array([span_end - span_start for span_start, span_end in spans], dtype=np.float64)
    edges = start + (end - start) * np.concatenate([[0.0], np.cumsum(weights) / weights.sum()])
    return [
        {
            "text": text[span_start:span_end],
            "start_seconds": float(edges[index]),
            "end_seconds": float(edges[index + 1]),
            "source_start": span_start,
            "source_end": span_end,
        }
        for index, (span_start, span_end) in enumerate(spans)
    ]


def _language_at_source_position(
    text: str,
    position: int,
    language_hint: str | None,
    forced_language: str | None,
) -> str:
    if forced_language:
        return _normalize_locale_with_region(forced_language)
    result = _split_multilingual_text(text, language_hint)
    main_language = result.effective_main_language(language_hint or "en-us")
    for segment in result.segments:
        if segment.start <= position < segment.end:
            detected = segment.language if segment.language and segment.language != "und" else main_language
            return _routable_detected_language(detected, main_language)
    return main_language


def _resolve_sparrow_forced_language(language: str | None) -> str | None:
    if language is None:
        return None

    forced_language, _speaker, _model = _resolve_forced_language(language)
    return forced_language


def _ssml_sparrow_route(
    request: SynthesizeRequest,
    text: str,
    operation: PronunciationOperation,
    resolved_model: str | None,
) -> tuple[str | None, str]:
    forced_language = _explicit_language(
        request.language,
        request.language_override,
    )
    language = _language_at_source_position(
        text,
        operation.start,
        request.language,
        forced_language,
    )
    _locale, speaker, model_name = _resolve_forced_language(language)
    root_voice = _configured_root_voice_for_voice_id(request.voice_id)
    if root_voice is not None:
        if _root_voice_can_synthesize_language(root_voice, language):
            return root_voice.speaker or speaker, root_voice.model
    if resolved_model and resolved_model not in {
        PUBLIC_SPARROW_MODEL,
        _server_config.voxcpm.model_id,
    }:
        return None, resolved_model
    return speaker, model_name


def _voice_request_routes_to_voxcpm(
    *,
    voice_id: str | None,
    reference_url: str | None,
    language: str | None,
    model: str | None,
    reference_language: str | None = None,
) -> bool:
    if reference_url is None:
        return False

    # An explicit public model selects the backend. Capability-based routing is
    # only used when the client leaves model unset.
    if model is not None:
        return _is_voxcpm_model(model)

    effective_language = _configured_voice_language(voice_id, language)
    normalized_language = _normalize_locale_with_region(effective_language or "en")
    base_language = _get_base_language(normalized_language)
    if base_language not in {
        _get_base_language(item)
        for item in _server_config.voxcpm.supported_languages
    }:
        return False

    # A bare language selects VoxCPM's normal accent for that language. A full
    # locale must be one VoxCPM can actually honor: its configured default
    # locale, an adapter-backed locale, or the accent already in the reference.
    if "-" not in normalized_language:
        return True
    if normalized_language in {
        _normalize_locale_with_region(item)
        for item in _server_config.voxcpm.default_locales
    }:
        return True
    if normalized_language in {
        _normalize_locale_with_region(item)
        for item in _server_config.voxcpm.locale_loras
    }:
        return True
    return bool(
        reference_language
        and normalized_language == _normalize_locale_with_region(reference_language)
    )


def _request_routes_to_voxcpm(
    request: SynthesizeRequest,
    resolved_model: str | None,
) -> bool:
    return _voice_request_routes_to_voxcpm(
        voice_id=request.voice_id,
        reference_url=request.reference_url,
        language=request.language,
        model=resolved_model,
        reference_language=request.reference_language,
    )


def _request_routes_to_seed_vc(
    request: SynthesizeRequest,
    resolved_model: str | None,
) -> bool:
    if request.reference_url is None or _request_routes_to_voxcpm(request, resolved_model):
        return False

    return _voice_reference_requires_seed_vc(
        voice_id=request.voice_id,
        reference_url=request.reference_url,
        language=request.language,
    )


def _voice_reference_requires_seed_vc(
    *,
    voice_id: str | None,
    reference_url: str | None,
    language: str | None,
) -> bool:
    """Return whether Sparrow output must be converted to the requested voice."""
    if reference_url is None:
        return False

    root_voice = _configured_root_voice_for_voice_id(voice_id)
    if root_voice is None:
        return True

    effective_language = _configured_voice_language(voice_id, language)
    return not _root_voice_can_synthesize_language(root_voice, effective_language)


async def _synthesize_sparrow_ipa_ssml(
    request: SynthesizeRequest,
    document: SSMLDocument,
    resolved_model: str | None,
) -> tuple[np.ndarray, int]:
    """Synthesize Sparrow IPA overrides natively in one pass per language span."""
    await _await_engine_ready("pipertts")
    root_voice = _configured_root_voice_for_voice_id(request.voice_id)
    forced_language = _resolve_sparrow_forced_language(
        _explicit_language(request.language, request.language_override)
    )
    primary_speaker = (
        forced_language
        if forced_language is not None
        else root_voice.speaker if root_voice is not None else None
    )

    if (
        root_voice is None
        and resolved_model
        and resolved_model not in {PUBLIC_SPARROW_MODEL, _server_config.voxcpm.model_id}
    ):
        source_start = len(document.text) - len(document.text.lstrip())
        source_end = len(document.text.rstrip())
        segments = [{
            "lang": forced_language or "und",
            "speaker": None,
            "model": resolved_model,
            "text": document.text[source_start:source_end],
            "source_start": source_start,
            "source_end": source_end,
        }]
    else:
        segments, _ = _plan_text_segments(
            document.text,
            primary_speaker,
            language_hint=request.language,
            forced_language=forced_language,
            validate_primary_speaker=False,
        )

    for segment in segments:
        segment["voice_adapter"] = None

    if root_voice is not None:
        for segment in segments:
            if _root_voice_can_synthesize_language(root_voice, str(segment["lang"])):
                if root_voice.speaker is not None:
                    segment["speaker"] = root_voice.speaker
                segment["model"] = root_voice.model
                segment["voice_adapter"] = root_voice.adapter

    # Chunk every language segment with the shared token-budget splitter so
    # no single Sparrow decode exceeds the model's sequence budget. Chunk
    # texts are the segment text minus separator characters dropped at split
    # boundaries, so each chunk's source range is recovered by a monotone
    # walk and overrides are re-expressed in chunk-local offsets.
    language_segments = segments
    chunked_segments: list[dict[str, Any]] = []
    for segment in segments:
        pieces = _sparrow_chunk_segments([segment])
        ranges = chunk_source_ranges(
            str(segment["text"]), [str(piece["text"]) for piece in pieces]
        )
        for piece, chunk_range in zip(pieces, ranges):
            if chunk_range is None:
                # Unplaceable chunk: it still synthesizes, but its text can
                # no longer be located in the source, so it carries no
                # overrides (they are reported as skipped below).
                piece["source_start"] = 1
                piece["source_end"] = 0
            else:
                base = int(segment["source_start"])
                piece["source_start"] = base + chunk_range[0]
                piece["source_end"] = base + chunk_range[1]
            chunked_segments.append(piece)
    segments = chunked_segments

    assigned_operations: set[int] = set()
    for segment in segments:
        source_start = int(segment["source_start"])
        source_end = int(segment["source_end"])
        local_overrides: list[tuple[int, int, str]] = []
        for index, operation in enumerate(document.pronunciations):
            if operation.end <= source_start or operation.start >= source_end:
                continue
            if operation.start < source_start or operation.end > source_end:
                # Crosses a language boundary: reported as skipped below; the
                # text is pronounced as written.
                continue
            local_overrides.append((
                operation.start - source_start,
                operation.end - source_start,
                operation.phonemes,
            ))
            assigned_operations.add(index)
        segment["ipa_overrides"] = local_overrides

    # Overrides that fit inside no chunk (e.g. one crossing a language or a
    # synthesis-chunk boundary, or one inside a gap between segments) are
    # skipped with a warning instead of failing the request: that text is
    # pronounced as written.
    for index, operation in enumerate(document.pronunciations):
        if index in assigned_operations:
            continue
        inside_language = any(
            segment["source_start"] <= operation.start
            and operation.end <= segment["source_end"]
            for segment in language_segments
        )
        crosses_chunk = any(
            segment["source_start"] < operation.end
            and operation.start < segment["source_end"]
            for segment in segments
        )
        crosses_language = any(
            segment["source_start"] < operation.end
            and operation.start < segment["source_end"]
            for segment in language_segments
        )
        if inside_language and not crosses_chunk:
            # Fully inside one language segment but matched no chunk: the
            # chunk source-range walk failed (pathological repetitive text).
            reason = "could not be located inside a Sparrow synthesis chunk"
        elif crosses_language:
            reason = "crosses a Sparrow language boundary"
        elif crosses_chunk:
            reason = "crosses a Sparrow synthesis chunk boundary"
        else:
            reason = "does not match any Sparrow language segment"
        _LOGGER.warning(
            "Skipping SSML <phoneme> span [%d, %d) %r: %s",
            operation.start,
            operation.end,
            operation.phonemes,
            reason,
        )

    synth_kwargs = _synth_kwargs_from_request(request)
    generated: list[tuple[np.ndarray, int]] = []
    for segment in segments:
        model_name = str(segment["model"])
        inference = _get_inference(model_name)
        internal_speaker = _resolve_internal_speaker(
            model_name,
            str(segment["speaker"]) if segment["speaker"] is not None else None,
            inference,
        )
        overrides = list(segment["ipa_overrides"])
        if overrides:
            audio = await asyncio.to_thread(
                inference.synthesize_with_ipa_overrides,
                str(segment["text"]),
                overrides,
                speaker=internal_speaker,
                neural=request.neural,
                voice_adapter=segment["voice_adapter"],
                **synth_kwargs,
            )
        else:
            audio = (
                await asyncio.to_thread(
                    inference.synthesize_batch,
                    [str(segment["text"])],
                    speaker=internal_speaker,
                    batch_size=1,
                    neural=request.neural,
                    voice_adapter=segment["voice_adapter"],
                    **synth_kwargs,
                )
            )[0]
        generated.append((audio, inference.sample_rate))

    if not generated:
        raise ValueError("SSML input produced no Sparrow language segments")
    sample_rate = generated[0][1]
    audio = np.concatenate([
        _resample_audio(item, item_rate, sample_rate)
        if item_rate != sample_rate
        else item
        for item, item_rate in generated
    ])

    if _request_routes_to_seed_vc(request, resolved_model):
        assert request.reference_url is not None
        converted, _converted_rate = await _convert_generated_audio_to_sample_batch(
            source_audios=[audio],
            source_sample_rates=[sample_rate],
            reference_url=request.reference_url,
            output_format="wav",
        )
        audio, sample_rate = _decode_wav_bytes(converted[0][0])
    return audio, sample_rate


def _ipa_marker(index: int) -> str:
    suffix = ""
    value = index
    while True:
        suffix = chr(ord("a") + value % 26) + suffix
        value = value // 26 - 1
        if value < 0:
            break
    return f"lzvoiceipaoverride{suffix}marker"


def _voxcpm_ipa_guide_text(
    document: SSMLDocument,
    operation: PronunciationOperation,
    language_hint: str | None,
    forced_language: str | None,
) -> str:
    """Return the visible LM guide; the adapter receives exact IPA separately."""
    if _server_config.voxcpm.ipa_text_lora:
        # The IPA-text LoRA reads the IPA itself, between slashes, in espeak's symbols (as Sparrow's map holds
        # them) and without syllable dots, as it was trained.
        ipa = " ".join(re.sub(r"[/.]", "", "".join(sparrow_ipa_symbols(operation.phonemes))).split())
        if not ipa:
            raise ValueError("SSML <phoneme> needs a non-empty ph")
        return f"/{ipa}/"
    language = _language_at_source_position(
        document.text,
        operation.start,
        language_hint,
        forced_language,
    )
    if _get_base_language(language) == "en":
        spelling = approximate_ipa_spelling(operation.phonemes, language)
        if spelling:
            return spelling
    # Non-English, or English IPA with no speakable spelling: the visible
    # text is already the best guide.
    guide = document.text[operation.start : operation.end].strip()
    if not guide:
        raise ValueError("SSML pronunciation spans must contain visible text")
    return guide


def _prepare_voxcpm_ipa_text(
    document: SSMLDocument,
    language_hint: str | None,
    forced_language: str | None,
    fallback_language: str | None = None,
    verbalize_numbers: bool = False,
) -> tuple[str, str, list[dict[str, Any]]]:
    operations = sorted(document.pronunciations, key=lambda item: item.start)
    cursor = 0
    marked_parts: list[str] = []
    replacements: list[tuple[str, PronunciationOperation]] = []
    for index, operation in enumerate(operations):
        if operation.start < cursor:
            raise ValueError("Overlapping SSML pronunciation spans are not supported")
        marker = _ipa_marker(index)
        if marker in document.text.lower():
            raise ValueError("SSML text collides with an internal pronunciation marker")
        marked_parts.extend((document.text[cursor : operation.start], marker))
        replacements.append((marker, operation))
        cursor = operation.end
    marked_parts.append(document.text[cursor:])

    marked_text, detected_language = _prepare_voxcpm_input(
        "".join(marked_parts), forced_language, fallback_language
    )
    if verbalize_numbers:
        marked_text = _verbalize_voxcpm_text([marked_text], [detected_language])[0]
    located_replacements: list[tuple[int, str, PronunciationOperation]] = []
    for marker, operation in replacements:
        if marked_text.count(marker) != 1:
            raise ValueError(
                "VoxCPM text preparation did not preserve an SSML pronunciation span"
            )
        located_replacements.append((marked_text.index(marker), marker, operation))
    located_replacements.sort(key=lambda item: item[0])

    controlled_parts: list[str] = []
    controls: list[dict[str, Any]] = []
    marked_cursor = 0
    controlled_length = 0
    for marker_start, marker, operation in located_replacements:
        segment = marked_text[marked_cursor:marker_start]
        controlled_parts.append(segment)
        controlled_length += len(segment)
        spelling = _voxcpm_ipa_guide_text(
            document,
            operation,
            language_hint,
            forced_language,
        )
        controlled_parts.append(spelling)
        controls.append(
            {
                "source_start": operation.start,
                "source_end": operation.end,
                "controlled_start": controlled_length,
                "controlled_end": controlled_length + len(spelling),
                "target_ipa": operation.phonemes,
            }
        )
        controlled_length += len(spelling)
        marked_cursor = marker_start + len(marker)
    controlled_parts.append(marked_text[marked_cursor:])
    controlled_text = "".join(controlled_parts)
    return controlled_text, detected_language, controls


def _aligned_pronunciation_spans(
    operations: tuple[PronunciationOperation, ...],
    timestamps: list[dict[str, Any]],
) -> list[dict[str, float]]:
    spans: list[dict[str, float]] = []
    for operation in operations:
        matching = [
            item
            for item in timestamps
            if int(item.get("source_start", -1)) < operation.end
            and int(item.get("source_end", -1)) > operation.start
        ]
        if not matching:
            raise ValueError(
                "Forced alignment did not locate VoxCPM IPA source span "
                f"[{operation.start}, {operation.end})"
            )
        spans.append(
            {
                "start_seconds": min(float(item["start_seconds"]) for item in matching),
                "end_seconds": max(float(item["end_seconds"]) for item in matching),
            }
        )
    return spans


def _voxcpm_controlled_operations(
    controls: list[dict[str, Any]],
) -> tuple[PronunciationOperation, ...]:
    return tuple(
        PronunciationOperation(
            start=int(control["controlled_start"]),
            end=int(control["controlled_end"]),
            alphabet="ipa",
            phonemes=str(control["target_ipa"]),
        )
        for control in controls
    )


def _voxcpm_controlled_breaks(
    document: SSMLDocument,
    controls: list[dict[str, Any]],
) -> tuple[BreakOperation, ...]:
    mapped: list[BreakOperation] = []
    ordered = sorted(controls, key=lambda control: int(control["source_start"]))
    for operation in document.breaks:
        shift = 0
        for control in ordered:
            source_start = int(control["source_start"])
            source_end = int(control["source_end"])
            if source_start < operation.position < source_end:
                raise ValueError("SSML breaks inside IPA pronunciation spans are not supported")
            if source_end <= operation.position:
                shift += (
                    int(control["controlled_end"])
                    - int(control["controlled_start"])
                    - (source_end - source_start)
                )
        mapped.append(BreakOperation(operation.position + shift, operation.duration_seconds))
    return tuple(mapped)


def _voxcpm_ipa_pass_controls(
    controls: list[dict[str, Any]],
    schedules: list[dict[str, object]],
) -> list[dict[str, Any]]:
    """Keep all text controls fixed while enabling an observed audio prefix."""
    result = [{**control, "audio_enabled": False} for control in controls]
    for index, schedule in enumerate(schedules):
        result[index].update(schedule)
        result[index]["audio_enabled"] = True
    for index in range(len(schedules) - 1):
        start = int(result[index]["start_patch"])
        next_start = int(result[index + 1]["start_patch"])
        if next_start <= start:
            raise RuntimeError("Observed VoxCPM IPA control starts are not monotonic")
        result[index]["gates"] = list(result[index]["gates"][: next_start - start])
        if not result[index]["gates"]:
            raise RuntimeError("Observed VoxCPM IPA controls have no non-overlapping frames")
    return result


def _baseline_window_seconds(
    timestamps: list[dict[str, Any]],
    source_start: int,
    source_end: int,
) -> tuple[float, float] | None:
    """Baseline-audio seconds covering a document.text range, or None."""
    matching = [
        item
        for item in timestamps
        if int(item.get("source_start", -1)) < source_end
        and int(item.get("source_end", -1)) > source_start
    ]
    if not matching:
        return None
    return (
        min(float(item["start_seconds"]) for item in matching),
        max(float(item["end_seconds"]) for item in matching),
    )


def _voxcpm_ipa_chunk_plans(
    controlled_text: str,
    controls: list[dict[str, Any]],
    document: SSMLDocument,
) -> list[dict[str, Any]]:
    """Chunk the controlled text and map each chunk back to the source text.

    Each plan carries the chunk text, its ``document.text`` range, the
    controls whose full controlled span fits inside it (re-expressed in
    chunk-local offsets), and a plain-text twin in which every fully
    contained control spelling is replaced by the original source span —
    the twin is the length prior and the duration-model context for the
    chunk. Controls crossing a chunk boundary are left unassigned (the
    caller skips them with a warning); their visible spelling stays in the
    chunk text and is pronounced as written.
    """
    chunks = _chunk_voxcpm_texts([controlled_text])[0]
    ranges = chunk_source_ranges(controlled_text, chunks)
    operations = sorted(document.pronunciations, key=lambda item: item.start)

    # Pieces: gaps (document text between spans, as normalized) and control
    # spellings, each with its controlled and source extents.
    pieces: list[tuple[int, int, int, int, str | None]] = []
    controlled_cursor = 0
    for index, control in enumerate(controls):
        source_start = int(control["source_start"])
        source_end = int(control["source_end"])
        controlled_start = int(control["controlled_start"])
        controlled_end = int(control["controlled_end"])
        gap_start = int(operations[index - 1].end) if index else 0
        if controlled_start > controlled_cursor:
            pieces.append(
                (controlled_cursor, controlled_start, gap_start, source_start, None)
            )
        pieces.append(
            (controlled_start, controlled_end, source_start, source_end,
             str(control["target_ipa"]))
        )
        controlled_cursor = controlled_end
    if controlled_cursor < len(controlled_text):
        gap_start = int(operations[-1].end) if operations else 0
        pieces.append(
            (controlled_cursor, len(controlled_text), gap_start, len(document.text), None)
        )

    def source_position(controlled_index: int) -> int:
        """document.text coordinate of a controlled-text character index."""
        for piece_start, piece_end, src_start, src_end, _ipa in pieces:
            if controlled_index < piece_start:
                break
            if piece_start <= controlled_index < piece_end:
                offset = controlled_index - piece_start
                return src_start + min(offset, max(src_end - src_start, 0))
        return len(document.text)

    plans: list[dict[str, Any]] = []
    for chunk, chunk_range in zip(chunks, ranges):
        if chunk_range is None:
            plans.append({
                "text": chunk,
                "unplaced": True,
                "source_start": 0,
                "source_end": -1,
                "controls": [],
                "control_indices": [],
                "twin_text": chunk,
                "twin_overrides": [],
            })
            continue
        chunk_start, chunk_end = chunk_range
        local_controls: list[dict[str, Any]] = []
        control_indices: list[int] = []
        for index, control in enumerate(controls):
            controlled_start = int(control["controlled_start"])
            controlled_end = int(control["controlled_end"])
            if controlled_start >= chunk_start and controlled_end <= chunk_end:
                local_controls.append({
                    **control,
                    "controlled_start": controlled_start - chunk_start,
                    "controlled_end": controlled_end - chunk_start,
                })
                control_indices.append(index)
        twin_parts: list[str] = []
        twin_overrides: list[tuple[int, int, str]] = []
        for piece_start, piece_end, src_start, src_end, ipa in pieces:
            low = max(piece_start, chunk_start)
            high = min(piece_end, chunk_end)
            if low >= high:
                continue
            if piece_start >= low and high == piece_end:
                twin_piece = document.text[src_start:src_end]
                twin_start = sum(len(part) for part in twin_parts)
                twin_parts.append(twin_piece)
                if ipa is not None:
                    twin_overrides.append((twin_start, twin_start + len(twin_piece), ipa))
            else:
                twin_parts.append(chunk[low - chunk_start : high - chunk_start])
        plans.append({
            "text": chunk,
            "unplaced": False,
            "source_start": source_position(chunk_start),
            "source_end": source_position(chunk_end - 1) + 1,
            "controls": local_controls,
            "control_indices": control_indices,
            "twin_text": "".join(twin_parts),
            "twin_overrides": twin_overrides,
        })
    return plans


async def _predict_ssml_ipa_chunk_durations(
    request: SynthesizeRequest,
    document: SSMLDocument,
    resolved_model: str | None,
    chunk_plans: list[dict[str, Any]],
) -> list[list[float]]:
    """Predict target durations per chunk with the shared Sparrow model.

    Each chunk's plain twin runs through Sparrow's text encoder and duration
    predictor once with its chunk-local overrides (no flow/decoder), so no
    single duration-model pass exceeds the chunk token budget.
    """
    await _await_engine_ready("pipertts")
    routes = [
        _ssml_sparrow_route(request, document.text, operation, resolved_model)
        for operation in document.pronunciations
    ]
    if len(set(routes)) != 1:
        raise ValueError("VoxCPM IPA controls must use one Sparrow duration model")
    speaker, model_name = routes[0]
    inference = _get_inference(model_name)
    internal_speaker = _resolve_internal_speaker(model_name, speaker, inference)
    durations: list[list[float]] = []
    for plan in chunk_plans:
        if not plan["twin_overrides"]:
            durations.append([])
            continue
        timestamps = await asyncio.to_thread(
            inference.predict_ipa_override_timestamps,
            plan["twin_text"],
            [tuple(item) for item in plan["twin_overrides"]],
            speaker=internal_speaker,
            length_scale=1.0,
            noise_w=0.0,
            sdp_ratio=0.0,
            neural=False,
        )
        twin_operations = tuple(
            PronunciationOperation(start=start, end=end, alphabet="ipa", phonemes=ipa)
            for start, end, ipa in plan["twin_overrides"]
        )
        spans = _aligned_pronunciation_spans(twin_operations, list(timestamps))
        chunk_durations = [span["end_seconds"] - span["start_seconds"] for span in spans]
        if any(duration <= 0.0 for duration in chunk_durations):
            raise ValueError("Sparrow predicted a non-positive IPA pronunciation duration")
        durations.append(chunk_durations)
    return durations


async def _load_voxcpm_ssml_reference(
    request: SynthesizeRequest,
) -> tuple[bytes | None, str]:
    if request.reference_url is not None:
        return await _download_voxcpm_reference(request.reference_url)
    return None, "wav"


async def _synthesize_voxcpm_ipa_text_ssml(
    request: SynthesizeRequest,
    document: SSMLDocument,
) -> tuple[np.ndarray, int]:
    """SSML <phoneme> on VoxCPM with the IPA written into the text: each span reads "/ipa/" and the
    configured IPA-text LoRA (stacked on the request's own) speaks it, in one pass like a plain request."""
    await _await_engine_ready("voxcpm")
    runtime = _get_voxcpm_runtime()
    forced_language = _explicit_language(request.language, request.language_override)
    if _server_config.voxcpm.verbalize_numbers:
        await _await_engine_ready("aligner")  # the text's numbers are read with its classifier
    controlled_text, language, _controls = await asyncio.to_thread(
        _prepare_voxcpm_ipa_text,
        document,
        request.language,
        forced_language,
        _configured_voice_language(request.voice_id, request.language),
        True,
    )
    chunks = _chunk_voxcpm_texts([controlled_text])[0]
    requested_loras = _effective_voxcpm_lora_names(
        list(dict.fromkeys([*request.voxcpm_loras, _server_config.voxcpm.ipa_text_lora])),
        request.language,
        request.language_override,
    )
    try:
        lora_name = await runtime.resolve_lora_combination(requested_loras)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not apply VoxCPM LoRAs: {exc}") from exc
    reference_audio, reference_format = await _load_voxcpm_ssml_reference(request)
    chunk_audios = await runtime.synthesize_batch(
        chunks,
        languages=[language] * len(chunks),
        seeds=[request.seed] * len(chunks),
        reference_audio=reference_audio,
        reference_format=reference_format,
        lora_names=[lora_name] * len(chunks),
    )
    _LOGGER.info(
        "VoxCPM IPA-text SSML generated chunks=%d spans=%d loras=%s",
        len(chunks),
        len(document.pronunciations),
        list(requested_loras),
    )
    return np.concatenate(chunk_audios), runtime.sample_rate


async def _synthesize_voxcpm_ipa_ssml(
    request: SynthesizeRequest,
    document: SSMLDocument,
    baseline_audio: np.ndarray,
    baseline_sample_rate: int,
    resolved_model: str | None,
) -> tuple[np.ndarray, int, list[ResolvedPause]]:
    await _await_engine_ready("voxcpm")
    runtime = _get_voxcpm_runtime()
    if baseline_sample_rate != runtime.sample_rate:
        raise ValueError(
            "VoxCPM SSML baseline sample rate does not match the configured runtime"
        )
    if request.seed is None:
        raise RuntimeError("VoxCPM IPA synthesis requires a resolved sampling seed")

    forced_language = _explicit_language(
        request.language,
        request.language_override,
    )
    # The baseline read its numbers as words; the regenerated chunks must too.
    if _server_config.voxcpm.verbalize_numbers:
        await _await_engine_ready("aligner")
    controlled_text, language, controls = await asyncio.to_thread(
        _prepare_voxcpm_ipa_text,
        document,
        request.language,
        forced_language,
        _configured_voice_language(request.voice_id, request.language),
        True,
    )
    patch_samples = runtime.output_patch_samples
    patch_seconds = patch_samples / runtime.sample_rate
    baseline_patch_count, remainder = divmod(len(baseline_audio), patch_samples)
    if baseline_patch_count <= 0 or remainder:
        raise ValueError(
            "VoxCPM baseline audio does not contain an integral number of output patches"
        )
    baseline_timestamps = await _align_words(
        document.text,
        baseline_audio,
        baseline_sample_rate,
        request.language,
        forced_language,
    )

    # Split the controlled text with the shared token-budget splitter so no
    # single controlled generation exceeds the model budget. Every chunk
    # runs the same gateless-pass/schedule/refinement loop over its own
    # controls; chunk audio is concatenated. Controls that cannot be
    # assigned to a single chunk are skipped with a warning: their visible
    # spelling is pronounced as written.
    chunk_plans = _voxcpm_ipa_chunk_plans(controlled_text, controls, document)
    assigned_control_indices: set[int] = set()
    for plan in chunk_plans:
        assigned_control_indices.update(plan["control_indices"])
    for index, control in enumerate(controls):
        if index in assigned_control_indices:
            continue
        _LOGGER.warning(
            "Skipping SSML <phoneme> span [%d, %d) %r: could not be assigned to a "
            "single VoxCPM synthesis chunk; the span is pronounced as written",
            int(control["source_start"]),
            int(control["source_end"]),
            control["target_ipa"],
        )

    stop_cushion = _server_config.ssml.voxcpm_ipa_stop_cushion_patches
    max_cushion = _server_config.ssml.voxcpm_ipa_max_length_cushion_patches
    requested_loras = _effective_voxcpm_lora_names(
        request.voxcpm_loras,
        request.language,
        request.language_override,
    )
    try:
        lora_name = await runtime.resolve_lora_combination(requested_loras)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not apply VoxCPM LoRAs: {exc}") from exc
    reference_audio, reference_format = await _load_voxcpm_ssml_reference(request)
    chunk_durations = await _predict_ssml_ipa_chunk_durations(
        request, document, resolved_model, chunk_plans
    )

    def chunk_expected_patches(plan: dict[str, Any], durations: list[float]) -> int:
        window = _baseline_window_seconds(
            baseline_timestamps, int(plan["source_start"]), int(plan["source_end"])
        )
        if window is None:
            # Fallback: scale the full baseline by the twin's text share.
            baseline_seconds = len(baseline_audio) / runtime.sample_rate
            share = len(plan["twin_text"]) / max(1, len(document.text))
            expected = int(baseline_seconds * share / patch_seconds)
        else:
            expected = int((window[1] - window[0]) / patch_seconds)
        for control, target_duration in zip(plan["controls"], durations, strict=True):
            span = {"start_seconds": 0.0, "end_seconds": 0.0}
            if window is not None:
                control_window = _baseline_window_seconds(
                    baseline_timestamps,
                    int(control["source_start"]),
                    int(control["source_end"]),
                )
                if control_window is not None:
                    span = {
                        "start_seconds": max(0.0, control_window[0] - window[0]),
                        "end_seconds": max(0.0, control_window[1] - window[0]),
                    }
            resolved, _ = resolve_ipa_control_schedules(
                [span],
                [target_duration],
                baseline_patch_count=max(1, expected),
                patch_seconds=patch_seconds,
                fade_out_ratio=runtime.ipa_fade_out_ratio,
            )
            expected += int(resolved[0]["duration_shift_patches"])
        return max(2, expected)

    async def generate_chunk(
        plan: dict[str, Any],
        durations: list[float],
        expected_patches: int,
    ) -> np.ndarray:
        chunk_text = str(plan["text"])
        chunk_controls = list(plan["controls"])
        if not chunk_controls:
            (chunk_audio,) = await runtime.synthesize_batch(
                [chunk_text],
                languages=[language],
                seeds=[request.seed],
                reference_audio=reference_audio,
                reference_format=reference_format,
                lora_names=[lora_name],
            )
            return chunk_audio
        chunk_operations = _voxcpm_controlled_operations(chunk_controls)

        async def generate_pass(
            schedules: list[dict[str, object]],
            pass_expected: int,
        ) -> np.ndarray:
            pass_controls = _voxcpm_ipa_pass_controls(chunk_controls, schedules)
            target_end = max(
                (
                    int(schedule["start_patch"]) + int(schedule["target_patch_count"])
                    for schedule in schedules
                ),
                default=0,
            )
            gate_end = max(
                (
                    int(control["start_patch"]) + len(control["gates"])
                    for control in pass_controls
                    if control["audio_enabled"]
                ),
                default=0,
            )
            return await runtime.synthesize_controlled(
                chunk_text,
                ipa_controls=pass_controls,
                min_generate_length=max(2, pass_expected - stop_cushion, target_end),
                max_generate_length=max(pass_expected + max_cushion, gate_end),
                seed=request.seed,
                reference_audio=reference_audio,
                reference_format=reference_format,
                lora_name=lora_name,
            )

        async def align_controlled(
            audio: np.ndarray,
        ) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
            timestamps = await _align_words(
                chunk_text,
                audio,
                runtime.sample_rate,
                request.language,
                forced_language,
            )
            return timestamps, _aligned_pronunciation_spans(
                chunk_operations,
                timestamps,
            )

        # Establish one invariant text-conditioned timeline before enabling
        # any audio gate. Each subsequent pass adds exactly one future
        # audio control.
        audio = await generate_pass([], expected_patches)
        timestamps, observed_spans = await align_controlled(audio)
        schedules: list[dict[str, object]] = []
        generation_passes = 1

        async def build_schedule_suffix(start_index: int) -> None:
            nonlocal audio, timestamps, observed_spans, generation_passes
            del schedules[start_index:]
            for control_index in range(start_index, len(chunk_controls)):
                previous_patch_count, rem = divmod(len(audio), patch_samples)
                if previous_patch_count <= 0 or rem:
                    raise RuntimeError(
                        "VoxCPM IPA pass did not contain an integral number of output patches"
                    )
                resolved, pass_expected = resolve_ipa_control_schedules(
                    [observed_spans[control_index]],
                    [durations[control_index]],
                    baseline_patch_count=previous_patch_count,
                    patch_seconds=patch_seconds,
                    fade_out_ratio=runtime.ipa_fade_out_ratio,
                )
                schedules.append(resolved[0])
                audio = await generate_pass(schedules, pass_expected)
                generation_passes += 1
                timestamps, observed_spans = await align_controlled(audio)

        await build_schedule_suffix(0)

        tolerance = _server_config.ssml.voxcpm_ipa_alignment_tolerance_patches
        drifts: list[int] = []
        for refinement in range(_server_config.ssml.voxcpm_ipa_refinement_passes + 1):
            observed_starts = [
                max(0, int(float(span["start_seconds"]) * runtime.sample_rate // patch_samples))
                for span in observed_spans
            ]
            drifts = [
                observed_start - int(schedule["start_patch"])
                for observed_start, schedule in zip(observed_starts, schedules, strict=True)
            ]
            mismatches = [
                index for index, drift in enumerate(drifts) if abs(drift) > tolerance
            ]
            if not mismatches:
                break
            if refinement >= _server_config.ssml.voxcpm_ipa_refinement_passes:
                raise RuntimeError(
                    "VoxCPM IPA control timeline did not converge after observed-alignment refinement: "
                    f"drift_patches={drifts}"
                )
            await build_schedule_suffix(mismatches[0])

        _LOGGER.info(
            "VoxCPM IPA SSML chunk generated controls=%d passes=%d actual_patches=%d "
            "schedule_starts=%s observed_drift_patches=%s",
            len(chunk_controls),
            generation_passes,
            len(audio) // patch_samples,
            [int(schedule["start_patch"]) for schedule in schedules],
            drifts,
        )
        return audio

    chunk_audios: list[np.ndarray] = []
    for plan, durations in zip(chunk_plans, chunk_durations, strict=True):
        expected_patches = chunk_expected_patches(plan, durations)
        chunk_audios.append(await generate_chunk(plan, durations, expected_patches))
    audio = np.concatenate(chunk_audios)
    _LOGGER.info(
        "VoxCPM IPA SSML generated chunks=%d controls=%d baseline_patches=%d "
        "actual_patches=%d",
        len(chunk_plans),
        len(controls),
        baseline_patch_count,
        len(audio) // patch_samples,
    )

    if document.breaks:
        timestamps = await _align_words(
            controlled_text,
            audio,
            runtime.sample_rate,
            request.language,
            forced_language,
        )
        controlled_breaks = resolve_ssml_breaks(
            controlled_text,
            len(audio),
            runtime.sample_rate,
            _voxcpm_controlled_breaks(document, controls),
            timestamps,
        )
    else:
        controlled_breaks = []
    return audio, runtime.sample_rate, controlled_breaks


async def _postprocess_ssml_response(
    request: SynthesizeRequest,
    document: SSMLDocument,
    baseline_response: Response,
    resolved_model: str | None,
) -> Response:
    baseline_audio, sample_rate = _decode_wav_bytes(bytes(baseline_response.body))
    audio = baseline_audio
    resolved_breaks: list[ResolvedPause] | None = None

    if document.pronunciations:
        if not _request_routes_to_voxcpm(request, resolved_model):
            raise RuntimeError("Native Sparrow IPA must be synthesized before SSML postprocessing")
        audio, sample_rate, resolved_breaks = await _synthesize_voxcpm_ipa_ssml(
            request,
            document,
            baseline_audio,
            sample_rate,
            resolved_model,
        )

    if document.breaks:
        if resolved_breaks is not None:
            audio, _report = insert_resolved_pauses(
                audio,
                sample_rate,
                resolved_breaks,
            )
        else:
            timestamps = await _align_words(
                document.text,
                audio,
                sample_rate,
                request.language,
                _explicit_language(request.language, request.language_override),
            )
            audio, _report = insert_ssml_breaks(
                document.text,
                audio,
                sample_rate,
                document.breaks,
                timestamps,
            )

    if request.format == "mp3":
        return _binary_response(_audio_to_mp3_bytes(audio, sample_rate), "audio/mpeg")
    return _binary_response(_audio_to_wav_bytes(audio, sample_rate), "audio/wav")



class _SeedVCBackendProxy:
    """Parent-process proxy for a Seed-VC worker-owned backend."""

    def __init__(self, info: dict[str, Any]):
        self.settings = _server_config.seed_vc
        self.sample_rate = int(info.get("sample_rate") or 22050)
        self.device = info.get("device") or self.settings.device
        self.root = Path(info.get("root") or _resolve_project_path(self.settings.root)).resolve()
        self.runtime_root = Path(info.get("runtime_root") or _resolve_project_path(self.settings.runtime_root)).resolve()
        self.tmp_dir = Path(info.get("tmp_dir") or _resolve_project_path(self.settings.tmp_dir)).resolve()
        self.output_dir = Path(info.get("output_dir") or _resolve_project_path(self.settings.output_dir)).resolve()
        self.voice_samples_dir = Path(
            info.get("voice_samples_dir") or _resolve_project_path(self.settings.voice_samples_dir)
        ).resolve()
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.voice_samples_dir.mkdir(parents=True, exist_ok=True)
        self.cached_embeddings = None

    async def _fetch_sample(self, request: SeedVCRequest) -> Path:
        response = await asyncio.to_thread(
            _ensure_seed_vc_worker().call,
            "fetch_sample",
            {"request": request.model_dump(mode="json")},
        )
        return Path((response.get("data") or {})["path"])

    def _resolve_exact_cached_embeddings(self, voice_id: str, style: str, intensity: float) -> tuple[str, Any]:
        response = _ensure_seed_vc_worker().call(
            "resolve_exact_cached_embeddings",
            {"voice_id": voice_id, "style": style, "intensity": intensity},
        )
        return str((response.get("data") or {})["embedding_key"]), True

    def _resolve_cached_embeddings(self, request: SeedVCRequest) -> tuple[str, Any | None]:
        response = _ensure_seed_vc_worker().call(
            "resolve_cached_embeddings",
            {"request": request.model_dump(mode="json")},
        )
        data = response.get("data") or {}
        return str(data["embedding_key"]), True if data.get("cached") else None

    def _convert_with_reference(
        self,
        request: SeedVCRequest,
        reference_path: Path | None,
        embedding_key: str | None = None,
        cached_embeddings: Any | None = None,
    ) -> bytes:
        response = _ensure_seed_vc_worker().call(
            "convert_with_reference",
            {
                "request": request.model_dump(mode="json"),
                "reference_path": str(reference_path) if reference_path is not None else None,
                "embedding_key": embedding_key if cached_embeddings is not None else None,
            },
        )
        data = response.get("data") or {}
        self.sample_rate = int(data.get("sample_rate") or self.sample_rate)
        return data["audio"]

    def convert_batch_request(
        self,
        request: SeedVCBatchRequest,
        reference_path: Path | None = None,
        embedding_key: str | None = None,
        cached_embeddings: Any | None = None,
    ) -> dict[str, Any]:
        response = _ensure_seed_vc_worker().call(
            "convert_batch_request",
            {
                "request": request.model_dump(mode="json"),
                "reference_path": str(reference_path) if reference_path is not None else None,
                "embedding_key": embedding_key if cached_embeddings is not None else None,
            },
        )
        return response.get("data") or {}

    def convert_generated_audio_batch(
        self,
        source_audios: list[np.ndarray],
        source_sample_rate: int,
        voice_id: str,
        style: str,
        intensity: float,
        preset: str | None,
        output_format: Literal["wav", "mp3"],
        max_chunk_batch_size: int | None = None,
        strict_embedding: bool = False,
    ) -> list[tuple[bytes, float]]:
        response = _ensure_seed_vc_worker().call(
            "convert_generated_audio_batch",
            {
                "source_audios": source_audios,
                "source_sample_rate": source_sample_rate,
                "voice_id": voice_id,
                "style": style,
                "intensity": intensity,
                "preset": preset,
                "output_format": output_format,
                "max_chunk_batch_size": max_chunk_batch_size,
                "strict_embedding": strict_embedding,
            },
        )
        data = response.get("data") or {}
        self.sample_rate = int(data.get("sample_rate") or self.sample_rate)
        return list(data.get("items") or [])

    def convert_generated_audio_reference_batch(
        self,
        source_audios: list[np.ndarray],
        source_sample_rate: int,
        reference_path: Path,
        preset: str | None,
        output_format: Literal["wav", "mp3"],
        max_chunk_batch_size: int | None = None,
    ) -> list[tuple[bytes, float]]:
        response = _ensure_seed_vc_worker().call(
            "convert_generated_audio_reference_batch",
            {
                "source_audios": source_audios,
                "source_sample_rate": source_sample_rate,
                "reference_path": str(reference_path),
                "preset": preset,
                "output_format": output_format,
                "max_chunk_batch_size": max_chunk_batch_size,
            },
        )
        data = response.get("data") or {}
        self.sample_rate = int(data.get("sample_rate") or self.sample_rate)
        return list(data.get("items") or [])

def _get_seed_vc_backend() -> _SeedVCBackend:
    if not _engine_enabled("seed_vc"):
        raise HTTPException(status_code=503, detail="Seed-VC backend is disabled")
    _wait_for_engine_ready("seed_vc")
    if _seed_vc_worker is not None:
        return _SeedVCBackendProxy(_seed_vc_info)
    if _seed_vc_backend is None:
        raise HTTPException(status_code=503, detail="Seed-VC backend was not loaded at startup")
    return _seed_vc_backend


async def synthesize_sparrow_batch(
    request: _SharedBatchSynthesizeRequest,
    *,
    speaker: str | None = None,
    model: str | None = None,
) -> BatchSynthesizeResponse:
    """Run real batched Sparrow/VITS synthesis for one shared model."""
    if not _engine_enabled("pipertts"):
        raise HTTPException(status_code=503, detail="PiperTTS backend is disabled")
    if request.voice_id is not None:
        raise HTTPException(status_code=400, detail="voice_id requests must use configured voice synthesis")

    texts = [text.strip() for text in request.texts]
    if any(not text for text in texts):
        raise HTTPException(status_code=400, detail="all texts must be non-empty")

    model_name = model or request.model
    resolved_speaker = speaker
    if model_name is None and resolved_speaker is None:
        raise HTTPException(
            status_code=400,
            detail="real Sparrow batching requires 'model' when voice_id/language routing is not used",
        )

    if model_name is None:
        resolved_speaker, model_name = _resolve_speaker_and_model(resolved_speaker, explicit=True)

    inference = _get_inference(model_name)

    model_cfg = _server_config.pipertts.model_config_overrides.get(model_name)
    if model_cfg and resolved_speaker in model_cfg.speakers:
        internal_speaker = None if model_cfg.speakers[resolved_speaker] is None else resolved_speaker
    elif resolved_speaker is None:
        internal_speaker = None
    elif resolved_speaker in inference.speakers:
        internal_speaker = resolved_speaker
    else:
        raise HTTPException(
            status_code=400,
            detail=f"speaker {resolved_speaker!r} is not available for model {model_name!r}",
        )

    synth_kwargs = _synth_kwargs_from_request(request)
    chunk_texts: list[str] = []
    chunk_counts: list[int] = []
    for text in texts:
        segments, _ = _plan_text_segments(
            text,
            primary_speaker=None,
            language_hint=request.language,
        )
        pieces = _sparrow_chunk_segments(segments)
        chunk_texts.extend(str(piece["text"]) for piece in pieces)
        chunk_counts.append(len(pieces))
    started = time.perf_counter()
    _log_synthesize_batch_stage(
        "sparrow_batch_start",
        pipeline="direct_sparrow",
        model=model_name,
        speaker=resolved_speaker,
        internal_speaker=internal_speaker,
        item_count=len(texts),
        chunk_count=len(chunk_texts),
        batch_size=len(chunk_texts),
        neural=request.neural,
        synth_kwargs=synth_kwargs,
        reference_url=bool(request.reference_url),
    )
    chunk_audios = await _synthesize_sparrow_batch(
        inference,
        chunk_texts,
        speaker=internal_speaker,
        neural=request.neural,
        **synth_kwargs,
    )
    audios = concat_chunk_audios(chunk_audios, chunk_counts)
    wall_seconds = time.perf_counter() - started

    sample_rate = inference.sample_rate
    audio_seconds = sum(float(len(audio)) / sample_rate for audio in audios) if sample_rate else 0.0
    _log_synthesize_batch_stage(
        "sparrow_batch_done",
        pipeline="direct_sparrow",
        model=model_name,
        output_count=len(audios),
        audio_seconds=round(audio_seconds, 6),
        wall_seconds=round(wall_seconds, 6),
        rtf=round(wall_seconds / audio_seconds, 6) if audio_seconds else 0.0,
        sample_rate=sample_rate,
    )
    if request.reference_url is not None:
        converted, converted_sample_rate = await _convert_generated_audio_to_sample_batch(
            source_audios=audios,
            source_sample_rates=[sample_rate for _ in audios],
            reference_url=request.reference_url,
            output_format=request.format,
        )
        items = []
        audio_seconds_total = 0.0
        for text, (encoded, audio_seconds) in zip(texts, converted):
            audio_seconds_total += audio_seconds
            items.append(
                BatchSynthesizeItem(
                    text=text,
                    audio_base64=base64.b64encode(encoded).decode("ascii"),
                    sample_rate=converted_sample_rate,
                    audio_seconds=audio_seconds,
                )
            )
        total_wall_seconds = time.perf_counter() - started
        response = BatchSynthesizeResponse(
            items=items,
            count=len(items),
            model=PUBLIC_SPARROW_MODEL,
            speaker=resolved_speaker,
            wall_seconds=total_wall_seconds,
            audio_seconds_total=audio_seconds_total,
            rtf=(total_wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
        )
        return response

    items: list[BatchSynthesizeItem] = []
    audio_seconds_total = 0.0
    for text, audio in zip(texts, audios):
        audio_seconds = float(len(audio)) / sample_rate if sample_rate else 0.0
        audio_seconds_total += audio_seconds
        if request.format == "mp3":
            encoded = _audio_to_mp3_bytes(audio, sample_rate)
        else:
            encoded = _audio_to_wav_bytes(audio, sample_rate)
        items.append(
            BatchSynthesizeItem(
                text=text,
                audio_base64=base64.b64encode(encoded).decode("ascii"),
                sample_rate=sample_rate,
                audio_seconds=audio_seconds,
            )
        )

    response = BatchSynthesizeResponse(
        items=items,
        count=len(items),
        model=PUBLIC_SPARROW_MODEL,
        speaker=resolved_speaker,
        wall_seconds=wall_seconds,
        audio_seconds_total=audio_seconds_total,
        rtf=(wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
    )
    return response


async def synthesize_multilingual_sparrow_batch(request: _SharedBatchSynthesizeRequest) -> BatchSynthesizeResponse:
    """Run real batched Sparrow synthesis for auto-routed multilingual text items."""
    if not _engine_enabled("pipertts"):
        raise HTTPException(status_code=503, detail="PiperTTS backend is disabled")
    if request.voice_id is not None:
        raise HTTPException(status_code=400, detail="voice_id requests must use configured voice synthesis")
    if request.model not in {None, PUBLIC_SPARROW_MODEL}:
        raise HTTPException(status_code=400, detail="model-specific requests must use direct Sparrow batching")

    texts = [text.strip() for text in request.texts]
    if any(not text for text in texts):
        raise HTTPException(status_code=400, detail="all texts must be non-empty")

    started = time.perf_counter()
    synth_kwargs = _synth_kwargs_from_request(request)
    item_segments: list[list[dict[str, Any]]] = []
    segment_groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    for item_idx, text in enumerate(texts):
        segments, _ = _plan_text_segments(
            text,
            primary_speaker=None,
            language_hint=request.language,
        )
        pieces = _sparrow_chunk_segments(segments)
        item_segments.append(pieces)
        for segment_idx, segment in enumerate(pieces):
            record = {**segment, "item_idx": item_idx, "segment_idx": segment_idx}
            segment_groups.setdefault(segment["model"], []).append(record)

    _log_synthesize_batch_stage(
        "auto_multilingual_routing",
        item_count=len(texts),
        item_segment_counts=[len(segments) for segments in item_segments],
        model_groups=[
            {
                "model": model_name,
                "segment_count": len(records),
                "item_indices": sorted({int(record["item_idx"]) for record in records}),
                "speakers": sorted({str(record["speaker"]) for record in records}),
                "languages": sorted({str(record["lang"]) for record in records}),
            }
            for model_name, records in segment_groups.items()
        ],
    )

    generated_segments: list[list[tuple[np.ndarray, int] | None]] = [
        [None for _ in segments]
        for segments in item_segments
    ]

    for model_name, records in segment_groups.items():
        inference = _get_inference(model_name)
        model_sample_rate = inference.sample_rate
        batch_texts = [record["text"] for record in records]
        batch_speakers = [
            _resolve_internal_speaker(model_name, record["speaker"], inference)
            for record in records
        ]
        batch_started = time.perf_counter()
        _log_synthesize_batch_stage(
            "sparrow_batch_start",
            pipeline="auto_multilingual",
            model=model_name,
            item_count=len(texts),
            segment_count=len(batch_texts),
            batch_size=len(batch_texts),
            speakers=sorted({str(speaker) for speaker in batch_speakers}),
            neural=request.neural,
            synth_kwargs=synth_kwargs,
            reference_url=bool(request.reference_url),
        )
        batch_audios = await _synthesize_sparrow_batch(
            inference,
            batch_texts,
            speaker=batch_speakers,
            neural=request.neural,
            **synth_kwargs,
        )
        audio_seconds = sum(float(len(audio)) / model_sample_rate for audio in batch_audios) if model_sample_rate else 0.0
        elapsed = time.perf_counter() - batch_started
        _log_synthesize_batch_stage(
            "sparrow_batch_done",
            pipeline="auto_multilingual",
            model=model_name,
            output_count=len(batch_audios),
            audio_seconds=round(audio_seconds, 6),
            wall_seconds=round(elapsed, 6),
            rtf=round(elapsed / audio_seconds, 6) if audio_seconds else 0.0,
            sample_rate=model_sample_rate,
        )
        for record, audio in zip(records, batch_audios):
            generated_segments[record["item_idx"]][record["segment_idx"]] = (audio, model_sample_rate)

    item_audios: list[np.ndarray] = []
    item_sample_rates: list[int] = []
    for segments in generated_segments:
        parts = [segment for segment in segments if segment is not None]
        if not parts:
            item_audios.append(np.zeros(0, dtype=np.int16))
            item_sample_rates.append(22050)
        elif len(parts) == 1:
            audio, source_rate = parts[0]
            item_audios.append(audio)
            item_sample_rates.append(source_rate)
        else:
            target_rate = parts[0][1]
            item_audios.append(np.concatenate([
                _resample_audio(audio, source_rate, target_rate)
                for audio, source_rate in parts
            ], axis=0))
            item_sample_rates.append(target_rate)

    if request.reference_url is not None:
        converted, converted_sample_rate = await _convert_generated_audio_to_sample_batch(
            source_audios=item_audios,
            source_sample_rates=item_sample_rates,
            reference_url=request.reference_url,
            output_format=request.format,
        )
        items = []
        audio_seconds_total = 0.0
        for text, (encoded, audio_seconds) in zip(texts, converted):
            audio_seconds_total += audio_seconds
            items.append(
                BatchSynthesizeItem(
                    text=text,
                    audio_base64=base64.b64encode(encoded).decode("ascii"),
                    sample_rate=converted_sample_rate,
                    audio_seconds=audio_seconds,
                )
            )
        wall_seconds = time.perf_counter() - started
        response = BatchSynthesizeResponse(
            items=items,
            count=len(items),
            model=PUBLIC_SPARROW_MODEL,
            speaker=None,
            wall_seconds=wall_seconds,
            audio_seconds_total=audio_seconds_total,
            rtf=(wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
        )
        return response

    items: list[BatchSynthesizeItem] = []
    audio_seconds_total = 0.0
    for text, audio, sample_rate in zip(texts, item_audios, item_sample_rates):
        audio_seconds = float(len(audio)) / sample_rate if sample_rate else 0.0
        audio_seconds_total += audio_seconds
        encoded = (
            _audio_to_mp3_bytes(audio, sample_rate)
            if request.format == "mp3"
            else _audio_to_wav_bytes(audio, sample_rate)
        )
        items.append(
            BatchSynthesizeItem(
                text=text,
                audio_base64=base64.b64encode(encoded).decode("ascii"),
                sample_rate=sample_rate,
                audio_seconds=audio_seconds,
            )
        )

    wall_seconds = time.perf_counter() - started
    response = BatchSynthesizeResponse(
        items=items,
        count=len(items),
        model=PUBLIC_SPARROW_MODEL,
        speaker=None,
        wall_seconds=wall_seconds,
        audio_seconds_total=audio_seconds_total,
        rtf=(wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
    )
    return response


def _voxcpm_speakable_paren_groups(text: str) -> str:
    """Demote parenthesized groups to spoken punctuation for the VoxCPM route.

    VoxCPM2's LM was pretrained on spoken-style text: an open ``(`` in the
    token stream reliably truncates generation (premature EOS, mid-word —
    e.g. "Simple requests (short prompt...) work correctly." produced only
    "Simple request"). Parentheses never reach the model; each balanced
    group becomes ``text, group, text`` (commas render correctly and
    fully), empty groups vanish, and leftover unbalanced parens are dropped
    while keeping their content; extra closers are dropped. No comma is left
    right before other punctuation: VoxCPM2 reads ``x, .`` as more to come
    and makes up words after the sentence ("... (if any)." rambled past the
    final period on every take). Square brackets
    pass through untouched (non-speech tags such as ``[laughter]``).
    espeak/Sparrow reads these glyphs natively, so this is applied only on
    the VoxCPM path.

    Single left-to-right pass with a paren stack: O(n) in text length,
    independent of nesting depth.
    """

    out: list[str] = []
    stack: list[int] = []  # `out` indices where each open paren's content starts
    for char in text:
        if char == "(":
            stack.append(len(out))
            continue
        if char == ")":
            if not stack:
                continue
            content_start = stack.pop()
            inner = "".join(out[content_start:]).strip(" ,")
            del out[content_start:]
            if inner:
                out.extend(f", {inner}, ")
            else:
                out.append(" ")
            continue
        out.append(char)
    text = "".join(out)
    text = re.sub(r"(?:\s*,\s*){2,}", ", ", text)
    text = re.sub(r"\s+,", ",", text)
    # Punctuation that starts a word (".NET") is not a clause end and keeps the comma.
    text = re.sub(r",\s*([.!?;:…。！？；：])(?![^\W_])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(", ")


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SHORT_LINE_MAX_WORDS = 5


def _voxcpm_short_line_words(text: str) -> int:
    """Words in ``text``: runs of letters, marks and digits; each CJK or kana character is one."""
    words = 0
    in_word = False
    for char in text:
        if _CJK_CHAR_RE.match(char):
            words += 1
            in_word = False
        elif unicodedata.category(char)[0] in "LMN":
            words += not in_word
            in_word = True
        else:
            in_word = False
    return words


def _voxcpm_end_short_line(text: str) -> str:
    """A full stop after a short line that ends on a letter or digit ("Prologue" -> "Prologue.").

    With one or a few words and no end, Falcon draws a different reading per seed: "Prologue"
    came out "ProTac" or "Pollock", "Epilogue" ran on for 4-6 s or grew syllables (about 6 in
    32 seeds; 1 in 32 with the full stop, no run-ons). A line the writer ended with any
    punctuation, a closing quote or a tag keeps it; longer lines are left as written.
    """
    end = text.rstrip()
    if (
        not end
        or unicodedata.category(end[-1])[0] not in "LMN"
        or _voxcpm_short_line_words(end) > _SHORT_LINE_MAX_WORDS
    ):
        return text
    return end + ("。" if _CJK_CHAR_RE.match(end[-1]) else ".")


# The model garbles "nghìn" after an n: "chín nghìn" came out as "chín không" in about half the takes
# (199.000đ heard as "199 không đồng"). "ngìn" is the same sound and read right every time.
_VI_NGHIN_RE = re.compile(r"\b(ng)h(?=i\u0300n\b|\u00ecn\b)", re.IGNORECASE)


def _voxcpm_respell(text: str, language: str | None) -> str:
    if _get_base_language(language or "") != "vi":
        return text
    return _VI_NGHIN_RE.sub(r"\1", text)


def _prepare_voxcpm_input(
    text: str,
    language: str | None,
    fallback_language: str | None = None,
) -> tuple[str, str]:
    # Numbers were spelled out before chunking (_verbalize_voxcpm_text).
    text = _voxcpm_end_short_line(_voxcpm_speakable_paren_groups(text))
    if language is None:
        language = _voxcpm_main_language(text, fallback_language)
    return _voxcpm_respell(text, language), language


def _voxcpm_main_language(text: str, fallback_language: str | None = None) -> str:
    runs = _voxcpm_language_runs(text, fallback_language)
    return max(runs, key=lambda run: len(run[0]))[1] if runs else fallback_language or "en-us"


def _voxcpm_language_runs(text: str, fallback_language: str | None = None) -> list[tuple[str, str]]:
    """Split text into runs of one script, each in the language covering most of it.

    The request locale is the splitter's main language: detection alone reads
    short texts as English ("Dimmi 7.", "Le train part le 14 juillet à
    9 h 30."), while text clearly in another language keeps its own. Runs break
    only where the script changes ("My mom said 我们3点见面"): within one script
    the splitter's word guesses even cut numbers ("2." | "750 ingressos." as
    Catalan). Text with no detectable language (bare numbers) takes the locale.
    """
    base = _get_base_language(fallback_language) if fallback_language else None
    hint = CLD2_LANGUAGE_CODES.get(base, base) if base else None
    runs: list[tuple[list[str], dict[str, int]]] = []
    run_script: str | None = None
    for segment in _get_multilingual_splitter().split(text, main_lang=hint).segments:
        undetected = segment.language == "und" or segment.script in ("Common", "Inherited")
        if not runs or not (undetected or run_script in (None, segment.script)):
            runs.append(([], {}))
            run_script = None
        parts, languages = runs[-1]
        parts.append(segment.text)
        if not undetected:
            run_script = segment.script
            # Without Sparrow routes the splitter is unconstrained and passes CLD2's
            # legacy codes through (Filipino as "tl"); the DP and LoRAs use "fil".
            language = _APPLICATION_LANGUAGE_CODES.get(segment.language, segment.language)
            languages[language] = languages.get(language, 0) + len(segment.text)
    return [
        ("".join(parts), max(languages, key=languages.__getitem__) if languages else fallback_language or "en-us")
        for parts, languages in runs
    ]


_DIGIT_RE = re.compile(r"\d")
_LETTERS_RE = re.compile(r"[^\W\d_]{2,}")


def _needs_front_end(text: str) -> bool:
    """A number, an all-caps word, a slash or a replacement rule's match ("Mr."): the front end's to read."""
    return (
        bool(_DIGIT_RE.search(text))
        or "/" in text
        or any(w.isupper() for w in _LETTERS_RE.findall(text))
        or _has_replacement(text)
    )


def _has_replacement(text: str) -> bool:
    """Whether a replacement rule matches the text; the rules only, no model. No rules file: none."""
    from ..piper.context_replacer import get_replacer

    try:
        return bool(get_replacer().find_matches(text))
    except FileNotFoundError:
        return False


def _verbalize_voxcpm_text(
    texts: list[str],
    languages: list[str | None],
    fallback_language: str | None = None,
) -> list[str]:
    """The text front end for VoxCPM (blocking): numbers, all-caps words and slashes read in context.

    VoxCPM reads written digits unreliably (Falcon v1.2 read 56% of number texts right as digits,
    98% as words), "WAR AND PEACE" as "War and PAC" and every slash as "slash". The semantic
    classifier decides each from the whole text: cardinal, year, ordinal or digit by digit for a
    number ("in 1982" is "in nineteen eighty-two", "1982 apples" "one thousand, nine hundred and
    eighty-two apples"), lower, Title or CAPS for an all-caps word, a pause, a join, "per" or the
    slash itself for a slash. Whole texts go in before chunking, so the chunk budget counts the
    words. Without an explicit language each language run is read in its own language.
    """
    if not (_engine_enabled("voxcpm") and _server_config.voxcpm.verbalize_numbers):
        return list(texts)
    runs = [
        (index, run_text, run_language)
        for index, (text, language) in enumerate(zip(texts, languages, strict=True))
        if _needs_front_end(text)
        for run_text, run_language in (
            [(text, language)] if language else _voxcpm_language_runs(text, fallback_language)
        )
    ]
    if not runs:
        return list(texts)
    _wait_for_engine_ready("aligner")  # on demand, the caller holds it (_verbalize_text)
    response = _semantic_client().call(
        "verbalize", {"items": [[run_text, run_language] for _, run_text, run_language in runs]}
    )
    spoken: dict[int, str] = {}
    for (index, _, _), text in zip(runs, response["data"]["texts"], strict=True):
        spoken[index] = spoken.get(index, "") + text
    return [spoken.get(index, text) for index, text in enumerate(texts)]


async def _verbalize_text(
    texts: list[str],
    languages: list[str | None],
    fallback_language: str | None = None,
) -> list[str]:
    """``_verbalize_voxcpm_text`` off the event loop, loading the aligner (its classifier) first."""
    if not (
        _engine_enabled("voxcpm")
        and _server_config.voxcpm.verbalize_numbers
        and any(_needs_front_end(text) for text in texts)
    ):
        return list(texts)
    await _await_engine_ready("aligner")
    return await asyncio.to_thread(_verbalize_voxcpm_text, texts, languages, fallback_language)


def _prepare_voxcpm_text(
    text: str,
    language: str | None,
    fallback_language: str | None = None,
) -> str:
    return _prepare_voxcpm_input(text, language, fallback_language)[0]


def _get_voxcpm_runtime() -> VoxCPMRuntime:
    if _voxcpm_runtime is None:
        raise HTTPException(status_code=503, detail="VoxCPM backend was not loaded at startup")
    return _voxcpm_runtime


def _resolve_voxcpm_lora_names(lora_names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    names = list(lora_names)
    if not names:
        return ()
    if len(names) != len(set(names)):
        raise HTTPException(status_code=400, detail="voxcpm_loras must not contain duplicates")
    max_loras = _server_config.voxcpm.max_loras_per_request
    if len(names) > max_loras:
        raise HTTPException(
            status_code=400,
            detail=f"voxcpm_loras supports at most {max_loras} entries per request",
        )
    unknown = sorted(name for name in names if not name or name not in _server_config.voxcpm.applicable_loras)
    if unknown:
        available = sorted(_server_config.voxcpm.applicable_loras)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported VoxCPM LoRAs {unknown}; available: {available}",
        )
    return tuple(names)


def _configured_voxcpm_locale_lora(language: str | None) -> str | None:
    if language is None:
        return None
    locale = _normalize_locale_with_region(language)
    return next(
        (
            lora
            for configured_locale, lora in _server_config.voxcpm.locale_loras.items()
            if _normalize_locale_with_region(configured_locale) == locale
        ),
        None,
    )


def _effective_voxcpm_lora_names(
    lora_names: list[str] | tuple[str, ...],
    language: str | None,
    language_override: bool = False,
) -> tuple[str, ...]:
    names = list(lora_names)
    configured_lora = (
        _configured_voxcpm_locale_lora(language) if language_override else None
    )
    if configured_lora and configured_lora not in names:
        names.append(configured_lora)
    return _resolve_voxcpm_lora_names(names)


async def _fetch_voxcpm_reference(reference_url: str) -> tuple[bytes, str]:
    parsed = urlsplit(reference_url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="reference_url must use http or https")

    # The bytes are the model's input and the cache's entry, so they are held — within the size a
    # voice reference has.
    try:
        audio = await fetch_bytes(
            reference_url, MAX_REFERENCE_BYTES, url_name="reference_url", timeout_seconds=30.0
        )
    except DownloadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return audio, _voxcpm_reference_format(reference_url)


async def _fetch_voice_sample(reference_url: str, dest: Path) -> Path:
    """A user's raw voice sample, fetched to ``dest`` for ffmpeg (``voice_enhance.fetch_sample``)."""
    try:
        return await fetch_voice_sample(reference_url, dest)
    except DownloadError as exc:
        raise InferenceOperationError(exc.status_code, str(exc)) from exc


#: Shorter than this, a stretch has no words to read (the model wants half a second at least).
MIN_TRANSCRIBE_SECONDS = 0.5


async def _stream_audio(
    url: str, start_seconds: float, end_seconds: float | None, cut_seconds: float = 0.0
) -> tuple[float | None, float | None, np.ndarray]:
    """A stretch of a remote recording as 16 kHz mono float32, fetched by range (media_stream).

    With ``cut_seconds``, an inner boundary (a ``start_seconds`` past 0, an ``end_seconds``) moves
    to the quietest moment of the seconds before it. Returns where the stretch starts and ends
    (``None``: the recording's end; a start of ``None``: the recording ended before it, no audio).
    """
    media = RemoteMedia(url, "audio_url", asyncio.get_running_loop())

    def read() -> tuple[float | None, float | None, np.ndarray]:
        start: float | None = start_seconds
        end = end_seconds
        if cut_seconds > 0:
            start = boundary_cut(media, start_seconds, cut_seconds) if start_seconds > 0 else 0.0
            if start is None:
                return None, None, np.zeros(0, dtype=np.float32)
            end = boundary_cut(media, end_seconds, cut_seconds) if end_seconds is not None else None
        return start, end, decode_window(media, start or 0.0, end)

    try:
        return await asyncio.to_thread(read)
    except DownloadError as exc:
        raise InferenceOperationError(exc.status_code, str(exc)) from exc
    except UndecodableMedia as exc:
        raise TranscribeInputError(str(exc)) from exc
    finally:
        await asyncio.to_thread(media.close)


async def _fetch_media_bytes(url: str, url_name: str) -> bytes:
    """An image to look at or audio to read, for the models that take the bytes themselves."""
    try:
        return await fetch_bytes(url, MAX_MEDIA_BYTES, url_name=url_name)
    except DownloadError as exc:
        raise InferenceOperationError(exc.status_code, str(exc)) from exc


def _voxcpm_reference_format(reference_url: str) -> str:
    return Path(urlsplit(reference_url).path).suffix.lower().lstrip(".") or "wav"


def _voxcpm_reference_cache_file(cache_dir: Path, reference_url: str) -> Path:
    digest = hashlib.sha256(reference_url.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.{_voxcpm_reference_format(reference_url)}"


def _read_cached_voxcpm_reference(path: Path) -> bytes | None:
    try:
        audio = path.read_bytes()
    except FileNotFoundError:
        return None
    # mtime is the LRU clock.
    with contextlib.suppress(FileNotFoundError):
        os.utime(path)
    return audio or None


def _store_cached_voxcpm_reference(path: Path, audio: bytes, max_files: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Other worker processes read this directory: publish whole files only.
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp_path.write_bytes(audio)
    os.replace(temp_path, path)

    entries: list[tuple[float, Path]] = []
    for entry in path.parent.iterdir():
        if entry.name.startswith(".") or not entry.is_file():
            continue
        with contextlib.suppress(FileNotFoundError):
            entries.append((entry.stat().st_mtime, entry))
    entries.sort()
    for _, entry in entries[: max(0, len(entries) - max_files)]:
        entry.unlink(missing_ok=True)


async def _load_voxcpm_reference(reference_url: str) -> tuple[bytes, str]:
    settings = _server_config.voxcpm
    bucket = reference_bucket(reference_url)
    cache_dir = _resolve_project_path(settings.reference_disk_cache_path)
    cache_file = _voxcpm_reference_cache_file(
        cache_dir if bucket == "saved" else cache_dir / bucket,
        reference_url,
    )
    audio = await asyncio.to_thread(_read_cached_voxcpm_reference, cache_file)
    if audio is not None:
        return ReferenceAudio(audio, bucket), _voxcpm_reference_format(reference_url)

    audio, audio_format = await _fetch_voxcpm_reference(reference_url)
    try:
        await asyncio.to_thread(
            _store_cached_voxcpm_reference,
            cache_file,
            audio,
            settings.reference_disk_cache_files[bucket],
        )
    except OSError as exc:
        _LOGGER.warning("Could not cache VoxCPM reference url=%s: %s", reference_url, exc)
    return ReferenceAudio(audio, bucket), audio_format


async def _download_voxcpm_reference(
    reference_url: str,
) -> tuple[bytes, str]:
    # Concurrent requests for one URL share a single disk read or fetch.
    task = _voxcpm_reference_download_tasks.get(reference_url)
    if task is None:
        task = asyncio.create_task(_load_voxcpm_reference(reference_url))
        _voxcpm_reference_download_tasks[reference_url] = task
        task.add_done_callback(lambda _: _voxcpm_reference_download_tasks.pop(reference_url, None))
    return await asyncio.shield(task)


async def _download_voxcpm_anchor(anchor_url: str) -> tuple[bytes, str] | None:
    # An anchor only holds the accent: if it can't be loaded, clone without it.
    try:
        return await _download_voxcpm_reference(anchor_url)
    except Exception as exc:
        _LOGGER.warning("VoxCPM anchor unavailable, cloning without it url=%s: %s", anchor_url, exc)
        return None


async def synthesize_voxcpm_batch(
    request: _SharedBatchSynthesizeRequest,
    *,
    reference_audio: bytes | None = None,
    reference_format: str | None = None,
    reference_audios: list[bytes | None] | None = None,
    reference_formats: list[str] | None = None,
    continuations: list[tuple[bytes, str, str] | None] | None = None,
    instructions: list[str | None] | None = None,
    line_encoders: list[StreamingMp3Encoder | None] | None = None,
) -> BatchSynthesizeResponse:
    """Synthesize one compatible request group with optimized nano-vLLM.

    A line with an encoder in ``line_encoders`` is encoded as it is generated,
    and its item carries that encoder's MP3.
    """
    if not _engine_enabled("voxcpm"):
        raise HTTPException(status_code=503, detail="VoxCPM backend is disabled")
    if request.options is not None:
        raise HTTPException(status_code=400, detail="Sparrow options are not valid for VoxCPM")

    texts = [text.strip() for text in request.texts]
    if any(not text for text in texts):
        raise HTTPException(status_code=400, detail="all texts must be non-empty")
    languages = request.languages or [
        _explicit_language(request.language, request.language_override)
    ] * len(texts)
    if len(languages) != len(texts):
        raise HTTPException(status_code=400, detail="VoxCPM languages length must match texts length")

    fallback_language = _configured_voice_language(request.voice_id, request.language)
    spoken_texts = await _verbalize_text(texts, languages, fallback_language)
    chunk_texts, chunk_counts = _chunk_voxcpm_texts(spoken_texts)
    chunk_languages = expand_chunks(languages, chunk_counts) or []
    chunk_seeds = expand_chunks(request.seeds, chunk_counts)
    chunk_reference_audios = expand_chunks(reference_audios, chunk_counts)
    chunk_reference_formats = expand_chunks(reference_formats, chunk_counts)
    if request.continuation:
        continuation_audio = await _download_voxcpm_reference(request.continuation_url)
        continuations = [(*continuation_audio, request.continuation_text)] * len(texts)
    elif request.anchor_url is not None and request.anchor_text is not None:
        loaded_anchor = await _download_voxcpm_anchor(request.anchor_url)
        if loaded_anchor is not None:
            continuations = [(*loaded_anchor, request.anchor_text)] * len(texts)
    if request.instruction is not None:
        instructions = [request.instruction] * len(texts)
    chunk_continuations = expand_chunks(continuations, chunk_counts)
    chunk_instructions = expand_chunks(instructions, chunk_counts)
    if len(chunk_texts) > len(texts):
        _log_synthesize_batch_stage(
            "text_chunking",
            backend="voxcpm",
            item_count=len(texts),
            chunk_count=len(chunk_texts),
            chunk_token_counts=[count_cl100k_tokens(chunk_text) for chunk_text in chunk_texts],
            hard_text_token_limit=_server_config.chunking.hard_text_token_limit,
        )

    await _await_engine_ready("voxcpm")
    runtime = _get_voxcpm_runtime()
    requested_loras = _effective_voxcpm_lora_names(
        request.voxcpm_loras,
        request.language,
        request.language_override,
    )
    try:
        lora_name = await runtime.resolve_lora_combination(requested_loras)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not apply VoxCPM LoRAs: {exc}") from exc
    prepared_inputs = [
        _prepare_voxcpm_input(text, language, fallback_language)
        for text, language in zip(chunk_texts, chunk_languages)
    ]
    prepared_texts = [prepared_text for prepared_text, _ in prepared_inputs]
    dp_languages = [dp_language for _, dp_language in prepared_inputs]
    if reference_audio is not None and reference_audios is not None:
        raise HTTPException(status_code=400, detail="VoxCPM received both shared and per-item reference audio")
    if request.reference_url is not None and (reference_audio is not None or reference_audios is not None):
        raise HTTPException(status_code=400, detail="VoxCPM received both inline and URL reference audio")
    resolved_reference_format = reference_format or "wav"
    if request.reference_url is not None:
        reference_audio, resolved_reference_format = await _download_voxcpm_reference(
            request.reference_url,
        )

    chunk_sinks = None
    if line_encoders is not None and any(line_encoders):
        chunk_sinks = []
        for encoder, chunk_count in zip(line_encoders, chunk_counts, strict=True):
            if encoder is None:
                chunk_sinks.extend([None] * chunk_count)
            else:
                chunk_sinks.extend(OrderedChunkAudio(encoder.write, chunk_count).sinks())

    started = time.perf_counter()
    chunk_audios = await runtime.synthesize_batch(
        prepared_texts,
        languages=dp_languages,
        seeds=chunk_seeds,
        reference_audio=reference_audio,
        reference_format=resolved_reference_format,
        reference_audios=chunk_reference_audios,
        reference_formats=chunk_reference_formats,
        lora_names=[lora_name] * len(prepared_texts),
        voice_descriptions=chunk_instructions,
        continuations=chunk_continuations,
        on_audio=chunk_sinks,
    )
    audios = concat_chunk_audios(chunk_audios, chunk_counts)
    generation_wall_seconds = time.perf_counter() - started
    sample_rate = runtime.sample_rate

    items = []
    for text, audio, encoder in zip(texts, audios, line_encoders or [None] * len(texts)):
        audio_seconds = float(len(audio)) / sample_rate if sample_rate else 0.0
        encoded = (
            await encoder.finish()
            if encoder is not None
            else _audio_to_mp3_bytes(audio, sample_rate)
            if request.format == "mp3"
            else _audio_to_wav_bytes(audio, sample_rate)
        )
        items.append(
            BatchSynthesizeItem(
                text=text,
                audio_base64=base64.b64encode(encoded).decode("ascii"),
                sample_rate=sample_rate,
                audio_seconds=audio_seconds,
            )
        )

    audio_seconds_total = sum(item.audio_seconds for item in items)
    wall_seconds = time.perf_counter() - started
    _log_synthesize_batch_stage(
        "voxcpm_batch_done",
        model=_server_config.voxcpm.model_id,
        loras=list(requested_loras),
        item_count=len(items),
        sample_rate=sample_rate,
        generation_wall_seconds=round(generation_wall_seconds, 6),
        wall_seconds=round(wall_seconds, 6),
        audio_seconds=round(audio_seconds_total, 6),
        rtf=round(wall_seconds / audio_seconds_total, 6) if audio_seconds_total else 0.0,
    )
    response = BatchSynthesizeResponse(
        items=items,
        count=len(items),
        model=_server_config.voxcpm.model_id,
        speaker=None,
        wall_seconds=wall_seconds,
        audio_seconds_total=audio_seconds_total,
        rtf=(wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
    )
    return response


async def _synthesize_voxcpm_items(
    records: list[tuple[int, BatchSynthesizeInputItem, str]],
    line_encoders: list[StreamingMp3Encoder | None] | None = None,
) -> BatchSynthesizeResponse:
    reference_keys = [item.reference_url for _, item, _ in records]
    unique_keys = list(dict.fromkeys(key for key in reference_keys if key is not None))
    continuation_keys = list(dict.fromkeys(item.continuation_url for _, item, _ in records if item.continuation))
    anchor_keys = list(dict.fromkeys(
        item.anchor_url for _, item, _ in records if item.anchor_url is not None and not item.continuation
    ))
    loaded_references, loaded_continuations, loaded_anchors = await asyncio.gather(
        asyncio.gather(*(_download_voxcpm_reference(reference_url) for reference_url in unique_keys)),
        asyncio.gather(*(_download_voxcpm_reference(url) for url in continuation_keys)),
        asyncio.gather(*(_download_voxcpm_anchor(anchor_url) for anchor_url in anchor_keys)),
    )
    loaded_by_key = dict(zip(unique_keys, loaded_references))
    continuations_by_key = dict(zip(continuation_keys, loaded_continuations))
    anchors_by_key = dict(zip(anchor_keys, loaded_anchors))
    reference_audios = [
        loaded_by_key[key][0] if key is not None else None
        for key in reference_keys
    ]
    reference_formats = [
        loaded_by_key[key][1] if key is not None else "wav"
        for key in reference_keys
    ]
    continuations = [
        (*continuations_by_key[item.continuation_url], item.continuation_text)
        if item.continuation
        else (*loaded_anchor, item.anchor_text)
        if item.anchor_text is not None and (loaded_anchor := anchors_by_key.get(item.anchor_url)) is not None
        else None
        for _, item, _ in records
    ]
    first = records[0][1]
    routing_languages = [
        _configured_voice_language(item.voice_id, item.language)
        for _, item, _ in records
    ]
    forced_languages = [
        _explicit_language(language, item.language_override)
        for language, (_, item, _) in zip(routing_languages, records, strict=True)
    ]
    return await synthesize_voxcpm_batch(
        _SharedBatchSynthesizeRequest(
            texts=[text for _, _, text in records],
            seeds=[item.seed for _, item, _ in records],
            reference_language=first.reference_language,
            language=routing_languages[0],
            language_override=first.language_override,
            languages=forced_languages,
            model=_server_config.voxcpm.model_id,
            voxcpm_loras=tuple(first.voxcpm_loras),
            options=first.options,
            format=first.format,
            neural=first.neural,
        ),
        reference_audios=reference_audios,
        reference_formats=reference_formats,
        continuations=continuations,
        instructions=[item.instruction for _, item, _ in records],
        line_encoders=line_encoders,
    )


_VOICE_DESIGN_SEED_LIMIT = 2**31


def _voice_design_description(description: str) -> str:
    cleaned = _voxcpm_instruction(description)
    if not cleaned:
        raise HTTPException(status_code=400, detail="description must contain words")
    return cleaned


async def synthesize_voice_designs(
    requests: list[VoiceDesignRequest],
) -> list[InferenceResult | BaseException]:
    """Speak each request's text in a voice designed from its description.

    Without a reference every generation invents a voice, so only the first
    chunk of a long text is designed; the remaining chunks are cloned from
    that chunk's audio so the whole text keeps one voice. All requests share
    one VoxCPM batch per phase. Per-request input errors come back in place
    of that request's result.
    """
    if not _engine_enabled("voxcpm"):
        raise HTTPException(status_code=503, detail="VoxCPM backend is disabled")
    await _await_engine_ready("voxcpm")
    runtime = _get_voxcpm_runtime()

    results: list[InferenceResult | BaseException | None] = [None] * len(requests)
    valid: list[tuple[int, VoiceDesignRequest, str, str | None]] = []
    for index, request in enumerate(requests):
        try:
            description = _voice_design_description(request.description)
            text = request.text.strip()
            if not text:
                raise HTTPException(status_code=400, detail="text must not be empty")
            lora_name = await runtime.resolve_lora_combination(
                _effective_voxcpm_lora_names([], request.language, request.language is not None)
            )
        except HTTPException as exc:
            results[index] = InferenceOperationError(exc.status_code, exc.detail)
        except (OSError, ValueError) as exc:
            results[index] = InferenceOperationError(400, f"Could not apply VoxCPM LoRAs: {exc}")
        else:
            valid.append((index, request, description, lora_name))
    if not valid:
        return [result for result in results if result is not None]

    seeds = [
        request.seed if request.seed is not None else secrets.randbelow(_VOICE_DESIGN_SEED_LIMIT)
        for _, request, _, _ in valid
    ]
    spoken_texts = await _verbalize_text(
        [request.text.strip() for _, request, _, _ in valid],
        [request.language for _, request, _, _ in valid],
    )
    chunk_texts, chunk_counts = _chunk_voxcpm_texts(spoken_texts)
    chunk_languages = expand_chunks([request.language for _, request, _, _ in valid], chunk_counts) or []
    prepared = [
        _prepare_voxcpm_input(text, language)
        for text, language in zip(chunk_texts, chunk_languages, strict=True)
    ]
    starts = [sum(chunk_counts[:item]) for item in range(len(valid))]
    started = time.perf_counter()

    designed = await runtime.synthesize_batch(
        [prepared[start][0] for start in starts],
        languages=[prepared[start][1] for start in starts],
        seeds=seeds,
        lora_names=[lora_name for _, _, _, lora_name in valid],
        voice_descriptions=[description for _, _, description, _ in valid],
    )
    chunk_audios: list[np.ndarray | None] = [None] * len(chunk_texts)
    for start, audio in zip(starts, designed, strict=True):
        chunk_audios[start] = audio

    rest = [
        (chunk_index, item)
        for item, (start, count) in enumerate(zip(starts, chunk_counts, strict=True))
        for chunk_index in range(start + 1, start + count)
    ]
    if rest:
        references = {
            item: _audio_to_wav_bytes(designed[item], runtime.sample_rate)
            for item in {item for _, item in rest}
        }
        cloned = await runtime.synthesize_batch(
            [prepared[chunk_index][0] for chunk_index, _ in rest],
            languages=[prepared[chunk_index][1] for chunk_index, _ in rest],
            seeds=[seeds[item] for _, item in rest],
            reference_audios=[references[item] for _, item in rest],
            reference_formats=["wav"] * len(rest),
            lora_names=[valid[item][3] for _, item in rest],
        )
        for (chunk_index, _), audio in zip(rest, cloned, strict=True):
            chunk_audios[chunk_index] = audio

    audios = concat_chunk_audios([audio for audio in chunk_audios if audio is not None], chunk_counts)
    sample_rate = runtime.sample_rate
    for (index, request, description, _), audio, seed in zip(valid, audios, seeds, strict=True):
        encoded = (
            _audio_to_mp3_bytes(audio, sample_rate)
            if request.format == "mp3"
            else _audio_to_wav_bytes(audio, sample_rate)
        )
        results[index] = InferenceResult(
            kind="audio",
            content_type="audio/mpeg" if request.format == "mp3" else "audio/wav",
            audio=encoded,
            data={"seed": seed, "description": description},
        )
    audio_seconds_total = sum(len(audio) for audio in audios) / sample_rate if sample_rate else 0.0
    wall_seconds = time.perf_counter() - started
    _log_synthesize_batch_stage(
        "voxcpm_voice_design_done",
        model=_server_config.voxcpm.model_id,
        item_count=len(valid),
        chunk_count=len(chunk_texts),
        wall_seconds=round(wall_seconds, 6),
        audio_seconds=round(audio_seconds_total, 6),
        rtf=round(wall_seconds / audio_seconds_total, 6) if audio_seconds_total else 0.0,
    )
    return [result for result in results if result is not None]


def _batch_item_pipeline(item: BatchSynthesizeInputItem) -> str:
    resolved_model = _resolve_api_model(item.model)
    if _voice_request_routes_to_voxcpm(
        voice_id=item.voice_id,
        reference_url=item.reference_url,
        language=item.language,
        model=resolved_model,
        reference_language=item.reference_language,
    ):
        return "voxcpm"
    if _voice_reference_requires_seed_vc(
        voice_id=item.voice_id,
        reference_url=item.reference_url,
        language=item.language,
    ):
        return "sparrow_reference"
    if _explicit_language(item.language, item.language_override) is not None:
        return "sparrow_forced_language"
    return "sparrow"


_BATCH_PER_ITEM_FIELDS = frozenset({
    "text",
    "ssml",
    "seed",
    "language_override",
    "anchor_url",
    "anchor_text",
    "instruction",
    "continuation",
    "continuation_url",
    "continuation_text",
})
_BATCH_PIPELINE_PER_ITEM_FIELDS = {
    "voxcpm": frozenset({"reference_url", "reference_language", "language", "voice_id"}),
}


def _batch_item_compatibility_key(item: BatchSynthesizeInputItem) -> _BatchCompatibilityKey:
    """Hash every setting that must be shared by one backend batch call."""
    pipeline = _batch_item_pipeline(item)
    per_item_fields = _BATCH_PER_ITEM_FIELDS | _BATCH_PIPELINE_PER_ITEM_FIELDS.get(
        pipeline,
        frozenset(),
    )
    config = {
        key: value
        for key, value in item.model_dump(mode="json").items()
        if key not in per_item_fields
    }
    config["pipeline"] = pipeline

    # LoRA composition is additive, so request order does not affect inference.
    compatibility_loras = list(item.voxcpm_loras)
    if pipeline == "voxcpm":
        compatibility_loras = list(
            _effective_voxcpm_lora_names(
                compatibility_loras,
                item.language,
                item.language_override,
            )
        )
    config["voxcpm_loras"] = sorted(compatibility_loras)
    if config.get("language") is not None:
        config["language"] = _normalize_locale_with_region(config["language"])
    if pipeline == "voxcpm":
        config["model"] = _server_config.voxcpm.model_id
    elif pipeline == "sparrow":
        config["model"] = _resolve_api_model(item.model) or PUBLIC_SPARROW_MODEL
    if pipeline.startswith("sparrow"):
        effective_options = {
            key: value
            for key, value in (config.get("options") or {}).items()
            if value is not None
        }
        config["options"] = effective_options or None

    return _BatchCompatibilityKey.from_config(config)


def _validate_batch_item(item: BatchSynthesizeInputItem, item_idx: int) -> str:
    if item.text and item.ssml:
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: Provide either 'text' or 'ssml', not both")
    if item.ssml is not None:
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: SSML is not supported in /synthesize/batch")
    if item.text is None or not item.text.strip():
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: text is required")
    if item.reference_url is not None and item.voice_id is None:
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: 'reference_url' requires 'voice_id'")
    if item.voice_id is not None and item.reference_url is None:
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: voices require 'reference_url'")
    resolved_model = _resolve_api_model(item.model)
    if _is_voxcpm_model(resolved_model) and item.reference_url is None:
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: model='voxcpm' requires 'reference_url'")
    routes_to_voxcpm = _voice_request_routes_to_voxcpm(
        voice_id=item.voice_id,
        reference_url=item.reference_url,
        language=item.language,
        model=resolved_model,
        reference_language=item.reference_language,
    )
    if item.voxcpm_loras and not routes_to_voxcpm:
        raise HTTPException(status_code=400, detail=f"items[{item_idx}]: 'voxcpm_loras' requires model='voxcpm'")
    if item.voxcpm_loras:
        try:
            _resolve_voxcpm_lora_names(item.voxcpm_loras)
        except HTTPException as exc:
            raise HTTPException(status_code=exc.status_code, detail=f"items[{item_idx}]: {exc.detail}") from exc
    return item.text.strip()


def _shared_batch_from_items(records: list[tuple[int, BatchSynthesizeInputItem, str]]) -> _SharedBatchSynthesizeRequest:
    first = records[0][1]
    pipeline = _batch_item_pipeline(first)
    root_voice = _configured_root_voice_for_voice_id(first.voice_id)
    native_root_voice = root_voice is not None and pipeline in {
        "sparrow",
        "sparrow_forced_language",
    }
    forced_languages = [
        _explicit_language(
            _configured_voice_language(item.voice_id, item.language),
            item.language_override,
        )
        for _, item, _ in records
    ]
    return _SharedBatchSynthesizeRequest(
        texts=[text for _, _, text in records],
        seeds=[item.seed for _, item, _ in records],
        voice_id=first.voice_id if native_root_voice else None,
        # Root-voice batches need the reference to convert the languages
        # the voice cannot speak. VoxCPM uses it as the cloning reference.
        reference_url=(
            first.reference_url
            if pipeline in {"voxcpm", "sparrow_reference"}
            or _configured_root_voice_for_voice_id(first.voice_id) is not None
            else None
        ),
        reference_language=first.reference_language,
        language=_configured_voice_language(first.voice_id, first.language),
        language_override=first.language_override,
        languages=forced_languages,
        model=_resolve_api_model(first.model),
        voxcpm_loras=tuple(first.voxcpm_loras),
        options=first.options,
        format=first.format,
        neural=first.neural,
    )


_BATCH_PIPELINE_PRIORITY = {
    "sparrow": 0,
    "sparrow_forced_language": 0,
    "sparrow_reference": 1,
    "voxcpm": 2,
}


def _plan_synthesis_batches(
    items: list[BatchSynthesizeInputItem],
) -> list[_SynthesisBatchPlan]:
    """Resolve routes once, then partition requests by actual backend compatibility."""
    groups: OrderedDict[
        _BatchCompatibilityKey,
        tuple[str, list[tuple[int, BatchSynthesizeInputItem, str]]],
    ] = OrderedDict()
    for item_idx, item in enumerate(items):
        text = _validate_batch_item(item, item_idx)
        pipeline = _batch_item_pipeline(item)
        key = _batch_item_compatibility_key(item)
        if key not in groups:
            groups[key] = (pipeline, [])
        groups[key][1].append((item_idx, item, text))

    plans = [
        _SynthesisBatchPlan(
            compatibility_key=key,
            pipeline=pipeline,
            records=records,
        )
        for key, (pipeline, records) in groups.items()
    ]
    return sorted(
        plans,
        key=lambda plan: _BATCH_PIPELINE_PRIORITY.get(plan.pipeline, 99),
    )


async def _execute_synthesis_batch_plan(
    plan: _SynthesisBatchPlan,
    line_encoders: list[StreamingMp3Encoder | None] | None = None,
) -> BatchSynthesizeResponse:
    records = plan.records
    shared_request = _shared_batch_from_items(records)
    if plan.pipeline == "voxcpm":
        return await _synthesize_voxcpm_items(records, line_encoders)
    if _configured_root_voice_for_voice_id(shared_request.voice_id) is not None:
        return await synthesize_configured_voice_batch(shared_request)
    forced_language = (shared_request.languages or [None])[0]
    if forced_language is not None:
        await _await_engine_ready("pipertts")
        _, forced_speaker, forced_model = _resolve_forced_language(forced_language)
        return await synthesize_sparrow_batch(
            _SharedBatchSynthesizeRequest(
                texts=shared_request.texts,
                reference_url=shared_request.reference_url,
                model=forced_model,
                options=shared_request.options,
                format=shared_request.format,
                neural=shared_request.neural,
            ),
            speaker=forced_speaker,
        )
    await _await_engine_ready("pipertts")
    if shared_request.model in {None, PUBLIC_SPARROW_MODEL}:
        return await synthesize_multilingual_sparrow_batch(shared_request)
    return await synthesize_sparrow_batch(shared_request)


async def synthesize_mixed_batch(request: BatchSynthesizeRequest) -> BatchSynthesizeResponse:
    """Group independent /synthesize-shaped inputs and run compatible real batches."""
    started = time.perf_counter()
    plans = _plan_synthesis_batches(request.items)

    _log_synthesize_batch_stage(
        "request_grouping",
        item_count=len(request.items),
        group_count=len(plans),
        groups=[
            {
                "group_index": group_idx,
                "config_hash": plan.compatibility_key.digest,
                "pipeline": plan.pipeline,
                "item_indices": [item_idx for item_idx, _, _ in plan.records],
                "count": len(plan.records),
                "voice_ids": [item.voice_id for _, item, _ in plan.records],
                "reference_url": bool(plan.records[0][1].reference_url),
                "languages": [item.language for _, item, _ in plan.records],
                "model": plan.records[0][1].model,
                "format": plan.records[0][1].format,
                "neural": plan.records[0][1].neural,
            }
            for group_idx, plan in enumerate(plans)
        ],
    )

    output_items: list[BatchSynthesizeItem | None] = [None for _ in request.items]
    group_results: list[BatchSynthesizeResponse] = []

    for group_idx, plan in enumerate(plans):
        compatibility_key = plan.compatibility_key
        records = plan.records
        shared_request = _shared_batch_from_items(records)
        group_started = time.perf_counter()
        _log_synthesize_batch_stage(
            "group_start",
            group_index=group_idx,
            config_hash=compatibility_key.digest,
            item_indices=[item_idx for item_idx, _, _ in records],
            item_count=len(records),
            voice_ids=[item.voice_id for _, item, _ in records],
            reference_url=bool(shared_request.reference_url),
            languages=[item.language for _, item, _ in records],
            model=shared_request.model,
            format=shared_request.format,
        )
        group_result = await _execute_synthesis_batch_plan(plan)

        _log_synthesize_batch_stage(
            "group_done",
            group_index=group_idx,
            config_hash=compatibility_key.digest,
            item_count=len(records),
            output_count=len(group_result.items),
            model=group_result.model,
            speaker=group_result.speaker,
            audio_seconds=round(group_result.audio_seconds_total, 6),
            wall_seconds=round(time.perf_counter() - group_started, 6),
            group_rtf=round(group_result.rtf, 6),
        )
        _log_synthesize_batch_summary(
            group_index=group_idx,
            item_indices=[item_idx for item_idx, _, _ in records],
            item_count=len(records),
            output_count=len(group_result.items),
            voice_id=shared_request.voice_id,
            reference_url=bool(shared_request.reference_url),
            language=shared_request.language,
            model=group_result.model,
            speaker=group_result.speaker,
            format=shared_request.format,
            audio_seconds=round(group_result.audio_seconds_total, 6),
            wall_seconds=round(time.perf_counter() - group_started, 6),
            rtf=round(group_result.rtf, 6),
        )
        group_results.append(group_result)
        for (item_idx, _, _), result_item in zip(records, group_result.items):
            output_items[item_idx] = result_item

    items = [item for item in output_items if item is not None]
    if len(items) != len(request.items):
        raise RuntimeError("internal batch response ordering error")

    audio_seconds_total = sum(item.audio_seconds for item in items)
    wall_seconds = time.perf_counter() - started
    models = {result.model for result in group_results}
    speakers = {result.speaker for result in group_results}
    return BatchSynthesizeResponse(
        items=items,
        count=len(items),
        model=next(iter(models)) if len(models) == 1 else "mixed",
        speaker=next(iter(speakers)) if len(speakers) == 1 else None,
        wall_seconds=wall_seconds,
        audio_seconds_total=audio_seconds_total,
        rtf=(wall_seconds / audio_seconds_total) if audio_seconds_total else 0.0,
    )


@dataclass(frozen=True)
class InferenceResult:
    """Transport-independent result returned by the preloaded inference session.

    ``data`` is the payload of a json result; on an audio result it carries
    extra fields reported alongside the audio (e.g. voice-enhance ``locale``).

    An audio result is either ``audio``, synthesized in this process, or ``file``, written by the
    media runtime: a render is a video of up to gigabytes, so it stays a file and is streamed to
    its artifact from there. ``scratch`` is the directory those files are in, and whoever has
    finished with the result — the upload, or the sync route that answered with it — calls
    :meth:`release` to delete it.
    """

    kind: Literal["audio", "json"]
    content_type: str | None = None
    audio: bytes | None = None
    file: "ResultFile | None" = None
    data: dict[str, Any] | None = None
    # Further files of an audio result, by name (a continuable clip's ``lastFrame``): each is
    # uploaded as its own Taskflow artifact (``artifactIds[name]`` in the lease payload).
    files: dict[str, "ResultFile"] | None = None
    scratch: Path | None = None

    @property
    def size(self) -> int:
        """How many bytes the audio is — asked of the filesystem, never by reading the file."""
        if self.audio is not None:
            return len(self.audio)
        return self.file.size if self.file is not None else 0

    @property
    def source(self) -> bytes | Path:
        """What the audio is sent from: the bytes themselves, or the file holding them."""
        if self.audio is not None:
            return self.audio
        return self.file.source if self.file is not None else b""

    def release(self) -> None:
        """Deletes the result's files. Called once, by whoever finished with the result."""
        if self.scratch is not None:
            shutil.rmtree(self.scratch, ignore_errors=True)


@dataclass(frozen=True)
class ResultFile:
    """One file of a result: its media type, and its bytes or the file that holds them."""

    content_type: str
    content: bytes | None = None
    path: Path | None = None

    @property
    def size(self) -> int:
        if self.content is not None:
            return len(self.content)
        return self.path.stat().st_size if self.path is not None else 0

    @property
    def source(self) -> bytes | Path:
        """What the artifact is sent from: the bytes themselves, or the file holding them."""
        if self.content is not None:
            return self.content
        return self.path if self.path is not None else b""

    def read(self) -> bytes:
        """The file's bytes, for the one caller that was asked for them: /task/sync."""
        if self.content is not None:
            return self.content
        return self.path.read_bytes() if self.path is not None else b""


async def _apply_audio_adjustments(
    result: InferenceResult,
    request: SynthesizeRequest,
) -> InferenceResult:
    """Apply the request's speed/pitch/volume, effect and pauses to synthesized audio."""
    if result.kind != "audio" or (
        request.speed == 1.0
        and request.pitch == 1.0
        and request.volume == 1.0
        and not request.pause_before
        and not request.pause_after
        and request.effect is None
    ):
        return result
    if not result.audio:
        raise RuntimeError("cannot adjust an empty inference result")

    audio_format: Literal["mp3", "wav"] = (
        "mp3" if result.content_type == "audio/mpeg" else "wav"
    )
    audio = await asyncio.to_thread(
        adjust_audio,
        result.audio,
        input_format=audio_format,
        output_format=audio_format,
        speed=request.speed,
        pitch=request.pitch,
        volume=request.volume,
        pause_before=request.pause_before,
        pause_after=request.pause_after,
        effect=request.effect,
    )
    return InferenceResult(
        kind="audio",
        content_type=result.content_type,
        audio=audio,
    )


def _word_timestamp(text: str, word: dict[str, Any]) -> dict[str, Any]:
    # An aligned unit runs up to the next word: report the word itself, without the whitespace.
    start, end = int(word["source_start"]), int(word["source_end"])
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    def timing(start_char: int, end_char: int, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "text": text[start_char:end_char],
            "start": round(float(item["start_seconds"]), 3),
            "end": round(float(item["end_seconds"]), 3),
            "charStart": start_char,
            "charEnd": end_char,
        }

    # Tokens are characters (a letter, a CJK or kana character, a Hangul syllable); a word
    # whose characters can't be timed one by one is a single token.
    tokens = [
        timing(int(token["source_start"]), int(token["source_end"]), token)
        for token in word.get("tokens") or ()
    ]
    return {**timing(start, end, word), "tokens": tokens or [timing(start, end, word)]}


# A CJK character is a token of its own; other tokens run between spaces.
_TIMESTAMP_TOKEN_RE = re.compile(
    r"[぀-ヿ㐀-鿿豈-﫿]|[^\s぀-ヿ㐀-鿿豈-﫿]+"
)


def _source_word_timestamps(
    text: str,
    spoken: str,
    words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Move words aligned on the spoken text onto the text it was spoken from.

    The tokens of the two texts are matched by edit script; a run of changed
    tokens (1987 -> nineteen eighty-seven) maps every spoken word onto the
    whole written run, and words that land on the same written span become
    one timestamp. Character tokens move with unchanged written tokens; a word
    with any spoken-only character keeps one token over its written span.
    """
    source = [match.span() for match in _TIMESTAMP_TOKEN_RE.finditer(text)]
    target = [match.span() for match in _TIMESTAMP_TOKEN_RE.finditer(spoken)]
    origins: list[tuple[int, int] | None] = [None] * len(target)
    opcodes = [
        tuple(opcode)
        for opcode in Levenshtein.opcodes(
            [text[start:end] for start, end in source],
            [spoken[start:end] for start, end in target],
        )
    ]
    char_origins: dict[int, int] = {}
    index = 0
    while index < len(opcodes):
        tag, i1, i2, j1, j2 = opcodes[index]
        if tag == "equal":
            for offset in range(j2 - j1):
                origins[j1 + offset] = source[i1 + offset]
                spoken_start, spoken_end = target[j1 + offset]
                for position in range(spoken_end - spoken_start):
                    char_origins[spoken_start + position] = source[i1 + offset][0] + position
            index += 1
            continue
        while index + 1 < len(opcodes) and opcodes[index + 1][0] != "equal":
            index += 1
            _, _, i2, _, j2 = opcodes[index]
        for position in range(j1, j2):
            origins[position] = (source[i1][0], source[i2 - 1][1]) if i2 > i1 else None
        index += 1

    def source_tokens(word: dict[str, Any]) -> list[dict[str, Any]] | None:
        moved = []
        for piece in word.get("tokens") or ():
            first = char_origins.get(int(piece["source_start"]))
            last = char_origins.get(int(piece["source_end"]) - 1)
            if first is None or last is None or last - first != int(piece["source_end"]) - 1 - int(piece["source_start"]):
                return None
            moved.append({**piece, "source_start": first, "source_end": last + 1})
        return moved or None

    mapped: list[dict[str, Any]] = []
    pending_start: float | None = None
    token = 0
    for word in words:
        tokens = source_tokens(word)
        start, end = int(word["source_start"]), int(word["source_end"])
        while token < len(target) and target[token][1] <= start:
            token += 1
        spans = []
        for (token_start, _), origin in zip(target[token:], origins[token:]):
            if token_start >= end:
                break
            if origin is not None:
                spans.append(origin)
        if not spans:
            # Spoken words with nothing written under them join a neighbour.
            if mapped:
                mapped[-1]["end_seconds"] = word["end_seconds"]
                mapped[-1]["tokens"] = None
            elif pending_start is None:
                pending_start = word["start_seconds"]
            continue
        source_start = min(span[0] for span in spans)
        source_end = max(span[1] for span in spans)
        if mapped and source_start < mapped[-1]["source_end"]:
            mapped[-1]["source_end"] = max(mapped[-1]["source_end"], source_end)
            mapped[-1]["end_seconds"] = word["end_seconds"]
            mapped[-1]["tokens"] = mapped[-1]["tokens"] + tokens if mapped[-1]["tokens"] and tokens else None
            continue
        mapped.append(
            {
                **word,
                "start_seconds": word["start_seconds"] if pending_start is None else pending_start,
                "source_start": source_start,
                "source_end": source_end,
                "tokens": tokens if pending_start is None else None,
            }
        )
        pending_start = None
    # A word whose characters were not all written (1987 -> nineteen eighty-seven)
    # gets one token: _word_timestamp spans it over the word.
    return mapped


async def _timed_words(
    text: str,
    audio: np.ndarray,
    sample_rate: int,
    language: str | None,
    read_language: str | None,
    forced_language: str | None,
    voice_id: str | None = None,
) -> list[dict[str, Any]]:
    """The words of ``text`` and when each one is said in ``audio``.

    The one way this worker times words: synthesis times its own take with it
    as the take is made, and ``force-align`` times a take that was made before
    with the same inputs, so both answer with the same words.

    ``language`` hints the aligner, ``read_language`` is the language the
    numbers are read in (``None`` reads each language run in its own, falling
    back to the voice's), and ``forced_language`` pins the aligner to one.
    """
    if not text.strip():
        return []
    # The aligner can't read digits: align the words the numbers were spoken as.
    spoken = (await _verbalize_text([text], [read_language], _configured_voice_language(voice_id, language)))[0]
    words = await _align_words(spoken, audio, sample_rate, language, forced_language)
    if spoken != text:
        words = _source_word_timestamps(text, spoken, words)
    return [_word_timestamp(text, word) for word in words]


async def _add_word_timestamps(
    result: InferenceResult,
    request: SynthesizeRequest,
) -> InferenceResult:
    """Force-align the finished audio to the spoken text when the request asks for timestamps."""
    if not request.timestamps or result.kind != "audio" or not result.audio:
        return result
    text = parse_ssml(request.ssml).text if request.ssml is not None else request.text or ""
    explicit_language = _explicit_language(request.language, request.language_override)
    # Decoded by ffmpeg to its last frame, as force-align decodes a take. A
    # streamed take is an MP3 with no Xing frame: libsndfile takes its length
    # from the first frame's bitrate, reads only that much of a VBR take, and the
    # aligner then packs every word into the part it was given.
    audio = await asyncio.to_thread(decode_transcribe_audio, result.audio)
    sample_rate = TRANSCRIBE_SAMPLE_RATE
    try:
        timestamps = await _timed_words(
            text,
            audio,
            sample_rate,
            request.language,
            explicit_language,
            explicit_language,
            request.voice_id,
        )
    except ChildWorkerDied:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # The take is done: timings that can't be made (number reading, alignment)
        # are estimated instead of failing it.
        _LOGGER.warning("Word timestamps failed (%s); estimating them", exc)
        timestamps = [
            _word_timestamp(text, word) for word in _estimated_word_timestamps(text, audio, sample_rate)
        ]
    return InferenceResult(
        kind="audio",
        content_type=result.content_type,
        audio=result.audio,
        data={**(result.data or {}), "timestamps": timestamps},
    )


class InferenceOperationError(RuntimeError):
    """An inference failure with retry semantics independent of HTTP."""

    def __init__(self, status_code: int, detail: Any):
        self.status_code = status_code
        self.detail = detail
        super().__init__(str(detail))


async def _load_speech_engine(engine: str, client: EngineClient) -> dict[str, Any]:
    """Load one engine into the shared speech process and return its health data.

    The process is shared, so a load must not restart it under the engines
    already serving there. A dead process is respawned by ``call``. A failed
    load restarts the process so the retry starts from a fresh CUDA context
    (an in-process retry can inherit a broken one); the engines that were
    serving from it are reloaded.
    """
    try:
        response = await asyncio.to_thread(client.call, "load")
    except Exception as exc:
        if not isinstance(exc, ChildWorkerDied):
            await asyncio.to_thread(client.worker.stop)
        for sibling in _worker_name_to_engines(client.worker.name):
            if sibling != engine and _engine_state(sibling).status == "ready":
                _LOGGER.error("Speech worker restarted after %s failed to load; reloading %s", engine, sibling)
                _schedule_engine_reload(sibling)
        raise
    return dict(response.get("data") or {})


async def _load_sparrow_engine() -> None:
    global _sparrow_model_info
    with _logged_startup_step("sparrow_worker", preload_models=_preloaded_piper_models()):
        data = await _load_speech_engine("pipertts", _ensure_sparrow_worker())
        _sparrow_model_info = dict(data.get("models") or {})
        _LOGGER.info("Sparrow worker loaded models=%s", list(_sparrow_model_info.keys()))


async def _load_voxcpm_engine() -> None:
    global _voxcpm_runtime
    config = _server_config.voxcpm
    with _logged_startup_step(
        "voxcpm_nanovllm",
        model=config.model_path,
        model_id=config.model_id,
        device=config.device,
        kv_blocks=config.num_kvcache_blocks,
    ):
        previous = _voxcpm_runtime
        _voxcpm_runtime = None
        if previous is not None:
            await previous.stop()
        # The VoxCPM runtime owns GPU models in this process too (the DP
        # duration budget); ``stop()`` only drops the references. Return their
        # cached blocks to the driver before allocating the replacement.
        await asyncio.to_thread(_release_gpu_cache)
        runtime = VoxCPMRuntime(config.model_dump(mode="python"))
        try:
            await runtime.start()
        except BaseException:
            # A runtime that failed to start must not leave a child process
            # holding GPU memory behind for the next attempt.
            with contextlib.suppress(Exception):
                await runtime.stop()
            raise
        _voxcpm_runtime = runtime


async def _load_transcribe_engine() -> None:
    config = _server_config.transcribe
    with _logged_startup_step("transcribe_worker", model=config.model, device=config.device):
        worker = _ensure_transcribe_worker()
        worker.stop()
        # The child loads Qwen3-ASR before it reads its first request, so "health" returns once it is ready.
        await asyncio.to_thread(worker.call, "health")


async def _load_media_engine() -> None:
    config = _server_config.media
    with _logged_startup_step("media_runtime", runtime_dir=config.runtime_dir, features=config.features()):
        runtime = _ensure_media_runtime()
        # A reload replaces the child: stop the old one, then wait for the new one's models to load.
        # Stopping waits for it to leave, which is not the event loop's to wait for.
        await asyncio.to_thread(runtime.stop)
        await runtime.ensure_ready()


async def _load_gpu_render_engine() -> None:
    """Nothing to load: Chrome starts with each job and leaves with it. Being loaded is what keeps its
    footprint free on the card."""


async def _load_seed_vc_engine() -> None:
    global _seed_vc_info
    with _logged_startup_step(
        "seed_vc_worker",
        device=_server_config.seed_vc.device,
        root=_server_config.seed_vc.root,
    ):
        _seed_vc_info = await _load_speech_engine("seed_vc", _ensure_seed_vc_worker())


async def _load_aligner_engine() -> None:
    """The CTC aligner, and the semantic classifier when VoxCPM has its text front end, in the speech process."""
    config = _server_config.aligner
    with _logged_startup_step("ctc_aligner", model=config.model, device=config.device, dtype=config.dtype):
        await _load_speech_engine("aligner", _aligner_client())
    if _engine_enabled("voxcpm") and _server_config.voxcpm.verbalize_numbers:
        with _logged_startup_step("semantic_classifier", device=_server_config.pipertts.text_preprocessor_device):
            await _load_speech_engine("aligner", _semantic_client())


_ENGINE_LOADERS: dict[str, Callable[[], Awaitable[None]]] = {
    "pipertts": _load_sparrow_engine,
    "voxcpm": _load_voxcpm_engine,
    "seed_vc": _load_seed_vc_engine,
    "aligner": _load_aligner_engine,
    "transcribe": _load_transcribe_engine,
    "gpu_render": _load_gpu_render_engine,
    "media": _load_media_engine,
}
_engine_reload_tasks: dict[str, asyncio.Task[None]] = {}
_ENGINE_RELOAD_BACKOFF_SECONDS = 10.0
_engine_reload_failures: dict[str, int] = {}


def _max_engine_reload_failures() -> int:
    """Consecutive failed loads of one engine before we hard-restart.

    Read lazily (not at import time) so a value in ``.env`` is honoured, since
    the dotenv file is only loaded once the worker starts.
    """
    try:
        return max(1, int(os.environ.get("LZAI_MAX_ENGINE_RELOAD_FAILURES", "3")))
    except ValueError:
        return 3


async def _run_engine_loader(engine: str, loader: Callable[[], Awaitable[None]]) -> None:
    try:
        # Reloading an engine in-process is not a fresh process: return this
        # process' cached CUDA blocks to the driver first so the new engine
        # does not OOM against memory a full restart would have released.
        await asyncio.to_thread(_release_gpu_cache)
        await loader()
        _engine_reload_failures[engine] = 0
        _mark_engine_ready(engine)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        _LOGGER.exception("Failed loading %s backend", engine)
        _mark_engine_failed(engine, exc)
        failures = _engine_reload_failures.get(engine, 0) + 1
        _engine_reload_failures[engine] = failures
        if failures >= _max_engine_reload_failures():
            # In-process recovery is not working. A manual pm2 restart always
            # frees the GPU because it replaces the whole process tree and the
            # CUDA allocator; do exactly that so we stop looping with resident
            # memory instead of serving errors forever.
            hard_exit(
                f"{engine} backend failed to load {failures}x in a row: {exc}"
            )


async def _residency_load(group: str) -> None:
    """On-demand mode: load one residency group's engines (raises when one fails to load).

    Engines whose model sets are still downloading are skipped; the first job that needs one
    once they are in loads it into the group (``_await_engine_ready``).
    """
    for engine in _group_engines(group):
        if engine in _deferred_engines:
            continue
        _mark_engine_loading(engine)
        await _run_engine_loader(engine, _ENGINE_LOADERS[engine])
        state = _engine_state(engine)
        if state.status != "ready":
            raise RuntimeError(state.error or f"{engine} backend failed to load")


# What unloads each group in the speech process (EngineClient engine names); the process stays.
_SPEECH_PROCESS_GROUPS = {"speech": ("sparrow", "seed_vc"), "aligner": ("ctc", "semantic")}


async def _residency_unload(group: str) -> None:
    """On-demand mode: free one residency group's VRAM: stop its process(es), or unload its
    engines in the speech process (whose bare CUDA context stays, outside the budget)."""
    global _voxcpm_runtime
    for engine in _group_engines(group):
        if engine not in _deferred_engines:
            _mark_engine_unloaded(engine)
    if group == "voxcpm":
        runtime, _voxcpm_runtime = _voxcpm_runtime, None
        if runtime is not None:
            await runtime.stop()
    elif group == "transcribe":
        if _transcribe_worker is not None:
            await asyncio.to_thread(_transcribe_worker.stop)
    elif group == "media":
        if _media_runtime is not None:
            await asyncio.to_thread(_media_runtime.stop)
    elif group in _SPEECH_PROCESS_GROUPS:
        worker = _speech_worker
        # A dead process holds nothing (and ``call`` would respawn it).
        if worker is not None and worker.process is not None and worker.process.is_alive():
            try:
                for name in _SPEECH_PROCESS_GROUPS[group]:
                    await asyncio.to_thread(EngineClient(worker, name).call, "unload")
            except ChildWorkerDied as exc:
                _mark_engine_failed_from_child(exc.name, exc)
    await asyncio.to_thread(_release_gpu_cache)


def residency_snapshot() -> ResidencySnapshot | None:
    """What the on-demand worker has loaded and is waiting to load (None in load-all mode)."""
    return _residency.snapshot() if _residency is not None else None


async def _reload_pinned_engine(engine: str) -> None:
    try:
        async with _residency.hold(engine):
            pass
        _LOGGER.info("Pinned %s backend reloaded", engine)
    except Exception:
        _LOGGER.exception("Pinned %s backend failed to reload; the next job that needs it retries", engine)


def _schedule_engine_reload(engine: str) -> None:
    """Reload one backend, at most one reload in flight per engine."""
    group = _residency_group(engine)
    if _residency is not None and group in SWAPPABLE_ENGINES:
        # On demand, a dead engine's group is just unloaded: the next job that needs it loads
        # it within the budget (a reload here would bypass the budget).
        _LOGGER.warning("%s backend is gone; marking %s unloaded", engine, group)
        for member in _group_engines(group):
            if member not in _deferred_engines:
                _mark_engine_unloaded(member)
        _residency.forget(group)
        task = _engine_reload_tasks.get(group)
        if group in _residency.pinned and (task is None or task.done()):
            # Its memory stays reserved, so the reload never waits for another engine to unload.
            _engine_reload_tasks[group] = asyncio.get_running_loop().create_task(_reload_pinned_engine(group))
        return
    task = _engine_reload_tasks.get(engine)
    if task is not None and not task.done():
        return
    loader = _ENGINE_LOADERS.get(engine)
    if loader is None:
        return
    _mark_engine_loading(engine)
    _engine_reload_tasks[engine] = asyncio.get_running_loop().create_task(_run_engine_loader(engine, loader))


def _engine_reload_due(engine: str) -> bool:
    """Rate limit request-driven reloads of an engine that keeps failing to load."""
    state = _engine_state(engine)
    if state.status != "error":
        return False
    if state.finished_at is None:
        return True
    return time.perf_counter() - state.finished_at >= _ENGINE_RELOAD_BACKOFF_SECONDS


async def _start_inference_runtime(config: ServerConfig) -> None:
    """Initialize the process-wide model runtime without constructing an API app."""
    global _server_config, _speaker_routes
    global _lang_speaker_map, _splitter, _splitter_languages
    global _seed_vc_backend
    global _voxcpm_runtime
    global _sparrow_model_info, _seed_vc_info
    global _startup_loader_task, _deferred_loader_task, _residency, _diarization

    _server_config = config
    startup_started = time.perf_counter()
    _LOGGER.info("Scheduling inference runtime startup config=%s", ",".join(map(str, server_config.config_paths())))
    with _logged_startup_step("reset_runtime_state"):
        if _startup_loader_task is not None and not _startup_loader_task.done():
            _startup_loader_task.cancel()
        if _deferred_loader_task is not None and not _deferred_loader_task.done():
            _deferred_loader_task.cancel()
        if _voxcpm_runtime is not None:
            await _voxcpm_runtime.stop()
            _voxcpm_runtime = None
        _stop_model_workers()
        _inference_cache.clear()
        _lang_speaker_map.clear()
        _speaker_routes.clear()
        _splitter = None
        _splitter_languages = None
        _seed_vc_backend = None
        _sparrow_model_info = {}
        _seed_vc_info = {}
        _deferred_engines.clear()
        on_demand = config.load.mode == "on-demand"
        _residency = (
            EngineResidency(
                budget_gb=float(config.load.budget_gb or 0),
                footprints_gb={
                    engine: config.load.footprints_gb.get(engine)
                    for engine in SWAPPABLE_ENGINES
                    if _engine_enabled(engine)  # type: ignore[arg-type]
                },
                load=_residency_load,
                unload=_residency_unload,
                pinned=[engine for engine in config.load.pinned if _engine_enabled(engine)],
                claims=_OPERATION_CLAIMS.values(),
            )
            if on_demand
            else None
        )
        if on_demand:
            _LOGGER.info(
                "Load mode on-demand budget=%.1f GB footprints=%s preload=%s pinned=%s",
                config.load.budget_gb,
                _residency.footprints,
                config.load.preload,
                sorted(_residency.pinned),
            )
        for engine in _engine_load_states:
            if _engine_enabled(engine):  # type: ignore[arg-type]
                _mark_engine_loading(engine)
                pending = _engine_pending_sets(engine)
                if pending:
                    _LOGGER.info("Deferring %s backend until model sets download: %s", engine, sorted(pending))
                    _deferred_engines.add(engine)
                elif on_demand and _residency_group(engine) in SWAPPABLE_ENGINES:
                    _mark_engine_unloaded(engine)
            else:
                _mark_engine_disabled(engine)

    async def load_models_background() -> None:
        load_started = time.perf_counter()
        startup_tasks: list[asyncio.Task] = []

        if _engine_enabled("pipertts"):
            if not _allowed_models():
                _mark_engine_failed(
                    "pipertts",
                    RuntimeError("PiperTTS is enabled but no Sparrow models are configured or available"),
                )
            elif _residency is None:
                startup_tasks.append(asyncio.create_task(_run_engine_loader("pipertts", _load_sparrow_engine)))
        else:
            _LOGGER.info("PiperTTS backend disabled")

        if _engine_enabled("voxcpm"):
            if "voxcpm" not in _deferred_engines and _residency is None:
                startup_tasks.append(asyncio.create_task(_run_engine_loader("voxcpm", _load_voxcpm_engine)))
        else:
            _LOGGER.info("VoxCPM backend disabled")

        if _engine_enabled("transcribe"):
            if "transcribe" not in _deferred_engines and _residency is None:
                startup_tasks.append(asyncio.create_task(_run_engine_loader("transcribe", _load_transcribe_engine)))
        else:
            _LOGGER.info("Transcribe backend disabled")

        if _engine_enabled("media") or _engine_enabled("gpu_render"):
            # Once per process, before any job: a reload mid-run would take the files of jobs in flight.
            await asyncio.to_thread(_clear_media_scratch)
        if _engine_enabled("media"):
            if "media" not in _deferred_engines and _residency is None:
                startup_tasks.append(asyncio.create_task(_run_engine_loader("media", _load_media_engine)))
        else:
            _LOGGER.info("Media runtime disabled")

        if _engine_enabled("gpu_render"):
            _start_gpu_render()
            if _residency is None:
                startup_tasks.append(asyncio.create_task(_run_engine_loader("gpu_render", _load_gpu_render_engine)))

        if _engine_enabled("seed_vc"):
            if "seed_vc" not in _deferred_engines and _residency is None:
                startup_tasks.append(asyncio.create_task(_run_engine_loader("seed_vc", _load_seed_vc_engine)))
        else:
            _LOGGER.info("Seed-VC backend disabled")

        if _residency is None:
            startup_tasks.append(asyncio.create_task(_run_engine_loader("aligner", _load_aligner_engine)))

        if startup_tasks:
            await asyncio.gather(*startup_tasks)
        if _residency is not None:
            for group in dict.fromkeys([*sorted(_residency.pinned), *_server_config.load.preload]):
                loadable = [engine for engine in _group_engines(group) if engine not in _deferred_engines]
                if group in _residency.footprints and loadable and not _residency.is_resident(group):
                    async with _residency.hold(group):
                        pass

        failed_engines = {
            name: state.error
            for name, state in _engine_load_states.items()
            if state.status == "error"
        }
        if failed_engines:
            details = "; ".join(
                f"{name}: {error}"
                for name, error in failed_engines.items()
            )
            raise RuntimeError(f"Configured inference engines failed to load: {details}")
        _LOGGER.info("Loaded inference runtime models elapsed=%.2fs", time.perf_counter() - load_started)

    if _engine_enabled("pipertts"):
        for locale, speaker in _server_config.pipertts.lang_speaker_map.items():
            _lang_speaker_map[_normalize_locale_with_region(locale)] = speaker
        route_models = _server_config.pipertts.model_priority or _allowed_models()
        if route_models:
            _LOGGER.info("Loading PiperTTS speaker routes models=%s", route_models)
            _speaker_routes = _build_speaker_routes(route_models)
            _validate_language_speaker_routes()
            _LOGGER.info(
                "Loaded PiperTTS speaker routes speakers=%d locales=%d",
                len(_speaker_routes),
                len(_lang_speaker_map),
            )
    else:
        _LOGGER.info("PiperTTS backend disabled")

    if _server_config.diarize.enabled:
        diarization = Diarization(_server_config.diarize, PROJECT_ROOT)
        with _logged_startup_step("diarize", onnx_dir=str(diarization.onnx_dir)):
            await asyncio.to_thread(diarization.load)
        _diarization = diarization

    _startup_loader_task = asyncio.create_task(load_models_background())
    await _startup_loader_task
    if _deferred_engines:
        _deferred_loader_task = asyncio.create_task(_load_deferred_engines())
    # Startup state lives for the process; freeze it so the per-request
    # gc.collect() in _maybe_cleanup_gpu() stops walking ~1M objects.
    gc.collect()
    gc.freeze()
    _LOGGER.info("Inference runtime startup complete elapsed=%.2fs", time.perf_counter() - startup_started)


async def _load_deferred_engines() -> None:
    """Load each deferred engine once the background download clears its model sets.

    One at a time, in the order their sets finish. A deferred engine that fails to load
    restarts the worker: its task types are never pulled until it is ready, so a broken
    one would otherwise sit unserved forever (the restart finds the data complete).
    """
    while _deferred_engines:
        ready = [engine for engine in sorted(_deferred_engines) if not _engine_pending_sets(engine)]
        if not ready:
            await asyncio.sleep(_DEFERRED_POLL_SECONDS)
            continue
        engine = ready[0]
        group = _residency_group(engine)
        if _residency is not None and group in SWAPPABLE_ENGINES:
            _mark_engine_unloaded(engine)
            _deferred_engines.discard(engine)
            if group not in _residency.pinned:
                # A resident group gets it loaded by the first job that needs it.
                _LOGGER.info("Model sets for %s backend downloaded; it loads when a job needs it", engine)
                continue
            _LOGGER.info("Model sets for pinned %s backend downloaded; loading it", engine)
            try:
                async with _residency.hold(group):
                    if _engine_state(engine).status == "unloaded":
                        await _load_group_member(engine)
            except Exception as exc:
                hard_exit(f"deferred pinned {engine} backend failed to load: {exc}")
            if _engine_state(engine).status != "ready":
                hard_exit(f"deferred pinned {engine} backend failed to load: {_engine_state(engine).error}")
            continue
        _LOGGER.info("Model sets for %s backend downloaded; loading it", engine)
        await _run_engine_loader(engine, _ENGINE_LOADERS[engine])
        if _engine_state(engine).status != "ready":
            hard_exit(f"deferred {engine} backend failed to load: {_engine_state(engine).error}")
        _deferred_engines.discard(engine)
        _LOGGER.info("Deferred %s backend ready", engine)


def deferred_engines() -> frozenset[str]:
    """Enabled engines not loaded yet because their model sets are still downloading."""
    return frozenset(_deferred_engines)


async def _stop_inference_runtime() -> None:
    global _startup_loader_task, _deferred_loader_task, _voxcpm_runtime, _residency
    if _startup_loader_task is not None and not _startup_loader_task.done():
        _startup_loader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _startup_loader_task
    _startup_loader_task = None
    if _deferred_loader_task is not None and not _deferred_loader_task.done():
        _deferred_loader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _deferred_loader_task
    _deferred_loader_task = None
    pending_reloads = [task for task in _engine_reload_tasks.values() if not task.done()]
    for task in pending_reloads:
        task.cancel()
    for task in pending_reloads:
        with contextlib.suppress(asyncio.CancelledError):
            await task
    _engine_reload_tasks.clear()
    if _voxcpm_runtime is not None:
        await _voxcpm_runtime.stop()
        _voxcpm_runtime = None
    _stop_model_workers()
    _residency = None


async def _synthesize(request: SynthesizeRequest, model: str | None = None) -> Response:
    """Run one synthesis directly against the preloaded runtime."""
    if request.text and request.ssml:
        raise HTTPException(status_code=400, detail="Provide either 'text' or 'ssml', not both")
    if not request.text and not request.ssml:
        raise HTTPException(status_code=400, detail="Must provide either 'text' or 'ssml'")
    effective_language = _configured_voice_language(request.voice_id, request.language)
    if effective_language != request.language:
        request = request.model_copy(update={"language": effective_language})
    forced_language = _explicit_language(
        request.language,
        request.language_override,
    )
    if request.ssml is not None:
        try:
            document = parse_ssml(request.ssml)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if document.operations and not _server_config.ssml.enabled:
            raise HTTPException(status_code=503, detail="SSML audio operations are disabled")
        routes_to_voxcpm = _request_routes_to_voxcpm(request, model)
        if document.pronunciations and (not routes_to_voxcpm or _server_config.voxcpm.ipa_text_lora):
            try:
                if routes_to_voxcpm:
                    audio, sample_rate = await _synthesize_voxcpm_ipa_text_ssml(request, document)
                else:
                    audio, sample_rate = await _synthesize_sparrow_ipa_ssml(
                        request,
                        document,
                        model,
                    )
                if document.breaks:
                    timestamps = await _align_words(
                        document.text,
                        audio,
                        sample_rate,
                        request.language,
                        forced_language,
                    )
                    audio, _report = insert_ssml_breaks(
                        document.text,
                        audio,
                        sample_rate,
                        document.breaks,
                        timestamps,
                    )
            except HTTPException:
                raise
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if request.format == "mp3":
                return _binary_response(_audio_to_mp3_bytes(audio, sample_rate), "audio/mpeg")
            return _binary_response(_audio_to_wav_bytes(audio, sample_rate), "audio/wav")
        has_operations = bool(document.operations)
        effective_request = request
        if (
            document.pronunciations
            and _request_routes_to_voxcpm(request, model)
            and request.seed is None
        ):
            effective_request = request.model_copy(update={"seed": secrets.randbits(63)})
        plain_request = effective_request.model_copy(
            update={
                "text": document.text,
                "ssml": None,
                "format": "wav" if has_operations else request.format,
            }
        )
        baseline_response = await _synthesize(plain_request, model=model)
        if not has_operations:
            return baseline_response
        try:
            return await _postprocess_ssml_response(
                effective_request,
                document,
                baseline_response,
                model,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if request.reference_url is not None and request.voice_id is None:
        raise HTTPException(status_code=400, detail="'reference_url' requires 'voice_id'")
    if request.voice_id is not None and request.reference_url is None:
        raise HTTPException(status_code=400, detail="Voices require 'reference_url'")
    if _is_voxcpm_model(model) and request.reference_url is None:
        raise HTTPException(status_code=400, detail="model='voxcpm' requires 'reference_url'")

    routes_to_voxcpm = _request_routes_to_voxcpm(request, model)
    _LOGGER.info(
        "Synthesis route voice=%s language=%s requested_model=%s backend=%s "
        "reference_language=%s text_chars=%d",
        request.voice_id,
        request.language,
        model,
        "voxcpm" if routes_to_voxcpm else "sparrow",
        request.reference_language,
        len(request.text or ""),
    )
    if request.voxcpm_loras and not routes_to_voxcpm:
        raise HTTPException(status_code=400, detail="'voxcpm_loras' requires model='voxcpm'")
    if request.voxcpm_loras:
        _resolve_voxcpm_lora_names(request.voxcpm_loras)

    if routes_to_voxcpm:
        result = await synthesize_voxcpm_batch(
            _SharedBatchSynthesizeRequest(
                texts=[request.text or ""],
                seeds=[request.seed],
                voice_id=request.voice_id,
                reference_url=request.reference_url,
                reference_language=request.reference_language,
                language=request.language,
                language_override=request.language_override,
                languages=[forced_language],
                anchor_url=request.anchor_url,
                anchor_text=request.anchor_text,
                instruction=request.instruction,
                continuation=request.continuation,
                continuation_url=request.continuation_url,
                continuation_text=request.continuation_text,
                model=_server_config.voxcpm.model_id,
                voxcpm_loras=tuple(request.voxcpm_loras),
                options=request.options,
                format=request.format,
                neural=request.neural,
            )
        )
        audio_bytes = base64.b64decode(result.items[0].audio_base64)
        media_type = "audio/mpeg" if request.format == "mp3" else "audio/wav"
        return _binary_response(audio_bytes, media_type)

    root_voice = _configured_root_voice_for_voice_id(request.voice_id)
    if (
        root_voice is not None
        and model in {None, PUBLIC_SPARROW_MODEL}
        and not _request_routes_to_seed_vc(request, model)
    ):
        return await _synthesize_configured_voice(request)

    if not _engine_enabled("pipertts"):
        raise HTTPException(status_code=503, detail="PiperTTS backend is disabled")
    await _await_engine_ready("pipertts")
    synth_kwargs = _synth_kwargs_from_request(request)

    if model is None or model == PUBLIC_SPARROW_MODEL:
        audio, sample_rate = _synthesize_multilingual(
            request.text,
            language_hint=request.language,
            forced_language=forced_language,
            neural=request.neural,
            **synth_kwargs,
        )
    else:
        inference = _get_inference(model)
        plan, _ = _plan_text_segments(
            request.text or "",
            primary_speaker=None,
            language_hint=request.language,
        )
        pieces = _sparrow_chunk_segments(plan)
        piece_texts = [str(piece["text"]) for piece in pieces]
        batch_audios = await _synthesize_sparrow_batch(
            inference,
            piece_texts,
            neural=request.neural,
            **synth_kwargs,
        )
        audio = np.concatenate(batch_audios, axis=0) if len(batch_audios) > 1 else batch_audios[0]
        sample_rate = inference.sample_rate

    if _request_routes_to_seed_vc(request, model):
        assert request.reference_url is not None
        converted, _ = await _convert_generated_audio_to_sample_batch(
            source_audios=[audio],
            source_sample_rates=[sample_rate],
            reference_url=request.reference_url,
            output_format=request.format,
        )
        audio_bytes, _ = converted[0]
        media_type = "audio/mpeg" if request.format == "mp3" else "audio/wav"
        _maybe_cleanup_gpu()
        return _binary_response(audio_bytes, media_type)

    if request.format == "mp3":
        audio_bytes = _audio_to_mp3_bytes(audio, sample_rate)
        media_type = "audio/mpeg"
    else:
        audio_bytes = _audio_to_wav_bytes(audio, sample_rate)
        media_type = "audio/wav"
    _maybe_cleanup_gpu()
    return _binary_response(audio_bytes, media_type)


def _prepare_batchable_synthesis_request(
    request_data: dict[str, Any],
) -> SynthesizeRequest | None:
    """Return plain synthesis input, or None when SSML needs postprocessing."""
    request = SynthesizeRequest.model_validate(request_data)
    if request.ssml is None:
        return request
    if request.text is not None:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'text' or 'ssml', not both",
        )
    try:
        document = parse_ssml(request.ssml)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if document.operations:
        return None
    return request.model_copy(update={"text": document.text, "ssml": None})


def _streaming_encoder(
    request: SynthesizeRequest,
    on_mp3: Callable[[bytes], None] | None,
) -> StreamingMp3Encoder | None:
    if on_mp3 is None:
        return None
    return StreamingMp3Encoder(
        _get_voxcpm_runtime().sample_rate,
        on_mp3=on_mp3,
        speed=request.speed,
        pitch=request.pitch,
        volume=request.volume,
        pause_before=request.pause_before,
        pause_after=request.pause_after,
        effect=request.effect,
    )


async def _abort_encoders(encoders: list[StreamingMp3Encoder | None] | None) -> None:
    await asyncio.gather(
        *(encoder.abort() for encoder in encoders or [] if encoder is not None),
        return_exceptions=True,
    )


class LzTtsInferenceSession:
    """One preloaded runtime with direct task-operation dispatch."""

    def __init__(self, config: ServerConfig | None = None):
        self.config = config or _load_config()
        self.voice_enhancer = VoiceEnhancer(
            os.environ.get("VOICE_ENHANCE_TMP_DIR", "data/voice-enhance/tmp")
        )
        self.nudity_detector = NudityDetector(
            device=self.config.nudity.device, dtype=self.config.nudity.dtype
        )
        self.face_detector = FaceDetector()
        self.language_identifier = SpokenLanguageIdentifier()
        self.text_embedder = TextEmbedder()
        self._heap_trimmer = IdleHeapTrimmer()
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        # Loading (checkpoints are staged on the CPU) leaves freed heap behind.
        with self._heap_trimmer.busy():
            await _start_inference_runtime(self.config)
            if self.config.nudity.preload:
                # Held resident from here on, rather than loaded by the first detection.
                await asyncio.to_thread(self.nudity_detector.load)
        self._started = True

    async def close(self) -> None:
        if not self._started:
            return
        await _stop_inference_runtime()
        self._started = False

    def synthesis_capabilities(self) -> dict[str, Any]:
        return _build_synthesis_capabilities().model_dump(mode="json")

    async def execute_many(
        self,
        operations: list[tuple[str, dict[str, Any]]],
        mp3_sinks: list[Callable[[bytes], None] | None] | None = None,
        progress_sinks: list[ProgressSink | None] | None = None,
        cancel_events: list[asyncio.Event | None] | None = None,
    ) -> list[InferenceResult | BaseException]:
        """Plan compatible synthesis operations into real backend batches.

        An operation with a sink in ``mp3_sinks`` hands it its MP3 as it is
        encoded, when its backend generates live (VoxCPM); the sink gets
        nothing from other operations, whose result is complete at once.

        An operation with a sink in ``progress_sinks`` tells it where it has
        got to as it goes, for the media work that runs for minutes or hours;
        the quick operations never report.

        An operation whose event in ``cancel_events`` is set (its lease was released) is not
        started, and a media render running when it is set is stopped (``MediaRuntime.request``);
        either ends as :class:`MediaCancelled`. The quick operations run to the end.
        """
        with self._heap_trimmer.busy():
            return await self._execute_many(operations, mp3_sinks, progress_sinks, cancel_events)

    async def _execute_many(
        self,
        operations: list[tuple[str, dict[str, Any]]],
        mp3_sinks: list[Callable[[bytes], None] | None] | None = None,
        progress_sinks: list[ProgressSink | None] | None = None,
        cancel_events: list[asyncio.Event | None] | None = None,
    ) -> list[InferenceResult | BaseException]:
        if not self._started:
            raise RuntimeError("Inference session has not been started")

        outcomes: list[InferenceResult | BaseException | None] = [None] * len(operations)
        batch_items: list[BatchSynthesizeInputItem] = []
        batch_requests: list[SynthesizeRequest] = []
        batch_operation_indices: list[int] = []
        singleton_indices: list[int] = []
        voice_design_indices: list[int] = []
        voice_design_requests: list[VoiceDesignRequest] = []

        for operation_index, (operation, request_data) in enumerate(operations):
            if operation == "voice-design":
                try:
                    voice_design_requests.append(VoiceDesignRequest.model_validate(request_data))
                except ValidationError as error:
                    outcomes[operation_index] = InferenceOperationError(
                        400, jsonable_encoder(error.errors())
                    )
                else:
                    voice_design_indices.append(operation_index)
                continue
            if operation != "synthesize":
                singleton_indices.append(operation_index)
                continue
            try:
                request = _prepare_batchable_synthesis_request(request_data)
                if request is None:
                    singleton_indices.append(operation_index)
                    continue
                item = BatchSynthesizeInputItem.model_validate(
                    request.model_dump(
                        mode="python",
                        exclude=_FINISHED_AUDIO_FIELDS,
                    )
                )
                _validate_batch_item(item, operation_index)
            except ValidationError as error:
                outcomes[operation_index] = InferenceOperationError(
                    400, jsonable_encoder(error.errors())
                )
            except HTTPException as error:
                outcomes[operation_index] = InferenceOperationError(
                    error.status_code, error.detail
                )
            else:
                batch_items.append(item)
                batch_requests.append(request)
                batch_operation_indices.append(operation_index)

        plans = _plan_synthesis_batches(batch_items) if batch_items else []
        _LOGGER.info(
            "Inference task batch planned: %s",
            json.dumps(
                {
                    "operation_count": len(operations),
                    "batchable_synthesis_count": len(batch_items),
                    "singleton_count": len(singleton_indices),
                    "groups": [
                        {
                            "pipeline": plan.pipeline,
                            "count": len(plan.records),
                            "operation_indices": [
                                batch_operation_indices[item_index]
                                for item_index, _, _ in plan.records
                            ],
                        }
                        for plan in plans
                    ],
                }
            ),
        )

        for plan in plans:
            claim = _VOXCPM_SYNTHESIS_CLAIM if plan.pipeline == "voxcpm" else _SPARROW_SYNTHESIS_CLAIM
            async with _engine_hold_scope(claim):
                line_encoders: list[StreamingMp3Encoder | None] | None = None
                try:
                    if plan.pipeline == "voxcpm":
                        # On demand: loads VoxCPM if needed and keeps it for this batch.
                        await _await_engine_ready("voxcpm")
                    if plan.pipeline == "voxcpm" and mp3_sinks is not None:
                        line_encoders = [
                            _streaming_encoder(
                                batch_requests[batch_item_index],
                                mp3_sinks[batch_operation_indices[batch_item_index]],
                            )
                            if item.format == "mp3"
                            else None
                            for batch_item_index, item, _ in plan.records
                        ]
                    response = await _execute_synthesis_batch_plan(plan, line_encoders)
                    if len(response.items) != len(plan.records):
                        raise RuntimeError(
                            "backend batch returned a different number of results"
                        )
                    for (batch_item_index, item, _), response_item, encoder in zip(
                        plan.records,
                        response.items,
                        line_encoders or [None] * len(plan.records),
                        strict=True,
                    ):
                        request = batch_requests[batch_item_index]
                        result = InferenceResult(
                            kind="audio",
                            content_type=(
                                "audio/mpeg" if item.format == "mp3" else "audio/wav"
                            ),
                            audio=base64.b64decode(response_item.audio_base64),
                        )
                        if encoder is None:
                            # A streamed take was adjusted as it was encoded.
                            result = await _apply_audio_adjustments(result, request)
                        outcomes[batch_operation_indices[batch_item_index]] = (
                            await _add_word_timestamps(result, request)
                        )
                except HTTPException as error:
                    await _abort_encoders(line_encoders)
                    outcome: BaseException = InferenceOperationError(
                        error.status_code, error.detail
                    )
                    for batch_item_index, _, _ in plan.records:
                        outcomes[batch_operation_indices[batch_item_index]] = outcome
                except ChildWorkerDied as error:
                    await _abort_encoders(line_encoders)
                    # A backend subprocess is gone (OOM, crash). Don't retry the
                    # leases in this batch — escalate to the worker so it surfaces
                    # ``error`` and stops pulling new leases.
                    _mark_engine_failed_from_child(error.name, error)
                    raise
                except Exception as error:
                    await _abort_encoders(line_encoders)
                    _LOGGER.exception(
                        "Inference task batch failed pipeline=%s count=%d",
                        plan.pipeline,
                        len(plan.records),
                    )
                    for batch_item_index, _, _ in plan.records:
                        outcomes[batch_operation_indices[batch_item_index]] = error

        if voice_design_requests:
            try:
                async with _engine_hold_scope(_OPERATION_CLAIMS["voice-design"]):
                    voice_designs = await synthesize_voice_designs(voice_design_requests)
            except HTTPException as error:
                voice_designs = [InferenceOperationError(error.status_code, error.detail)] * len(
                    voice_design_requests
                )
            except ChildWorkerDied as error:
                _mark_engine_failed_from_child(error.name, error)
                raise
            except Exception as error:
                _LOGGER.exception("Voice design batch failed count=%d", len(voice_design_requests))
                voice_designs = [error] * len(voice_design_requests)
            for operation_index, outcome in zip(voice_design_indices, voice_designs, strict=True):
                outcomes[operation_index] = outcome

        for operation_index in singleton_indices:
            operation, request_data = operations[operation_index]
            cancelled = cancel_events[operation_index] if cancel_events else None
            if cancelled is not None and cancelled.is_set():
                # Released while it waited behind the operations before it (a media job runs for minutes).
                outcomes[operation_index] = MediaCancelled(f"{operation} was cancelled before it started")
                continue
            try:
                outcomes[operation_index] = await self.execute(
                    operation,
                    request_data,
                    progress_sinks[operation_index] if progress_sinks else None,
                    cancelled,
                )
            except ChildWorkerDied:
                # Backend subprocess died -- propagate so the worker surfaces
                # ``error`` instead of retrying leases against a dead process.
                raise
            except Exception as error:
                outcomes[operation_index] = error

        if any(outcome is None for outcome in outcomes):
            raise RuntimeError("internal inference batch result ordering error")
        return [outcome for outcome in outcomes if outcome is not None]

    async def execute(
        self,
        operation: str,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        with self._heap_trimmer.busy():
            return await self._execute(operation, request_data, progress, cancelled)

    async def _execute(
        self,
        operation: str,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        if not self._started:
            raise RuntimeError("Inference session has not been started")
        started = time.perf_counter()
        context = {
            "operation": operation,
            "model": request_data.get("model"),
            "voice": request_data.get("voice_id") or request_data.get("id"),
            "language": request_data.get("language") or request_data.get("locale"),
            "text_chars": len(request_data.get("text") or ""),
            "ssml_chars": len(request_data.get("ssml") or ""),
            "has_reference": bool(request_data.get("reference_url")),
            "speed": request_data.get("speed", 1.0),
            "pitch": request_data.get("pitch", 1.0),
            "volume": request_data.get("volume", 1.0),
            "pause_before": request_data.get("pause_before", 0.0),
            "pause_after": request_data.get("pause_after", 0.0),
            "effect": request_data.get("effect"),
        }
        _LOGGER.info("Inference operation started: %s", json.dumps(context, default=str))
        try:
            claim = _synthesis_claim(request_data) if operation == "synthesize" else _OPERATION_CLAIMS.get(operation, ())
            async with _engine_hold_scope(claim):
                result = await self._dispatch(operation, request_data, progress, cancelled)
        except ValidationError as exc:
            _LOGGER.warning("Inference input rejected context=%s errors=%s", context, exc.errors())
            raise InferenceOperationError(400, jsonable_encoder(exc.errors())) from exc
        except HTTPException as exc:
            _LOGGER.warning(
                "Inference operation rejected context=%s status=%s detail=%s",
                context,
                exc.status_code,
                exc.detail,
            )
            raise InferenceOperationError(exc.status_code, exc.detail) from exc
        except ChildWorkerDied as exc:
            # Backend subprocess is gone (OOM, crash). Mark the engine as
            # failed and re-raise so the worker surfaces ``error`` rather than
            # spinning this lease on retries against a dead process.
            _mark_engine_failed_from_child(exc.name, exc)
            raise
        except MediaCancelled:
            _LOGGER.info(
                "Inference operation cancelled context=%s wall_seconds=%.3f", context, time.perf_counter() - started
            )
            raise
        except Exception:
            _LOGGER.exception("Inference operation failed context=%s", context)
            raise

        _LOGGER.info(
            "Inference operation completed context=%s kind=%s bytes=%s wall_seconds=%.3f",
            context,
            result.kind,
            result.size if result.kind == "audio" else None,
            time.perf_counter() - started,
        )
        return result

    async def _dispatch(
        self,
        operation: str,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        if operation == "synthesize":
            request = SynthesizeRequest.model_validate(request_data)
            response = await _synthesize(request, model=_resolve_api_model(request.model))
            result = InferenceResult(
                kind="audio",
                content_type=response.media_type,
                audio=bytes(response.body),
            )
            result = await _apply_audio_adjustments(result, request)
            result = await _add_word_timestamps(result, request)
        elif operation == "voice-design":
            outcome = (await synthesize_voice_designs([VoiceDesignRequest.model_validate(request_data)]))[0]
            if isinstance(outcome, BaseException):
                raise outcome
            result = outcome
        elif operation == "voice-enhance":
            result = await self._enhance(VoiceEnhanceRequest.model_validate(request_data))
        elif operation == "voice-change":
            result = await self._change_voice(request_data)
        elif operation == "voice-anchor":
            result = await self._voice_anchor(VoiceAnchorRequest.model_validate(request_data))
        elif operation == "detect-nudity":
            try:
                result = await self._detect_nudity(request_data)
            except NudityInputError as exc:
                raise InferenceOperationError(400, str(exc)) from exc
        elif operation == "detect-face":
            try:
                result = await self._detect_face(request_data)
            except FaceInputError as exc:
                raise InferenceOperationError(400, str(exc)) from exc
        elif operation == "detect-language":
            try:
                result = await self._detect_language(request_data)
            except LanguageInputError as exc:
                raise InferenceOperationError(400, str(exc)) from exc
        elif operation == "text-embed":
            result = await self._embed_text(request_data)
        elif operation == "speech-duration":
            result = await self._speech_duration(request_data)
        elif operation in ("transcribe", "force-align"):
            try:
                if operation == "transcribe":
                    result = await self._transcribe(request_data, progress)
                else:
                    result = await self._force_align(request_data)
            except TranscribeInputError as exc:
                raise InferenceOperationError(400, str(exc)) from exc
        elif operation == "separate-audio":
            try:
                result = await self._separate_audio(request_data, progress, cancelled)
            except MediaInputError as exc:
                raise InferenceOperationError(exc.status_code, str(exc)) from exc
        elif operation == "gpu-render":
            try:
                result = await self._gpu_render(request_data, progress, cancelled)
            except MediaInputError as exc:
                raise InferenceOperationError(exc.status_code, str(exc)) from exc
        elif operation == "diarize":
            result = await self._diarize(request_data, progress)
        elif operation in ("generate-music", "videogen", "videogen-chain-decode", "lipsync", "imagegen"):
            try:
                if operation == "generate-music":
                    result = await self._generate_music(request_data, progress, cancelled)
                else:
                    result = await self._render_h3(operation, request_data, progress, cancelled)
            except MediaInputError as exc:
                raise InferenceOperationError(exc.status_code, str(exc)) from exc
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported TTS operation: {operation}")
        return result

    async def _voice_anchor(self, request: VoiceAnchorRequest) -> InferenceResult:
        language = anchor_language(request.language)
        anchor = LANGUAGE_ANCHORS.get(language)
        if anchor is None:
            # No anchor for this language: report none, and the API clones without one.
            return InferenceResult(kind="json", data={"anchorLanguage": language, "anchorText": None})
        if not _engine_enabled("voxcpm"):
            raise HTTPException(status_code=503, detail="VoxCPM backend is disabled")
        await _await_engine_ready("voxcpm")
        runtime = _get_voxcpm_runtime()
        reference_audio, reference_format = await _download_voxcpm_reference(request.reference_url)
        text, dp_language = _prepare_voxcpm_input(anchor.text, language)
        # One short chunk: the reference gives the timbre, the instruction the accent.
        [audio] = await runtime.synthesize_batch(
            [text],
            languages=[dp_language],
            seeds=[ANCHOR_SEED],
            reference_audio=reference_audio,
            reference_format=reference_format,
            voice_descriptions=[anchor.instruction],
        )
        return InferenceResult(
            kind="audio",
            content_type="audio/mpeg" if request.format == "mp3" else "audio/wav",
            audio=(
                _audio_to_mp3_bytes(audio, runtime.sample_rate)
                if request.format == "mp3"
                else _audio_to_wav_bytes(audio, runtime.sample_rate)
            ),
            data={
                "anchorText": anchor.text,
                "anchorLanguage": language,
                "instruction": anchor.instruction,
                "seed": ANCHOR_SEED,
            },
        )

    async def _change_voice(self, request_data: dict[str, Any]) -> InferenceResult:
        """A spoken recording in another voice, its words and timing kept (src/api/voice_change.py)."""
        if not _engine_enabled("seed_vc"):
            raise InferenceOperationError(503, "voice-change is not enabled on this worker")
        try:
            request = VoiceChangeRequest.model_validate(request_data)
        except ValidationError as exc:
            raise InferenceOperationError(400, f"Invalid voice-change request: {exc}") from exc
        await _await_engine_ready("seed_vc")
        rate = _get_seed_vc_backend().sample_rate
        with tempfile.TemporaryDirectory(prefix="voice-change-") as scratch:
            source = await _fetch_recording(request.audio_url, Path(scratch) / "input")
            try:
                audio = await asyncio.to_thread(decode_speech, source, rate)
            except VoiceChangeInputError as exc:
                raise InferenceOperationError(400, str(exc)) from exc
        converted, _ = await _convert_generated_audio_to_sample_batch(
            source_audios=[audio],
            source_sample_rates=[rate],
            reference_url=request.reference_url,
            output_format="wav",
        )
        return InferenceResult(kind="audio", content_type="audio/wav", audio=converted[0][0], data={})

    async def _enhance(self, request: VoiceEnhanceRequest) -> InferenceResult:
        # The sample is fetched to a file: ffmpeg reads it from there, and nothing here has a use
        # for the bytes of someone's raw recording.
        with self.voice_enhancer.workspace() as workspace:
            sample = await _fetch_voice_sample(request.reference_url, Path(workspace) / "sample_raw.input")
            audio = await asyncio.to_thread(self.voice_enhancer.enhance, sample)
        try:
            detection = await asyncio.to_thread(self.language_identifier.identify, audio)
        except Exception:
            # The enhanced sample is the product; a missing language must not fail it.
            _LOGGER.exception("Language identification failed id=%s", request.id)
            detection = None
        return InferenceResult(
            kind="audio",
            content_type="audio/mpeg",
            audio=audio,
            data={
                "locale": detection["locale"] if detection else None,
                "languageDetection": detection,
            },
        )

    @staticmethod
    async def _request_image(request: NudityDetectRequest | FaceDetectRequest) -> bytes:
        if request.image_base64:
            return base64.b64decode(request.image_base64)
        if request.image_url:
            # The detector reads these bytes, so they are held — but only up to a size.
            return await _fetch_media_bytes(request.image_url, "image_url")
        raise InferenceOperationError(400, "Provide 'image_url' or 'image_base64'")

    async def _detect_nudity(self, request_data: dict[str, Any]) -> InferenceResult:
        request = NudityDetectRequest.model_validate(request_data)
        image_bytes = await self._request_image(request)
        data = await asyncio.to_thread(self.nudity_detector.classify, image_bytes, request.threshold)
        return InferenceResult(kind="json", data=data)

    async def _detect_face(self, request_data: dict[str, Any]) -> InferenceResult:
        request = FaceDetectRequest.model_validate(request_data)
        image_bytes = await self._request_image(request)
        data = await asyncio.to_thread(self.face_detector.detect, image_bytes, request.min_score, request.max_faces)
        return InferenceResult(kind="json", data=data)

    async def _detect_language(self, request_data: dict[str, Any]) -> InferenceResult:
        request = LanguageDetectRequest.model_validate(request_data)
        if request.audio_base64:
            audio = base64.b64decode(request.audio_base64)
        elif request.audio_url:
            # Only the opening it listens to is fetched, however long the recording.
            _, _, samples = await _stream_audio(request.audio_url, 0.0, float(LANGUAGE_MAX_SECONDS))
            if not len(samples):
                raise InferenceOperationError(400, "Language identification input is empty")
            data = await asyncio.to_thread(self.language_identifier.identify_samples, [samples], request.top_k)
            return InferenceResult(kind="json", data=data[0])
        else:
            raise InferenceOperationError(400, "Provide 'audio_url' or 'audio_base64'")
        data = await asyncio.to_thread(self.language_identifier.identify, audio, request.top_k)
        return InferenceResult(kind="json", data=data)

    async def _embed_text(self, request_data: dict[str, Any]) -> InferenceResult:
        try:
            request = TextEmbedRequest.model_validate(request_data)
        except ValidationError as exc:
            raise InferenceOperationError(400, f"Invalid text-embed request: {exc.errors()[0]['msg']}") from exc
        data = await asyncio.to_thread(self.text_embedder.embed, request)
        return InferenceResult(kind="json", data=data)

    async def _speech_duration(self, request_data: dict[str, Any]) -> InferenceResult:
        """How long some texts take to say, from Sparrow's duration predictor (CPU, core data): a
        usual pace, not one voice's. Nothing is synthesized and no engine is loaded."""
        try:
            request = SpeechDurationRequest.model_validate(request_data)
        except ValidationError as exc:
            raise InferenceOperationError(400, f"Invalid speech-duration request: {exc.errors()[0]['msg']}") from exc

        def predict() -> list[float]:
            from src.duration_alignment import shared_duration_budget

            predictor = shared_duration_budget(_server_config.voxcpm.duration_budget.model_dump())
            return predictor.predict_seconds([line.text for line in request.texts], request.language)

        seconds = await asyncio.to_thread(predict)
        return InferenceResult(
            kind="json",
            data={"lines": [{"id": line.id, "seconds": round(s, 3)} for line, s in zip(request.texts, seconds)]},
        )

    @staticmethod
    async def _request_audio(request: TranscribeRequest | ForceAlignRequest) -> np.ndarray:
        """The request's audio, decoded to 16 kHz mono float32."""
        if request.audio_base64:
            try:
                audio_bytes = base64.b64decode(request.audio_base64, validate=True)
            except ValueError as exc:
                raise TranscribeInputError("audio_base64 is not valid base64") from exc
        elif request.audio_url:
            # Streamed and decoded as it arrives: the recording is never held as a file.
            _, _, audio = await _stream_audio(request.audio_url, 0.0, None)
            return audio
        else:
            raise InferenceOperationError(400, "Provide 'audio_url' or 'audio_base64'")
        return await asyncio.to_thread(decode_transcribe_audio, audio_bytes)

    async def _transcribe(
        self, request_data: dict[str, Any], progress: ProgressSink | None = None
    ) -> InferenceResult:
        if not _server_config.transcribe.enabled:
            raise InferenceOperationError(503, "transcribe is not enabled on this worker")
        request = TranscribeRequest.model_validate(request_data)
        # Qwen reads the whole clip in one call, so the stages are all there is to say about it:
        # fetching and decoding the audio, reading it, then timing the words of what it heard.
        if progress is not None:
            progress("preparing", None, None)
        offset = 0.0
        if request.audio_url and (request.start_seconds is not None or request.end_seconds is not None):
            start, _, audio = await _stream_audio(
                request.audio_url, request.start_seconds or 0.0, request.end_seconds, request.cut_seconds
            )
            offset = start or 0.0
        else:
            audio = await self._request_audio(request)
        duration = len(audio) / TRANSCRIBE_SAMPLE_RATE
        stretch = {"duration": round(duration, 3), "startSeconds": round(offset, 3), "endSeconds": round(offset + duration, 3)}
        if duration < MIN_TRANSCRIBE_SECONDS:
            # A stretch past the recording's end, or one with nothing in it: no words, nothing read.
            return InferenceResult(
                kind="json",
                data={"text": "", "language": None, "languageCode": None, **({"timestamps": []} if request.timestamps else {}), **stretch},
            )
        await _await_engine_ready("transcribe")
        if progress is not None:
            progress("rendering", None, None)
        response = await asyncio.to_thread(
            _ensure_transcribe_worker().call,
            "transcribe",
            {"audio": audio, "language": request.language},
        )
        transcript = response.get("data") or {}
        text = str(transcript.get("text") or "")
        language = request.language or transcript.get("languageCode")
        data: dict[str, Any] = {
            "text": text,
            "language": transcript.get("language"),
            "languageCode": transcript.get("languageCode"),
        }
        if request.timestamps:
            if progress is not None:
                progress("finishing", None, None)
            # Each piece on its own audio: the aligner's work grows with length squared, and an hour
            # at once would hold up every other job's timings (it is one process) for many minutes.
            data["timestamps"] = [
                word
                for piece in transcript.get("pieces") or []
                for word in shift_words(
                    await self._transcript_timestamps(
                        piece["text"], audio[piece["startSample"] : piece["endSample"]], language
                    ),
                    offset + piece["startSample"] / TRANSCRIBE_SAMPLE_RATE,
                    piece["charStart"],
                )
            ]
        return InferenceResult(kind="json", data={**data, **stretch})

    async def _force_align(self, request_data: dict[str, Any]) -> InferenceResult:
        """Word timings of the caller's text on the audio (CTC aligner only, no ASR).

        Given ``ssml`` instead of ``text``, the clip is one this worker spoke:
        it is timed exactly as synthesis would have timed it, from the same
        SSML text, voice and language.
        """
        try:
            request = ForceAlignRequest.model_validate(request_data)
        except ValidationError as exc:
            # A request this worker cannot read is the caller's to fix: fail it
            # terminally (400) instead of letting it come back as a retry.
            raise TranscribeInputError(f"Invalid force-align request: {exc}") from exc
        if request.start_seconds is not None or request.end_seconds is not None:
            return await self._force_align_stretch(request)
        try:
            text = parse_ssml(request.ssml).text if request.ssml is not None else request.text or ""
        except ValueError as exc:
            raise TranscribeInputError(f"Invalid SSML: {exc}") from exc
        audio = await self._request_audio(request)
        explicit_language = _explicit_language(request.language, request.language_override)
        try:
            timestamps = (
                await _timed_words(
                    text,
                    audio,
                    TRANSCRIBE_SAMPLE_RATE,
                    request.language,
                    explicit_language,
                    explicit_language,
                    request.voice_id,
                )
                if request.ssml is not None
                else await self._transcript_timestamps(text, audio, request.language)
            )
        except ValueError as exc:
            raise TranscribeInputError(str(exc)) from exc
        return InferenceResult(kind="json", data={"text": text, "timestamps": timestamps})

    async def _force_align_stretch(self, request: ForceAlignRequest) -> InferenceResult:
        """One stretch of a long recording timed against its part of the text, complete by itself.

        The stretch is listened to (Qwen3-ASR, in its minute-long pieces cut at pauses), and what each
        piece heard is matched to the text (text_match) to find which part of the text it says;
        each piece's part is timed on its own audio, so the aligner never takes more than a piece at
        once. With ``partial_text``, the text runs past the stretch and ``charEnd`` says where the
        stretch stopped in it: the next stretch starts there. Times are the whole recording's,
        characters ``text``'s.
        """
        assert request.audio_url is not None and request.text is not None
        text = request.text
        start, _, audio = await _stream_audio(
            request.audio_url, request.start_seconds or 0.0, request.end_seconds, request.cut_seconds
        )
        offset = start or 0.0
        duration = len(audio) / TRANSCRIBE_SAMPLE_RATE
        stretch = {"duration": round(duration, 3), "startSeconds": round(offset, 3), "endSeconds": round(offset + duration, 3)}
        if duration < MIN_TRANSCRIBE_SECONDS or not text.strip():
            # Nothing to say, or nothing left of the text to say it with.
            return InferenceResult(
                kind="json",
                data={"text": "", "timestamps": [], "charEnd": len(text) if not request.partial_text else 0, **stretch},
            )
        if not _server_config.transcribe.enabled:
            raise InferenceOperationError(503, "a long recording's timings need transcribe on this worker")
        await _await_engine_ready("transcribe")
        heard = (
            await asyncio.to_thread(
                _ensure_transcribe_worker().call, "transcribe", {"audio": audio, "language": request.language}
            )
        ).get("data") or {}
        pieces = [piece for piece in heard.get("pieces") or [] if piece.get("endSample", 0) > piece.get("startSample", 0)]
        language = request.language or heard.get("languageCode")
        heard_text = str(heard.get("text") or "")
        # Where each piece starts in the text, and where the stretch stops in it.
        bounds = text_positions(
            heard_text, text, [piece["charStart"] for piece in pieces[1:]] + [len(heard_text)], language
        )
        end_char = bounds[-1] if request.partial_text else len(text)
        starts = [0, *bounds[:-1]]
        ends = [*bounds[:-1], end_char]
        samples = [(piece["startSample"], piece["endSample"]) for piece in pieces] or [(0, len(audio))]
        if not pieces:
            starts, ends = [0], [end_char]
        # The audio between pieces (pauses the cut skipped) belongs to the piece before it.
        samples = [
            (0 if index == 0 else first, samples[index + 1][0] if index + 1 < len(samples) else len(audio))
            for index, (first, _) in enumerate(samples)
        ]
        timestamps: list[dict[str, Any]] = []
        carry_from: int | None = None
        carry_sample = 0
        for index, ((first, last), char_start, char_end) in enumerate(zip(samples, starts, ends)):
            begin_char = char_start if carry_from is None else carry_from
            begin_sample = first if carry_from is None else carry_sample
            part = text[begin_char:char_end]
            if not part.strip():
                carry_from = None
                continue
            try:
                words = await self._transcript_timestamps(part, audio[begin_sample:last], language)
            except ValueError:
                if index + 1 < len(samples):
                    # A piece that can't be timed on its own goes in with the next one.
                    carry_from, carry_sample = begin_char, begin_sample
                    continue
                raise TranscribeInputError("The text could not be timed against the recording") from None
            carry_from = None
            timestamps.extend(shift_words(words, offset + begin_sample / TRANSCRIBE_SAMPLE_RATE, begin_char))
        return InferenceResult(
            kind="json",
            data={"text": text[:end_char], "timestamps": timestamps, "charEnd": end_char, **stretch},
        )

    @staticmethod
    async def _transcript_timestamps(
        text: str,
        audio: np.ndarray,
        language: str | None,
    ) -> list[dict[str, Any]]:
        """Word timings of a transcript, read in the language it was heard in."""
        return await _timed_words(text, audio, TRANSCRIBE_SAMPLE_RATE, language, language, None)

    async def _generate_music(
        self,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        """YuE2 song from the style and lyrics; with ``reference_url``, the vocal is re-voiced by Seed-VC.
        A staged song's ``revoice`` step re-voices the song its first step rendered (:class:`MusicRevoiceRequest`)."""
        config = _server_config.media
        if not config.music:
            raise InferenceOperationError(503, "generate-music is not enabled on this worker")
        request: MusicRequest | MusicRevoiceRequest
        if request_data.get("stage") == "revoice":
            request = MusicRevoiceRequest.model_validate(request_data)
            _check_staged_paths(request)
            command, body = "revoice", request.model_dump(include={"song_path"}, exclude_none=True)
        else:
            request = MusicRequest.model_validate(request_data)
            command, body = "generate", request.model_dump(exclude={"reference_url", "stage"}, exclude_none=True)
        job_id = f"generate-music-{uuid.uuid4().hex}"
        body["job_id"] = job_id
        if progress is not None:
            progress("preparing", None, None)
        await _await_engine_ready("media")
        # The song stays the file the runtime wrote; the scratch goes when the result is released.
        scratch = _media_scratch_dir("generate-music")
        try:
            body["output_dir"] = str(scratch)
            if request.reference_url:
                body["reference_path"] = str(await fetch_reference(request.reference_url, scratch / "reference"))
            if isinstance(request, MusicRevoiceRequest) and request.song_url:
                body["song_path"] = str(await _fetch_song(request.song_url, scratch))
            with listening_for_progress(job_id, progress):
                produced = await _ensure_media_runtime().request(
                    command, body, config.music_timeout_seconds, cancelled
                )
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
        return InferenceResult(
            kind="audio",
            content_type="audio/wav",
            file=ResultFile("audio/wav", path=Path(produced["path"])),
            data={key: produced[key] for key in ("seed", "mode") if key in produced},
            scratch=scratch,
        )

    async def _separate_audio(
        self,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        """A recording (audio or video) split into its speech, the result's file, and everything else,
        its ``background`` file; both 16-bit stereo FLAC at 44.1 kHz (src/api/dubbing.py)."""
        config = _server_config.media
        if not config.separation:
            raise InferenceOperationError(503, "separate-audio is not enabled on this worker")
        try:
            request = SeparateAudioRequest.model_validate(request_data)
        except ValidationError as exc:
            raise InferenceOperationError(400, f"Invalid separate-audio request: {exc}") from exc
        job_id = f"separate-audio-{uuid.uuid4().hex}"
        if progress is not None:
            progress("preparing", None, None)
        await _await_engine_ready("media")
        scratch = _media_scratch_dir("separate-audio")
        try:
            try:
                source = await fetch_to_file(
                    request.audio_url,
                    scratch / "input",
                    MAX_DUB_INPUT_BYTES,
                    url_name="audio_url",
                    timeout_seconds=DOWNLOAD_TIMEOUT_SECONDS,
                )
            except DownloadError as exc:
                raise InferenceOperationError(exc.status_code, str(exc)) from exc
            body = {"job_id": job_id, "input_path": str(source), "output_dir": str(scratch)}
            with listening_for_progress(job_id, progress):
                produced = await _ensure_media_runtime().request(
                    "separate", body, config.separation_timeout_seconds, cancelled
                )
            source.unlink(missing_ok=True)
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
        return InferenceResult(
            kind="audio",
            content_type="audio/flac",
            file=ResultFile("audio/flac", path=Path(produced["path"])),
            files={"background": ResultFile("audio/flac", path=Path(produced["background_path"]))},
            data={"duration": produced["duration"]},
            scratch=scratch,
        )

    async def _gpu_render(
        self,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        """A map animation or a three.js scene drawn on the card, a silent mp4 (src/api/gpu_render.py)."""
        if _gpu_render is None:
            raise InferenceOperationError(503, "gpu-render is not enabled on this worker")
        try:
            request = GpuRenderRequest.model_validate(request_data).request
        except ValidationError as exc:
            raise InferenceOperationError(400, f"Invalid gpu-render request: {exc}") from exc
        if progress is not None:
            progress("preparing", None, None)
        scratch = _media_scratch_dir("gpu-render")
        try:
            files: dict[str, Path] = {}
            left = MAX_FILES_BYTES
            for file in getattr(request, "files", ()):
                try:
                    files[file.name] = await fetch_to_file(
                        file.url,
                        scratch / "files" / file.name,
                        min(MAX_FILE_BYTES, left),
                        url_name=file.name,
                        timeout_seconds=GPU_RENDER_DOWNLOAD_SECONDS,
                    )
                except DownloadError as exc:
                    raise InferenceOperationError(exc.status_code, f"The scene's file {file.name} could not be fetched: {exc}") from exc
                left -= files[file.name].stat().st_size
            await _await_engine_ready("gpu_render")
            video = await _gpu_render.render(request, files, scratch, progress, cancelled)
            content_type = "video/webm" if video.suffix == ".webm" else "video/mp4"
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
        return InferenceResult(
            kind="audio",
            content_type=content_type,
            file=ResultFile(content_type, path=video),
            data={"width": request.width, "height": request.height},
            scratch=scratch,
        )

    async def _diarize(
        self, request_data: dict[str, Any], progress: ProgressSink | None = None
    ) -> InferenceResult:
        """Who speaks when, and each speaker's cleanest stretches to clone from (src/api/dubbing.py)."""
        if _diarization is None:
            raise InferenceOperationError(503, "diarize is not enabled on this worker")
        try:
            request = DiarizeRequest.model_validate(request_data)
        except ValidationError as exc:
            raise InferenceOperationError(400, f"Invalid diarize request: {exc}") from exc

        async def fetch(url: str, dest: Path, url_name: str) -> Path:
            try:
                return await fetch_to_file(
                    url, dest, MAX_DUB_INPUT_BYTES, url_name=url_name, timeout_seconds=DOWNLOAD_TIMEOUT_SECONDS
                )
            except DownloadError as exc:
                raise InferenceOperationError(exc.status_code, str(exc)) from exc

        try:
            data = await _diarization.run(request, fetch, progress)
        except ValueError as exc:
            raise InferenceOperationError(400, str(exc)) from exc
        return InferenceResult(kind="json", data=data)

    async def _render_h3(
        self,
        operation: str,
        request_data: dict[str, Any],
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> InferenceResult:
        """H3 ``videogen`` (image to video) / ``lipsync`` (image + speech to video), an mp4, or
        ``imagegen`` (a still), a PNG.

        The result travels like audio (``kind`` "audio", ``audioBase64`` on /task/sync) with
        ``content_type`` video/mp4 or image/png; its data carries the seed, size and render metrics.
        A continuable videogen clip also returns its restored last frame as the ``lastFrame`` file, a
        ``generate`` lipsync its kept rest stills as ``still<k>`` files. A videogen chain part
        (``latent_only``) is its latent (safetensors, application/octet-stream); ``return_latent`` adds
        it as the ``latent`` file; ``videogen-chain-decode`` decodes a chain's latents into one mp4.
        """
        config = _server_config.media
        feature = "videogen" if operation == "videogen-chain-decode" else operation
        if not getattr(config, feature):
            raise InferenceOperationError(503, f"{operation} is not enabled on this worker")
        model = {
            "videogen": VideogenRequest,
            "videogen-chain-decode": VideogenChainDecodeRequest,
            "lipsync": LipsyncRequest,
            "imagegen": ImagegenRequest,
        }[operation]
        if operation == "lipsync" and request_data.get("stage") in ("chunk", "assemble"):
            # A staged lipsync's chunk / assemble task (the plan task is a LipsyncRequest).
            model = LipsyncStageRequest
        request = model.model_validate(request_data)
        if isinstance(request, VideogenRequest) and request.chain is not None:
            raise MediaInputError("a chain part runs on Taskflow, whose worker reads its latents from the lease")
        if isinstance(request, VideogenChainDecodeRequest) and request.latent_paths is None:
            if request.latent_artifact_ids is not None:
                raise MediaInputError("latent_artifact_ids are read from a Taskflow lease; send latent_urls")
        _check_staged_paths(request)
        if progress is not None and operation == "lipsync" and request_data.get("stage") in ("plan", "chunk"):
            # A staged job finishes in its assemble task; the runtime's closing "finishing" after a plan
            # or a chunk would read as the whole job finishing.
            progress = _without_finishing(progress)
        timeout = getattr(config, f"{feature}_timeout_seconds")
        if isinstance(request, VideogenRequest) and (request.duration_seconds or 0) > 10:
            # A long clip renders a part per ~9 s.
            timeout *= math.ceil(request.duration_seconds / 9)
        if progress is not None:
            progress("preparing", None, None)
        await _await_engine_ready("media")
        # The render stays the file the runtime wrote; the scratch goes when the result is released.
        scratch = _media_scratch_dir(operation)
        try:
            body = {
                "job_id": f"{operation}-{uuid.uuid4().hex}",
                "payload": (
                    request.runtime_payload()
                    if isinstance(request, (LipsyncRequest, LipsyncStageRequest, VideogenChainDecodeRequest))
                    else request.model_dump(exclude_none=True)
                ),
                "output_dir": str(scratch),
            }
            # Only a rented machine is held to a pace: another machine can take its job.
            pace = config.h3_pace.get(feature) if machine_fitness.replaceable() else None
            with listening_for_progress(body["job_id"], progress):
                try:
                    produced = await _ensure_media_runtime().request(
                        feature, body, timeout, cancelled, stall_seconds=config.h3_stall_seconds, pace=pace
                    )
                except (MediaStalled, MediaTimedOut, MediaTooSlow) as error:
                    # A rented machine too slow for H3: it stops taking H3 work, so the retry goes to
                    # another worker, and fails its machine check, so maydeploy moves it (src/machine_fitness).
                    if machine_fitness.mark_unfit(machine_fitness.H3_TASK_TYPES, f"{operation}: {error}"):
                        _LOGGER.warning(
                            "This machine cannot run H3 (%s): it stops pulling %s and fails its machine check",
                            error,
                            sorted(machine_fitness.H3_TASK_TYPES),
                        )
                    raise
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
        content_type = _h3_content_type(produced["path"], "image/png" if operation == "imagegen" else "video/mp4")
        # A continuable videogen clip's restored last frame: the next clip's image_url; a generate
        # lipsync's rest stills (still<k>, PNG); a videogen clip's latent; a staged lipsync's plan
        # audio and chunk boundary frames.
        last_frame = produced.get("last_frame_path")
        files = {
            name: ResultFile(_h3_content_type(path, "application/octet-stream"), path=Path(path))
            for name, path in (produced.get("files") or {}).items()
        }
        if last_frame:
            files["lastFrame"] = ResultFile("image/jpeg", path=Path(last_frame))
        return InferenceResult(
            kind="audio",
            content_type=content_type,
            file=ResultFile(content_type, path=Path(produced["path"])),
            data={
                **_camel_keys(produced["item"]),
                "seed": produced["seed"],
                "wallSeconds": produced["metrics"].get("wall_seconds"),
            },
            files=files or None,
            scratch=scratch,
        )


# Media runtime result files by suffix: a chain latent (safetensors) and a staged lipsync's state (tar)
# are opaque bytes; a staged lipsync's plan returns the job's audio, its chunks their renders.
_H3_FILE_TYPES = {
    ".safetensors": "application/octet-stream",
    ".tar": "application/octet-stream",
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _h3_content_type(path: str, default: str) -> str:
    """A media runtime file's content type, by its suffix; ``default`` for one not listed."""
    return _H3_FILE_TYPES.get(Path(path).suffix.lower(), default)


def _without_finishing(progress: ProgressSink) -> ProgressSink:
    """``progress`` without its "finishing" reports."""

    def report(stage: Any, current: int | None, total: int | None) -> None:
        if stage != "finishing":
            progress(stage, current, total)

    return report


def _check_staged_paths(request: BaseModel) -> None:
    """Input paths are the worker's own lease downloads (a videogen ``chain``, a staged lipsync's or song's
    earlier stages), in the media scratch; a caller's path anywhere else is refused."""
    root = _media_scratch_root().resolve()
    paths = [
        getattr(request, name, None)
        for name in ("continue_latent_path", "chain_reference_latent_path", "state_path", "boundary_path", "song_path")
    ]
    paths += list(getattr(request, "latent_paths", None) or [])
    paths += list(getattr(request, "chunk_paths", None) or [])
    if isinstance(request, LipsyncStageRequest):
        paths.append(request.audio_path)
    for path in paths:
        if path is not None and not Path(path).resolve().is_relative_to(root):
            raise MediaInputError(f"{path} is not a worker-staged input")


def _camel_keys(value: Any) -> Any:
    """snake_case dict keys (the media runtime's) as the camelCase the API results use."""
    if isinstance(value, dict):
        return {
            "".join(part if i == 0 else part[:1].upper() + part[1:] for i, part in enumerate(str(key).split("_"))):
            _camel_keys(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_camel_keys(item) for item in value]
    return value


class SyncTaskInput(BaseModel):
    """Generic development task accepted by /task/sync."""

    model_config = {"extra": "forbid"}

    operation: Literal[
        "synthesize",
        "voice-design",
        "voice-enhance",
        "voice-change",
        "voice-anchor",
        "detect-nudity",
        "detect-face",
        "detect-language",
        "text-embed",
        "speech-duration",
        "transcribe",
        "force-align",
        "generate-music",
        "videogen",
        "videogen-chain-decode",
        "lipsync",
        "imagegen",
        "separate-audio",
        "gpu-render",
        "diarize",
    ]
    request: dict[str, Any]


class SyncTaskRequest(BaseModel):
    """Runpod-style synchronous task envelope."""

    model_config = {"extra": "forbid"}

    input: SyncTaskInput


class SyncTaskBatchRequest(BaseModel):
    """Batch of task envelopes accepted by /task/batch."""

    model_config = {"extra": "forbid"}

    inputs: list[SyncTaskInput] = Field(..., min_length=1)


def _task_output_payload(result: InferenceResult) -> dict[str, Any]:
    """Shape one inference result for /task/sync and /task/batch alike.

    These routes were asked for the bytes themselves, so a result held as a file is read here to
    answer with — the one place that reads one — and released either way.
    """
    try:
        if result.kind == "json":
            return {"status": "COMPLETED", "kind": "json", "data": result.data}
        audio = result.audio if result.audio is not None else (result.file.read() if result.file else b"")
        return {
            **(result.data or {}),
            "status": "COMPLETED",
            "kind": "audio",
            "contentType": result.content_type,
            "audioBase64": base64.b64encode(audio).decode("ascii"),
            **(
                {
                    "files": {
                        name: {"contentType": file.content_type, "base64": base64.b64encode(file.read()).decode("ascii")}
                        for name, file in result.files.items()
                    }
                }
                if result.files
                else {}
            ),
        }
    finally:
        result.release()


def _task_failure_payload(error: BaseException) -> dict[str, Any]:
    """Shape one per-task failure for /task/batch."""
    if isinstance(error, InferenceOperationError):
        return {
            "status": "FAILED",
            "httpStatus": error.status_code,
            "error": jsonable_encoder(error.detail),
        }
    return {"status": "FAILED", "httpStatus": 500, "error": str(error)}


def create_app(config: ServerConfig | None = None, session: LzTtsInferenceSession | None = None) -> FastAPI:
    """Create the development-only synchronous task adapter."""
    global _server_config
    session = session or LzTtsInferenceSession(config)
    _server_config = session.config

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        await session.start()
        try:
            yield
        finally:
            await session.close()

    app = FastAPI(
        title="LZAI synchronous task adapter",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def api_key_auth_middleware(request: Request, call_next):
        # Health probes must work without credentials so the orchestrator can
        # gate traffic on the worker's Taskflow readiness; so must maydeploy's machine check.
        if request.url.path in ("/health", MACHINE_CHECK_PATH):
            return await call_next(request)
        provided_api_key = _request_api_key(request)
        _scrub_api_key_query_param(request)
        expected_api_key = _configured_api_key()
        if not expected_api_key:
            return JSONResponse(status_code=503, content={"error": "API_KEY is not configured"})
        if not provided_api_key or not secrets.compare_digest(provided_api_key, expected_api_key):
            return JSONResponse(status_code=401, content={"error": "Invalid or missing API key"})
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, str]:
        info = get_health_status()
        # 200 only when fully joined and healthy. Both ``starting`` (still
        # booting / reconnecting from cold) and ``error`` (joined but
        # unhealthy) return 503 so orchestrators pull traffic in both cases.
        return JSONResponse(
            status_code=200 if info["status"] == "ok" else 503,
            content=info,
        )

    @app.get(MACHINE_CHECK_PATH)
    async def machine_check_verdict():
        # The startup check's server gave this port up to the worker; maydeploy asks again here
        # (recheckSeconds), and hears ``fail`` once a job has shown the machine unfit.
        answer = machine_fitness.verdict()
        if answer is None:
            return JSONResponse(status_code=404, content={"error": "no machine check on this worker"})
        return answer

    @app.post("/task/sync")
    async def sync_task(task: SyncTaskRequest):
        started = time.perf_counter()
        try:
            result = await session.execute(task.input.operation, task.input.request)
        except InferenceOperationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"status": "FAILED", "error": jsonable_encoder(exc.detail)},
            )
        except Exception as exc:
            _LOGGER.exception("Synchronous inference task failed operation=%s", task.input.operation)
            return JSONResponse(
                status_code=500,
                content={"status": "FAILED", "error": str(exc)},
            )

        return {
            "status": "COMPLETED",
            "executionTime": time.perf_counter() - started,
            "output": _task_output_payload(result),
        }

    @app.post("/task/batch")
    async def batch_tasks(batch: SyncTaskBatchRequest):
        """Run inputs exactly like a Taskflow lease batch does.

        This calls ``LzTtsInferenceSession.execute_many``, the same entry point
        the headless worker feeds its pulled lease batch into, so batch
        planning and backend batching behave like production.
        """
        started = time.perf_counter()
        try:
            outcomes = await session.execute_many(
                [(item.operation, item.request) for item in batch.inputs]
            )
        except InferenceOperationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"status": "FAILED", "error": jsonable_encoder(exc.detail)},
            )
        except Exception as exc:
            _LOGGER.exception("Synchronous inference batch failed")
            return JSONResponse(
                status_code=500,
                content={"status": "FAILED", "error": str(exc)},
            )

        outputs = [
            _task_failure_payload(outcome)
            if isinstance(outcome, BaseException)
            else _task_output_payload(outcome)
            for outcome in outcomes
        ]
        return {
            "status": "COMPLETED",
            "executionTime": time.perf_counter() - started,
            "outputs": outputs,
        }

    return app

app = create_app()


def run():
    """Run the server with uvicorn."""
    import os

    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    _LOGGER.info("Starting server at http://%s:%d", host, port)
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)
