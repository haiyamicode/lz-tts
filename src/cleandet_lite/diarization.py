"""Coverage diarization: who speaks when, over every second of speech.

The clean gate (``segmentation_pipeline``) keeps only chunks one speaker has to
themselves. Dubbing needs the opposite as well: every stretch of speech labelled
with its speaker, overlaps and all, and for each speaker the cleanest stretches
to clone a voice from. This module runs the same three ONNX models the gate
ships (Silero VAD, cleandet segmentation v3, CAMP++) as a full diarizer:

1. The cleandet segmentation model slides over the whole recording (10 s
   windows, ``step_sec`` apart) and gives each window up to three *local*
   speakers, frame by frame (powerset, at most two at once).
2. Each local speaker of each window is embedded with CAMP++ on the frames it
   has to itself (all its frames when it is never alone).
3. The embeddings are clustered globally: average cosine linkage cut at
   ``threshold`` — or into exactly ``num_speakers`` / within
   ``min_speakers``..``max_speakers`` — and clusters with too little speech are
   folded into their nearest neighbour.
4. Every local speaker (the short and overlapped ones too) is assigned to a
   centroid, never two of a window's speakers to the same one (Hungarian).
5. The windows are stitched back onto one frame grid: per frame, the number of
   speakers the windows agree on, filled by the clusters most active there.
6. Turns come out of that grid (gaps under ``merge_gap_sec`` bridged, blips
   under ``min_turn_sec`` dropped), each marked ``clean`` when nobody else is
   heard in it, and each speaker gets the cleanest stretches of
   ``sample_min_sec``..``sample_max_sec`` to clone from, best first.

Reference clips (``references``) name the speakers they match. Torch-free:
numpy, scipy and onnxruntime only, so it vendors into a worker as is.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from .onnx_backend import (
    NumpyPowerset,
    OnnxCampPlus,
    OnnxSegmentationModel,
    OnnxSileroVad,
    kaldi_fbank,
    load_onnx_manifest,
)
from .vad import get_speech_timestamps

SAMPLE_RATE = 16000
FBANK_STEP_SEC = 0.010


@dataclass(frozen=True)
class DiarizationConfig:
    """Every knob of the diarizer. Presets set the defaults; callers override fields."""

    # --- sliding segmentation ---
    step_sec: float = 1.0
    segmentation_batch_size: int = 32
    input_target_rms: float = 0.09
    input_maximum_peak: float = 1.0
    # --- embeddings ---
    min_embed_sec: float = 0.6  # a local speaker needs this much (alone, else at all) to vote in clustering
    min_assign_sec: float = 0.1  # below this a local speaker is ignored entirely
    # --- clustering ---
    threshold: float = 0.62  # cosine similarity at which two clusters stop merging
    linkage_method: str = "average"
    min_cluster_sec: float = 5.0  # a cluster with less speech (seconds) is folded into its nearest
    # --- reconstruction ---
    vad_gate: bool = True  # drop labels where Silero hears no speech
    vad_threshold: float = 0.5
    vad_pad_sec: float = 0.1
    activity_threshold: float = 0.5
    # --- turns ---
    exclusive: bool = True
    merge_gap_sec: float = 0.3
    min_turn_sec: float = 0.2
    # --- clean flag / samples ---
    clean_other_threshold: float = 0.15  # another speaker this likely in a frame makes it unclean
    # A moment of a turn is clean, or it isn't: one voice, and no other speaker as likely as this.
    clean_part_threshold: float = 0.5
    sample_min_sec: float = 4.0
    sample_max_sec: float = 15.0
    max_samples: int = 5
    sample_edge_trim_sec: float = 0.05
    # --- enrollment ---
    reference_threshold: float = 0.45
    # --- speaker counts ---
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None


PRESETS: dict[str, dict[str, Any]] = {
    # Many speakers kept apart, at the risk of one voice split in two.
    "strict": {"threshold": 0.65, "min_cluster_sec": 3.0},
    # Tuned on VoxConverse dev (broadcast/web video, closest to what gets dubbed) and AMI.
    "balanced": {},
    # Fewer speakers: one voice in two settings stays one.
    "loose": {"threshold": 0.55, "min_cluster_sec": 8.0},
}


def config_for(preset: str = "balanced", **overrides: Any) -> DiarizationConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; use one of {sorted(PRESETS)}")
    values = {**PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None}}
    return replace(DiarizationConfig(), **values)


@dataclass
class Reference:
    name: str
    audio: np.ndarray  # 16 kHz mono float32


@dataclass
class _Local:
    """One local speaker of one window."""

    window: int
    slot: int
    active_sec: float
    clean_sec: float
    embedding: np.ndarray | None = None
    cluster: int = -1


@dataclass
class Analysis:
    audio: np.ndarray
    speech: list[tuple[float, float]] | None
    starts: np.ndarray
    soft: np.ndarray
    hard: np.ndarray
    locals_: list[_Local]
    timings: dict[str, float]


@dataclass
class DiarizationResult:
    duration: float
    speakers: list[dict[str, Any]]
    turns: list[dict[str, Any]]
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"duration": self.duration, "speakers": self.speakers, "turns": self.turns}


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------


def decode_audio(source: str | Path | bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Any file ffmpeg reads (audio or video) as mono float32 at ``sample_rate``."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    data = None
    if isinstance(source, (bytes, bytearray)):
        cmd += ["-i", "pipe:0"]
        data = bytes(source)
    else:
        cmd += ["-i", str(source)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if proc.returncode != 0:
        raise ValueError(f"could not decode audio: {proc.stderr.decode(errors='replace')[-400:]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if not len(audio):
        raise ValueError("the audio is empty")
    return audio


def _normalize(samples: np.ndarray, target_rms: float, peak: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if len(samples) else 0.0
    top = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if top <= 1e-8 or rms <= 0.0:
        return samples
    return (samples * min(target_rms / rms, peak / top)).astype(np.float32)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Models:
    """The three ONNX models, loaded once and shared between requests."""

    def __init__(
        self, onnx_dir: str | Path, providers: Sequence[str] | None = None, threads: int | None = None
    ) -> None:
        from . import onnx_backend

        onnx_dir = Path(onnx_dir)
        manifest = load_onnx_manifest(onnx_dir)
        if providers is not None:
            _force_providers(providers)
        onnx_backend.set_intra_op_threads(threads)
        self.segmentation = OnnxSegmentationModel(onnx_dir / "cleandet_segmentation_v3.onnx", manifest)
        self.campplus = OnnxCampPlus(onnx_dir / "campplus_sv.onnx", manifest)
        self.vad_path = onnx_dir / "silero_vad.onnx"
        meta = manifest["segmentation"]
        self.window_samples = int(meta["window_samples"])
        self.num_frames = int(meta["num_frames"])
        self.frame_step = float(meta["frame_step_sec"])
        self.frame_centers = np.asarray(meta["frame_centers"], dtype=np.float64)
        self.local_speakers = int(meta["classes"])
        self.powerset = NumpyPowerset(self.local_speakers, int(meta["max_speakers_per_frame"]))

    def new_vad(self) -> OnnxSileroVad:
        # Silero is stateful: one per run.
        return OnnxSileroVad(self.vad_path)


def _force_providers(providers: Sequence[str]) -> None:
    from . import onnx_backend

    wanted = list(providers)
    onnx_backend._gpu_providers = lambda: wanted  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Diarizer
# ---------------------------------------------------------------------------


class Diarizer:
    def __init__(self, models: Models) -> None:
        self.models = models

    def run(
        self,
        audio: np.ndarray,
        config: DiarizationConfig | None = None,
        references: Sequence[Reference] = (),
        on_progress: Callable[[str, float], None] | None = None,
    ) -> DiarizationResult:
        config = config or DiarizationConfig()
        analysis = self.analyze(audio, config, on_progress)
        result = self.resolve(analysis, config, references)
        if on_progress:
            on_progress("done", 1.0)
        return result

    def analyze(
        self,
        audio: np.ndarray,
        config: DiarizationConfig,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> "Analysis":
        """The model passes (VAD, segmentation, embeddings): everything ``resolve`` re-clusters from."""
        _check_counts(config)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not len(audio):
            raise ValueError("audio must be non-empty mono")
        if not np.all(np.isfinite(audio)):
            audio = np.nan_to_num(audio)
        timings: dict[str, float] = {}
        report = on_progress or (lambda stage, fraction: None)

        started = time.perf_counter()
        speech = self._vad(audio, config) if config.vad_gate else None
        timings["vad"] = time.perf_counter() - started
        report("vad", 1.0)

        started = time.perf_counter()
        starts, soft, hard = self._segment(audio, config, report)
        timings["segmentation"] = time.perf_counter() - started

        started = time.perf_counter()
        locals_ = self._embed_locals(audio, starts, soft, hard, config, report)
        timings["embedding"] = time.perf_counter() - started
        return Analysis(audio, speech, starts, soft, hard, locals_, timings)

    def resolve(
        self, analysis: "Analysis", config: DiarizationConfig, references: Sequence[Reference] = ()
    ) -> DiarizationResult:
        """Clustering, reconstruction, turns and samples, on an ``analyze`` pass (re-runnable)."""
        _check_counts(config)
        audio, starts = analysis.audio, analysis.starts
        timings = dict(analysis.timings)
        for local in analysis.locals_:
            local.cluster = -1
        started = time.perf_counter()
        centroids = self._cluster(analysis.locals_, config)
        self._assign(analysis.locals_, centroids, len(starts), config)
        timings["clustering"] = time.perf_counter() - started

        started = time.perf_counter()
        grid_step = self.models.frame_step
        activity, count, other = self._reconstruct(
            len(audio), starts, analysis.soft, analysis.hard, analysis.locals_, len(centroids), config
        )
        speech = analysis.speech if config.vad_gate else None
        if speech is not None:
            mask = _speech_mask(speech, len(count), grid_step, config.vad_pad_sec)
            count = np.where(mask, count, 0)
        labels = _frame_labels(activity, count, config.exclusive)
        turns = _turns(labels, other, count, len(centroids), grid_step, config)
        speakers, turns = self._speakers(audio, turns, centroids, references, config)
        timings["reconstruction"] = time.perf_counter() - started
        return DiarizationResult(duration=len(audio) / SAMPLE_RATE, speakers=speakers, turns=turns, timings=timings)

    # --- stages -----------------------------------------------------------

    def _vad(self, audio: np.ndarray, config: DiarizationConfig) -> list[tuple[float, float]]:
        spans = get_speech_timestamps(
            audio,
            self.models.new_vad(),
            threshold=config.vad_threshold,
            sampling_rate=SAMPLE_RATE,
            min_speech_duration_ms=150,
            min_silence_duration_ms=100,
            speech_pad_ms=30,
        )
        return [(int(span["start"]) / SAMPLE_RATE, int(span["end"]) / SAMPLE_RATE) for span in spans]

    def _segment(self, audio, config, report):
        models = self.models
        window = models.window_samples
        step = max(1, int(round(config.step_sec * SAMPLE_RATE)))
        total = len(audio)
        if total <= window:
            starts = [0]
        else:
            starts = list(range(0, total - window + 1, step))
            if starts[-1] != total - window:
                starts.append(total - window)
        soft = np.zeros((len(starts), models.num_frames, models.local_speakers), dtype=np.float32)
        hard = np.zeros_like(soft)
        batch = config.segmentation_batch_size
        for first in range(0, len(starts), batch):
            chunk = starts[first : first + batch]
            waves = np.zeros((len(chunk), window), dtype=np.float32)
            for row, start in enumerate(chunk):
                piece = audio[start : start + window]
                waves[row, : len(piece)] = piece
                waves[row] = _normalize(waves[row], config.input_target_rms, config.input_maximum_peak)
            log_probs = np.asarray(models.segmentation(waves).cpu())
            soft[first : first + len(chunk)] = models.powerset.to_multilabel(log_probs, soft=True)
            hard[first : first + len(chunk)] = models.powerset.to_multilabel(log_probs, soft=False)
            report("segmentation", min(1.0, (first + len(chunk)) / len(starts)))
        # Frames past the end of a short recording hear only padding.
        if total < window:
            valid = models.frame_centers < total / SAMPLE_RATE
            soft[:, ~valid] = 0.0
            hard[:, ~valid] = 0.0
        return np.asarray(starts), soft, hard

    def _embed_locals(self, audio, starts, soft, hard, config, report) -> list[_Local]:
        models = self.models
        step = models.frame_step
        locals_: list[_Local] = []
        jobs: list[tuple[_Local, np.ndarray]] = []
        window = models.window_samples
        for w, start in enumerate(starts):
            activity = hard[w]
            if not activity.any():
                continue
            piece = audio[start : start + window]
            if len(piece) < window:
                piece = np.pad(piece, (0, window - len(piece)))
            fbank = kaldi_fbank(piece, SAMPLE_RATE, models.campplus.feature_dim)
            fbank_times = np.arange(len(fbank)) * FBANK_STEP_SEC + 0.0125
            frame_of_fbank = np.clip(np.round((fbank_times - models.frame_centers[0]) / step).astype(int), 0, models.num_frames - 1)
            alone = activity.sum(axis=1) == 1
            for slot in range(models.local_speakers):
                active = activity[:, slot] > 0
                active_sec = float(active.sum()) * step
                if active_sec < config.min_assign_sec:
                    continue
                clean = active & alone
                clean_sec = float(clean.sum()) * step
                local = _Local(window=w, slot=slot, active_sec=active_sec, clean_sec=clean_sec)
                locals_.append(local)
                frames = clean if clean_sec >= config.min_embed_sec else active
                selected = fbank[frames[frame_of_fbank]]
                if len(selected) < 20:  # < 0.2 s of features: too little to embed at all
                    continue
                jobs.append((local, selected - selected.mean(axis=0, keepdims=True)))
        # Batch by similar length: zero padding would leak into CAMP++'s statistics pooling.
        jobs.sort(key=lambda job: len(job[1]))
        done = 0
        index = 0
        while index < len(jobs):
            length = len(jobs[index][1])
            group = [job for job in jobs[index : index + 64] if len(job[1]) <= length * 1.1 + 2]
            features = [job[1] for job in group]
            target = max(len(f) for f in features)
            # Repeat-pad (not zero-pad) the few short ones up to the group's length.
            padded = [np.resize(f, (target, f.shape[1])) if len(f) < target else f for f in features]
            embeddings = models.campplus.embed_fbank_batch(padded)
            for (local, _), embedding in zip(group, embeddings):
                norm = float(np.linalg.norm(embedding))
                local.embedding = embedding / max(norm, 1e-9)
            index += len(group)
            done += len(group)
            report("embedding", done / len(jobs))
        return locals_

    def _cluster(self, locals_: list[_Local], config: DiarizationConfig) -> np.ndarray:
        voters = [l for l in locals_ if l.embedding is not None and max(l.clean_sec, 0) >= config.min_embed_sec]
        if not voters:
            voters = [l for l in locals_ if l.embedding is not None]
        if not voters:
            return np.zeros((0, self.models.campplus.embedding_dim), dtype=np.float32)
        embeddings = np.stack([l.embedding for l in voters])
        # Windows overlap (10 s windows every step_sec): each second of speech is in up to
        # window/step of them. Dividing that out makes a cluster's mass seconds of speech.
        windows_per_second = min(
            self.models.window_samples / SAMPLE_RATE / config.step_sec, max(l.window for l in locals_) + 1
        )
        weights = np.asarray([max(l.clean_sec, l.active_sec * 0.25) for l in voters]) / max(windows_per_second, 1.0)
        labels = _agglomerate(embeddings, config)
        labels = _fold_small_clusters(embeddings, labels, weights, config)
        return _centroids(embeddings, labels)

    def _assign(self, locals_: list[_Local], centroids: np.ndarray, num_windows: int, config) -> None:
        if not len(centroids):
            return
        by_window: dict[int, list[_Local]] = {}
        for local in locals_:
            by_window.setdefault(local.window, []).append(local)
        for group in by_window.values():
            embedded = [l for l in group if l.embedding is not None]
            if embedded:
                scores = np.stack([l.embedding for l in embedded]) @ centroids.T
                if len(centroids) >= len(embedded):
                    rows, cols = linear_sum_assignment(-scores)
                    for row, col in zip(rows, cols):
                        embedded[row].cluster = int(col)
                else:
                    for row, local in enumerate(embedded):
                        local.cluster = int(np.argmax(scores[row]))

    def _reconstruct(self, total_samples, starts, soft, hard, locals_, num_clusters, config):
        models = self.models
        step = models.frame_step
        grid = _grid_len(total_samples, step)
        activity = np.zeros((num_clusters, grid), dtype=np.float32)
        weight = np.zeros(grid, dtype=np.float32)
        count_sum = np.zeros(grid, dtype=np.float32)
        # Each window's frames, as global grid indexes; frames near a window's edges count less.
        offsets = np.round(models.frame_centers / step).astype(int)
        taper = np.hanning(models.num_frames + 2)[1:-1].astype(np.float32) + 1e-3
        cluster_of = {(l.window, l.slot): l.cluster for l in locals_ if l.cluster >= 0}
        for w, start in enumerate(starts):
            base = int(round(start / SAMPLE_RATE / step))
            index = base + offsets
            keep = index < grid
            idx = index[keep]
            t = taper[keep]
            np.add.at(weight, idx, t)
            np.add.at(count_sum, idx, hard[w][keep].sum(axis=1) * t)
            for slot in range(models.local_speakers):
                cluster = cluster_of.get((w, slot))
                if cluster is None:
                    continue
                np.add.at(activity[cluster], idx, soft[w][keep, slot] * t)
        safe = np.maximum(weight, 1e-6)
        activity /= safe
        count = np.rint(count_sum / safe).astype(np.int64)
        count[weight <= 0] = 0
        # How likely a second speaker is, frame by frame: the runner-up cluster's activity.
        if num_clusters >= 2:
            ordered = np.sort(activity, axis=0)
            other = ordered[-2]
        else:
            other = np.zeros(grid, dtype=np.float32)
        return activity, count, other

    def _speakers(self, audio, turns, centroids, references, config):
        if not turns:
            return [], []
        # Number speakers by first appearance.
        order: dict[int, int] = {}
        for turn in sorted(turns, key=lambda t: t["start"]):
            order.setdefault(turn["cluster"], len(order))
        names = self._match_references(audio, references, centroids, list(order), config)
        speakers: list[dict[str, Any]] = []
        ids = {cluster: f"S{rank + 1}" for cluster, rank in order.items()}
        for cluster, rank in sorted(order.items(), key=lambda item: item[1]):
            own = [t for t in turns if t["cluster"] == cluster]
            speaker = {
                "id": ids[cluster],
                **({"name": names[cluster]} if cluster in names else {}),
                "seconds": round(sum(t["end"] - t["start"] for t in own), 3),
                "samples": self._samples(audio, own, centroids[cluster] if len(centroids) else None, config),
                "clean": [
                    {"start": round(start, 3), "end": round(end, 3)}
                    for start, end, _ in sorted(p for t in own for p in t["clean_parts"])
                    if end - start >= MIN_CLEAN_PART_SEC
                ],
            }
            speakers.append(speaker)
        public_turns = []
        for turn in sorted(turns, key=lambda t: (t["start"], t["end"])):
            item = {
                "start": round(turn["start"], 3),
                "end": round(turn["end"], 3),
                "speaker": ids[turn["cluster"]],
                "clean": turn["clean"],
            }
            if turn["overlap"]:
                item["overlap"] = True
            public_turns.append(item)
        return speakers, public_turns

    def _match_references(self, audio, references, centroids, clusters, config) -> dict[int, str]:
        if not references or not len(centroids):
            return {}
        embeddings = []
        for ref in references:
            embeddings.append(self._embed_clip(ref.audio))
        refs = np.stack(embeddings)
        scores = refs @ centroids[clusters].T
        rows, cols = linear_sum_assignment(-scores)
        names = {}
        for row, col in zip(rows, cols):
            if scores[row, col] >= config.reference_threshold:
                names[clusters[col]] = references[row].name
        return names

    def _embed_clip(self, clip: np.ndarray) -> np.ndarray:
        clip = np.asarray(clip, dtype=np.float32)
        # Speech only: Silero spans of the clip, so silence and music don't shape the voiceprint.
        spans = get_speech_timestamps(clip, self.models.new_vad(), sampling_rate=SAMPLE_RATE)
        if spans:
            clip = np.concatenate([clip[int(s["start"]) : int(s["end"])] for s in spans])
        clip = clip[: 60 * SAMPLE_RATE]
        if len(clip) < SAMPLE_RATE // 2:
            raise ValueError("a reference needs at least half a second of speech")
        embedding = self.models.campplus.embed_audio(clip)
        return embedding / max(float(np.linalg.norm(embedding)), 1e-9)

    def _samples(self, audio, turns, centroid, config) -> list[dict[str, float]]:
        """The cleanest single-speaker stretches of a speaker, best first, within the sample bounds."""
        if config.max_samples <= 0:
            return []
        # The clean parts of every turn: somebody's "yeah" over a long turn spoils that moment, not the turn.
        candidates = self._sample_candidates([p for t in turns for p in t["clean_parts"]], config)
        if not candidates:
            return []
        # Rank: clean score x how typical the stretch sounds of the speaker x a little for length.
        candidates.sort(key=lambda c: (c[2], c[1] - c[0]), reverse=True)
        candidates = candidates[:24]
        ranked = []
        for start, end, score in candidates:
            similarity = 1.0
            if centroid is not None:
                clip = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
                emb = self.models.campplus.embed_audio(clip)
                similarity = float(emb @ centroid / max(float(np.linalg.norm(emb)), 1e-9))
            length_bonus = min(1.0, (end - start) / config.sample_max_sec)
            ranked.append((score * max(similarity, 0.0) * (0.85 + 0.15 * length_bonus), start, end))
        ranked.sort(reverse=True)
        return [
            {"start": round(start, 3), "end": round(end, 3), "score": round(value, 3)}
            for value, start, end in ranked[: config.max_samples]
        ]


    @staticmethod
    def _sample_candidates(parts, config) -> list[tuple[float, float, float]]:
        """The (start, end, score) parts cut into samples within the bounds."""
        candidates: list[tuple[float, float, float]] = []
        trim = config.sample_edge_trim_sec
        for start, end, score in sorted(parts):
            start, end = start + trim, end - trim
            length = end - start
            if length < config.sample_min_sec:
                continue
            if length <= config.sample_max_sec:
                candidates.append((start, end, score))
                continue
            # A long stretch gives several non-overlapping samples of the longest allowed length.
            pieces = int(length // config.sample_max_sec)
            for k in range(pieces):
                candidates.append((start + k * config.sample_max_sec, start + (k + 1) * config.sample_max_sec, score))
            rest = end - (start + pieces * config.sample_max_sec)
            if rest >= config.sample_min_sec:
                candidates.append((end - rest, end, score))
        return candidates


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_counts(config: DiarizationConfig) -> None:
    for name in ("num_speakers", "min_speakers", "max_speakers"):
        value = getattr(config, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} must be at least 1")
    if config.min_speakers and config.max_speakers and config.min_speakers > config.max_speakers:
        raise ValueError("min_speakers is above max_speakers")
    if config.sample_min_sec <= 0 or config.sample_max_sec < config.sample_min_sec:
        raise ValueError("sample_seconds must have 0 < min <= max")


def _grid_len(total_samples: int, step: float) -> int:
    return int(math.ceil(total_samples / SAMPLE_RATE / step)) + 1


def _agglomerate(embeddings: np.ndarray, config: DiarizationConfig) -> np.ndarray:
    n = len(embeddings)
    if n == 1:
        return np.zeros(1, dtype=np.int64)
    sims = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    distances = squareform(np.clip(1.0 - sims, 0.0, 2.0), checks=False)
    tree = linkage(distances, method=config.linkage_method)
    if config.num_speakers:
        labels = fcluster(tree, t=min(config.num_speakers, n), criterion="maxclust")
    else:
        labels = fcluster(tree, t=1.0 - config.threshold, criterion="distance")
        k = len(np.unique(labels))
        if config.max_speakers and k > config.max_speakers:
            labels = fcluster(tree, t=config.max_speakers, criterion="maxclust")
        elif config.min_speakers and k < config.min_speakers:
            labels = fcluster(tree, t=min(config.min_speakers, n), criterion="maxclust")
    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int64)


def _fold_small_clusters(embeddings, labels, weights, config) -> np.ndarray:
    """Clusters with under ``min_cluster_sec`` of speech join their nearest big cluster —
    unless that would leave fewer than ``min_speakers`` / ``num_speakers``."""
    floor = config.num_speakers or config.min_speakers or 1
    labels = labels.copy()
    while True:
        unique = np.unique(labels)
        if len(unique) <= floor:
            return _renumber(labels)
        mass = {c: float(weights[labels == c].sum()) for c in unique}
        small = [c for c in unique if mass[c] < config.min_cluster_sec]
        if not small:
            return _renumber(labels)
        big = [c for c in unique if c not in small]
        if not big:
            # Everything is small (a short clip): keep the biggest as the anchor.
            big = [max(unique, key=mass.__getitem__)]
            small = [c for c in small if c not in big]
            if not small:
                return _renumber(labels)
        victim = min(small, key=mass.__getitem__)
        cents = _centroids(embeddings, labels)
        order = list(np.unique(labels))
        scores = {c: float(cents[order.index(victim)] @ cents[order.index(c)]) for c in big}
        labels[labels == victim] = max(scores, key=scores.__getitem__)


def _renumber(labels: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse.astype(np.int64)


def _centroids(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = []
    for c in np.unique(labels):
        mean = embeddings[labels == c].mean(axis=0)
        out.append(mean / max(float(np.linalg.norm(mean)), 1e-9))
    return np.stack(out).astype(np.float32) if out else np.zeros((0, embeddings.shape[1]), np.float32)


def _speech_mask(spans, grid: int, step: float, pad: float) -> np.ndarray:
    mask = np.zeros(grid, dtype=bool)
    for start, end in spans:
        a = max(0, int(math.floor((start - pad) / step)))
        b = min(grid, int(math.ceil((end + pad) / step)) + 1)
        mask[a:b] = True
    return mask


def _frame_labels(activity: np.ndarray, count: np.ndarray, exclusive: bool) -> np.ndarray:
    """Per frame, which clusters speak: the ``count`` most active (one when exclusive)."""
    num, grid = activity.shape if activity.ndim == 2 else (0, len(count))
    labels = np.zeros((num, grid), dtype=bool)
    if num == 0:
        return labels
    wanted = np.minimum(count, 1 if exclusive else num)
    order = np.argsort(-activity, axis=0)
    for rank in range(min(num, 1 if exclusive else 2)):
        on = wanted > rank
        labels[order[rank, on], np.flatnonzero(on)] = True
    return labels


def _runs(active: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.pad(active.astype(np.int8), (1, 1))))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


#: A shorter clean part is no use to clone from: about two words.
MIN_CLEAN_PART_SEC = 0.5


def _parts(keep: np.ndarray, other: np.ndarray, offset: int, step: float) -> list[tuple[float, float, float]]:
    """The runs of a turn's frames kept, as (start, end, score): 1 is nobody else heard."""
    return [((offset + a) * step, (offset + b) * step, float(1.0 - other[a:b].mean())) for a, b in _runs(keep)]


def _turns(labels, other, count, num_clusters, step, config) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    gap = int(round(config.merge_gap_sec / step))
    shortest = config.min_turn_sec / step
    any_label = labels.any(axis=0) if num_clusters else np.zeros(len(count), bool)
    for cluster in range(num_clusters):
        active = labels[cluster].copy()
        # Bridge short pauses inside a speaker's turn, unless someone else speaks in them.
        for a, b in _runs(~active):
            if a > 0 and b < len(active) and b - a <= gap and not any_label[a:b].any():
                active[a:b] = True
        for a, b in _runs(active):
            if b - a < shortest:
                continue
            seg_other = other[a:b]
            overlapped = count[a:b] >= 2
            unclean = seg_other >= config.clean_other_threshold
            turns.append(
                {
                    "cluster": cluster,
                    "start": a * step,
                    "end": b * step,
                    "clean": bool(not unclean.any() and not overlapped.any()),
                    "overlap": bool(overlapped.sum() * step >= 0.1),
                    "score": float(1.0 - (seg_other.max() if len(seg_other) else 0.0)),
                    "clean_parts": _parts(
                        ~overlapped & (seg_other < config.clean_part_threshold), seg_other, a, step
                    ),
                }
            )
    return turns


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


_MODELS: dict[str, Models] = {}


def diarize_file(
    path: str | Path,
    onnx_dir: str | Path = "data/checkpoints/official/onnx",
    preset: str = "balanced",
    providers: Sequence[str] | None = ("CPUExecutionProvider",),
    threads: int | None = None,
    references: Sequence[tuple[str, str | Path]] = (),
    **overrides: Any,
) -> DiarizationResult:
    key = f"{onnx_dir}|{providers}|{threads}"
    if key not in _MODELS:
        _MODELS[key] = Models(onnx_dir, providers, threads)
    refs = [Reference(name, decode_audio(ref)) for name, ref in references]
    return Diarizer(_MODELS[key]).run(decode_audio(path), config_for(preset, **overrides), refs)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Diarize a recording (coverage mode).")
    parser.add_argument("audio")
    parser.add_argument("--onnx-dir", default="data/checkpoints/official/onnx")
    parser.add_argument("--preset", default="balanced", choices=sorted(PRESETS))
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--overlap", action="store_true", help="label overlapped speech too (not exclusive)")
    parser.add_argument("--reference", action="append", default=[], help="name=path")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    refs = [tuple(item.split("=", 1)) for item in args.reference]
    result = diarize_file(
        args.audio,
        args.onnx_dir,
        args.preset,
        providers=None if args.gpu else ("CPUExecutionProvider",),
        threads=args.threads,
        references=refs,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        exclusive=not args.overlap,
    )
    print(json.dumps({**result.to_dict(), "timings": result.timings}, indent=1))


if __name__ == "__main__":
    main()
