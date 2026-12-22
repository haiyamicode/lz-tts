"""ONNX inference engine for the production cleandet pipeline.

Torch-free drop-in replacements for the three model surfaces the pipeline
calls:
  - OnnxSileroVad          ~ silero_vad.load_silero_vad()
  - OnnxSegmentationModel  ~ pyannote Model (cleandet_segmentation_v3)
  - OnnxCampPlus           ~ funasr AutoModel (CAMP++ speaker embeddings)

Frame geometry and model metadata come from onnx-manifest.json (written by
scripts/export_onnx.py), which also carries the export-time parity errors.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

_ort = None


def _get_ort():
    """Lazy onnxruntime import: torch mode never pays for it."""
    global _ort
    if _ort is None:
        import onnxruntime as ort

        _ort = ort
    return _ort


_shrink_options = None
_intra_op_threads: int | None = None


def set_intra_op_threads(threads: int | None) -> None:
    """Caps the threads each later-created segmentation / CAMP++ session uses (None: ORT's default,
    every core). A worker beside other models wants a few, not all."""
    global _intra_op_threads
    _intra_op_threads = threads


def _session_options():
    opts = _get_ort().SessionOptions()
    if _intra_op_threads:
        opts.intra_op_num_threads = _intra_op_threads
        opts.inter_op_num_threads = 1
    return opts


def _run_options(session):
    """The arena-shrink RunOptions on a CUDA session; none on a CPU one (ORT rejects them there)."""
    if "CUDAExecutionProvider" in session.get_providers():
        return _shrink_run_options()
    return None


def _shrink_run_options():
    """RunOptions that hand the CUDA arena's unused chunks back after the run.

    ORT's arena only ever grows: variable-length batches (20-min uploads, CAMP++
    batches padded to the longest clip) leave it at its peak — 15 GB observed on
    a shared 24 GB GPU — long after the service went idle.
    """
    global _shrink_options
    if _shrink_options is None:
        _shrink_options = _get_ort().RunOptions()
        _shrink_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    return _shrink_options


_EPS = np.float32(np.finfo(np.float32).eps)


class _NpArray(np.ndarray):
    """ndarray with a .cpu() so the pipeline's model-call line stays uniform."""

    def cpu(self) -> np.ndarray:
        return self


def _as_np_array(array: np.ndarray) -> _NpArray:
    return np.ascontiguousarray(array).view(_NpArray)


# ---------------------------------------------------------------------------
# Kaldi fbank (numpy port of torchaudio.compliance.kaldi.fbank, the exact
# frontend funasr's CAMP++ uses: Kaldi.fbank(wav, num_mel_bins=80) with all
# defaults — dither=0, 25 ms frames, 10 ms shift, povey window, pre-emphasis
# 0.97, power spectrum, 80 mel bins, log). Verified vs torchaudio < 1e-4.
# ---------------------------------------------------------------------------


def _mel_scale(freq: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log(np.asarray(1.0 + np.asarray(freq, dtype=np.float64) / 700.0))


def _mel_banks(num_bins: int, window_length_padded: int, sample_freq: float) -> np.ndarray:
    num_fft_bins = window_length_padded // 2
    nyquist = 0.5 * sample_freq
    low_freq, high_freq = 20.0, nyquist
    fft_bin_width = sample_freq / window_length_padded
    mel_low_freq = float(_mel_scale(np.array(low_freq)))
    mel_high_freq = float(_mel_scale(np.array(high_freq)))
    mel_freq_delta = (mel_high_freq - mel_low_freq) / (num_bins + 1)

    bin_index = np.arange(num_bins, dtype=np.float64)[:, None]
    left_mel = mel_low_freq + bin_index * mel_freq_delta
    center_mel = mel_low_freq + (bin_index + 1.0) * mel_freq_delta
    right_mel = mel_low_freq + (bin_index + 2.0) * mel_freq_delta

    fft_mel = _mel_scale(fft_bin_width * np.arange(num_fft_bins, dtype=np.float64))[None, :]
    up_slope = (fft_mel - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - fft_mel) / (right_mel - center_mel)
    bins = np.maximum(np.zeros(1, dtype=np.float64), np.minimum(up_slope, down_slope))
    return bins.astype(np.float32)


def _povey_window(window_size: int) -> np.ndarray:
    n = np.arange(window_size, dtype=np.float64)
    return np.array(
        (0.5 - 0.5 * np.cos(2.0 * np.pi * n / (window_size - 1))) ** 0.85,
        dtype=np.float32,
    )


_POVEY_CACHE: dict[int, np.ndarray] = {}
_MEL_CACHE: dict[tuple[int, int], np.ndarray] = {}


def kaldi_fbank(
    waveform: np.ndarray, sample_rate: float = 16000.0, num_mel_bins: int = 80
) -> np.ndarray:
    """80-bin kaldi fbank for a 1-D float32 waveform. Returns (frames, 80)."""
    waveform = np.asarray(waveform, dtype=np.float32)
    window_shift = int(round(0.010 * sample_rate))
    window_size = int(round(0.025 * sample_rate))
    padded_window_size = 1
    while padded_window_size < window_size:
        padded_window_size *= 2

    if len(waveform) < window_size:
        raise ValueError("waveform shorter than one frame length")

    frame_starts = np.arange(0, len(waveform) - window_size + 1, window_shift)
    frames = np.stack(
        [waveform[start : start + window_size] for start in frame_starts]
    ).astype(np.float32)

    frames -= frames.mean(axis=1, keepdims=True)
    shifted = np.empty_like(frames)
    shifted[:, 0] = frames[:, 0]
    shifted[:, 1:] = frames[:, :-1]
    frames = frames - 0.97 * shifted

    if window_size not in _POVEY_CACHE:
        _POVEY_CACHE[window_size] = _povey_window(window_size)
    frames = frames * _POVEY_CACHE[window_size]

    if padded_window_size != window_size:
        frames = np.pad(frames, ((0, 0), (0, padded_window_size - window_size)))

    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2

    cache_key = (padded_window_size, num_mel_bins)
    if cache_key not in _MEL_CACHE:
        bins = _mel_banks(num_mel_bins, padded_window_size, sample_rate)
        bins = np.pad(bins, ((0, 0), (0, 1)))
        _MEL_CACHE[cache_key] = bins
    mel_energies = spectrum @ _MEL_CACHE[cache_key].T
    mel_energies = np.log(np.maximum(mel_energies, _EPS))
    return mel_energies.astype(np.float32)


# ---------------------------------------------------------------------------
# Powerset decoding (numpy port of pyannote Powerset.to_multilabel)
# ---------------------------------------------------------------------------


class NumpyPowerset:
    """Same mapping / to_multilabel semantics as pyannote.audio.utils.powerset."""

    def __init__(self, num_classes: int, max_set_size: int) -> None:
        self.num_classes = num_classes
        self.max_set_size = max_set_size
        rows: list[list[int]] = []
        for set_size in range(0, max_set_size + 1):
            for current_set in itertools.combinations(range(num_classes), set_size):
                row = [0] * num_classes
                for member in current_set:
                    row[member] = 1
                rows.append(row)
        self.mapping = np.asarray(rows, dtype=np.float32)

    @property
    def num_powerset_classes(self) -> int:
        return int(self.mapping.shape[0])

    def to_multilabel(self, powerset: np.ndarray, soft: bool = False) -> np.ndarray:
        powerset = np.asarray(powerset, dtype=np.float32)
        if soft:
            powerset_probs = np.exp(powerset)
        else:
            one_hot = np.zeros_like(powerset)
            index = np.argmax(powerset, axis=-1)
            one_hot[np.arange(index.shape[0])[:, None], np.arange(index.shape[1])[None, :], index] = 1.0
            powerset_probs = one_hot
        return np.matmul(powerset_probs, self.mapping)


# ---------------------------------------------------------------------------
# Silero VAD
# ---------------------------------------------------------------------------


class OnnxSileroVad:
    """onnxruntime silero_vad.onnx with the pip package's context semantics."""

    def __init__(self, model_path: str | Path) -> None:
        ort = _get_ort()
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), providers=_gpu_providers(), sess_options=opts
        )
        self._context_size = 64
        self.reset_states()

    def reset_states(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 0), dtype=np.float32)

    def __call__(self, chunk: np.ndarray, sampling_rate: int = 16000) -> np.float32:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        if chunk.shape[1] != 512:
            raise ValueError(f"silero vad expects 512-sample chunks, got {chunk.shape[1]}")
        if self._context.shape[1] == 0:
            self._context = np.zeros((1, self._context_size), dtype=np.float32)
        x = np.concatenate([self._context, chunk], axis=1)
        outputs = self._session.run(
            None,
            {
                "input": x,
                "state": self._state,
                "sr": np.array(sampling_rate, dtype=np.int64),
            },
        )
        out, self._state = outputs[0], outputs[1]
        self._context = x[..., -self._context_size :]
        return np.float32(float(out.reshape(-1)[0]))


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


class _Specifications:
    def __init__(self, meta: dict) -> None:
        self.duration = float(meta["window_samples"]) / float(meta["sample_rate"])
        self.classes = list(range(int(meta["classes"])))
        self.max_speakers_per_frame = int(meta["max_speakers_per_frame"])
        self.powerset_max_classes = self.max_speakers_per_frame

    @property
    def max_speakers_per_chunk(self) -> int:
        return len(self.classes)


class _ReceptiveField:
    def __init__(self, step_sec: float, centers: np.ndarray) -> None:
        self.step = step_sec
        self._centers = centers

    def __len__(self) -> int:
        return int(len(self._centers))

    def __getitem__(self, index: int):
        class _Slice:
            def __init__(self, middle: float) -> None:
                self.middle = middle

        return _Slice(float(self._centers[index]))


class OnnxSegmentationModel:
    """pyannote-Model-shaped wrapper over cleandet_segmentation_v3.onnx.

    __call__ accepts a (batch, samples) float32 numpy array and returns an
    array with .cpu() yielding (batch, frames, powerset_classes) log-probs.
    """

    def __init__(self, model_path: str | Path, manifest: dict) -> None:
        meta = manifest["segmentation"]
        ort = _get_ort()
        self._session = ort.InferenceSession(
            str(model_path), providers=_gpu_providers(), sess_options=_session_options()
        )
        self.hparams = _Hparams(int(meta["sample_rate"]))
        self.specifications = _Specifications(meta)
        self._window_samples = int(meta["window_samples"])
        self._num_frames = int(meta["num_frames"])
        self._frame_step_sec = float(meta["frame_step_sec"])
        self._frame_centers = np.asarray(meta["frame_centers"], dtype=np.float64)
        self.receptive_field = _ReceptiveField(self._frame_step_sec, self._frame_centers)
        self.parity_max_error = float(meta.get("parity_max_error", 0.0))

    def num_frames(self, num_samples: int) -> int:
        if num_samples < self._window_samples:
            return 0
        return self._num_frames

    def __call__(self, batch: np.ndarray) -> _NpArray:
        batch = np.asarray(batch, dtype=np.float32)
        if batch.ndim == 1:
            batch = batch[None, :]
        if batch.shape[-1] != self._window_samples:
            raise ValueError(
                f"segmentation window must be {self._window_samples} samples, got {batch.shape[-1]}"
            )
        out = self._session.run(None, {"waveform": batch[:, None, :]}, _run_options(self._session))[0]
        return _as_np_array(out)


class TorchSegmentationModel:
    """Same call shape as OnnxSegmentationModel, delegating to the pyannote model."""

    def __init__(self, model, device) -> None:
        import torch

        self._model = model
        self._device = device
        self._torch = torch
        self.hparams = model.hparams
        self.specifications = model.specifications
        self.receptive_field = model.receptive_field
        self._window_samples = round(float(model.specifications.duration) * int(model.hparams.sample_rate))
        self._num_frames = int(model.num_frames(self._window_samples))

    def num_frames(self, num_samples: int) -> int:
        if num_samples < self._window_samples:
            return 0
        return self._num_frames

    def __call__(self, batch: np.ndarray):
        batch = np.asarray(batch, dtype=np.float32)
        if batch.ndim == 1:
            batch = batch[None, :]
        tensor = self._torch.from_numpy(batch).float().unsqueeze(1).to(self._device)
        with self._torch.inference_mode():
            return self._model(tensor)


class _Hparams:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate


# ---------------------------------------------------------------------------
# CAMP++
# ---------------------------------------------------------------------------


class OnnxCampPlus:
    """funasr-CAMP++-shaped wrapper over campplus_sv.onnx (fbank in, 192 out)."""

    def __init__(self, model_path: str | Path, manifest: dict) -> None:
        meta = manifest["campplus"]
        ort = _get_ort()
        self._session = ort.InferenceSession(
            str(model_path), providers=_gpu_providers(), sess_options=_session_options()
        )
        self.embedding_dim = int(meta["embedding_dim"])
        self.feature_dim = int(meta["feature_dim"])
        self.parity_max_error = float(meta.get("parity_max_error", 0.0))

    def embed_fbank(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(f"expected (T, {self.feature_dim}) fbank, got {features.shape}")
        out = self._session.run(None, {"features": features[None, :, :]})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)[: self.embedding_dim]

    def embed_audio(self, audio: np.ndarray) -> np.ndarray:
        """Funasr frontend: kaldi fbank (80) + per-feature mean subtraction."""
        features = kaldi_fbank(np.asarray(audio, dtype=np.float32), SAMPLE_RATE, self.feature_dim)
        features = features - features.mean(axis=0, keepdims=True)
        return self.embed_fbank(features)

    def embed_fbank_batch(self, features_list: list[np.ndarray]) -> np.ndarray:
        """One GPU call for a whole batch of (T_i, 80) features (zero-padded)."""
        max_frames = max(len(features) for features in features_list)
        batch = np.zeros((len(features_list), max_frames, self.feature_dim), dtype=np.float32)
        for index, features in enumerate(features_list):
            batch[index, : len(features)] = features
        out = self._session.run(None, {"features": batch}, _run_options(self._session))[0]
        return np.asarray(out, dtype=np.float32).reshape(-1, self.embedding_dim)

    def embed_audio_batch(self, audios: list[np.ndarray]) -> np.ndarray:
        features_list = []
        for audio in audios:
            features = kaldi_fbank(
                np.asarray(audio, dtype=np.float32), SAMPLE_RATE, self.feature_dim
            )
            features_list.append(features - features.mean(axis=0, keepdims=True))
        return self.embed_fbank_batch(features_list)


def _gpu_providers() -> list[str | tuple[str, dict]]:
    available = _get_ort().get_available_providers()
    if "CUDAExecutionProvider" in available:
        # grow by what a run needs, not to the next power of two
        return [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_onnx_manifest(onnx_dir: str | Path) -> dict:
    path = Path(onnx_dir) / "onnx-manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing ONNX manifest: {path}")
    return json.loads(path.read_text())
