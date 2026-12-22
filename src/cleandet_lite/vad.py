from __future__ import annotations

from collections.abc import Callable
import math
import warnings

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# The score hysteresis and padding semantics follow silero-vad 6.2.1.
# Copyright (c) 2020-present Silero Team, licensed under the MIT License.
def _speech_spans_from_probabilities(
    speech_probs: list[float],
    *,
    window_size_samples: int,
    audio_length_samples: int,
    threshold: float,
    neg_threshold: float,
    min_speech_samples: float,
    min_silence_samples: float,
    range_start: int = 0,
    range_end: int | None = None,
) -> list[tuple[int, int]]:
    """Convert cached Silero frame scores into unpadded speech spans."""
    end_limit = audio_length_samples if range_end is None else range_end
    first_frame = max(0, range_start // window_size_samples)
    final_frame = min(len(speech_probs), math.ceil(end_limit / window_size_samples))
    spans: list[tuple[int, int]] = []
    triggered = False
    speech_start = 0
    possible_end: int | None = None

    for frame_index in range(first_frame, final_frame):
        current_sample = frame_index * window_size_samples
        speech_prob = speech_probs[frame_index]

        if speech_prob >= threshold:
            possible_end = None
            if not triggered:
                triggered = True
                speech_start = max(range_start, current_sample)
            continue

        if speech_prob >= neg_threshold or not triggered:
            continue

        if possible_end is None:
            possible_end = current_sample
        waive_confirmation = min_silence_samples <= window_size_samples
        if (
            not waive_confirmation
            and current_sample - possible_end < min_silence_samples
        ):
            continue

        if possible_end - speech_start > min_speech_samples:
            spans.append((speech_start, possible_end))
        triggered = False
        possible_end = None

    if triggered and end_limit - speech_start > min_speech_samples:
        spans.append((speech_start, end_limit))
    return spans


def _next_lower_silence_samples(
    current_silence_samples: float,
    window_size_samples: int,
) -> int | None:
    """Return the next lower silence threshold representable by Silero frames."""
    if current_silence_samples <= window_size_samples:
        return None
    return max(
        window_size_samples,
        math.floor((current_silence_samples - 1) / window_size_samples)
        * window_size_samples,
    )


def _progressively_split_long_spans(
    spans: list[tuple[int, int]],
    speech_probs: list[float],
    *,
    window_size_samples: int,
    audio_length_samples: int,
    threshold: float,
    neg_threshold: float,
    min_speech_samples: float,
    initial_min_silence_samples: float,
    max_span_samples: int,
) -> list[tuple[int, int]]:
    if initial_min_silence_samples < window_size_samples:
        raise ValueError(
            "initial minimum silence cannot be shorter than one Silero frame"
        )

    current_spans = spans
    current_silence_samples = initial_min_silence_samples
    while any(
        end - start > max_span_samples for start, end in current_spans
    ):
        next_silence_samples = _next_lower_silence_samples(
            current_silence_samples,
            window_size_samples,
        )
        if next_silence_samples is None:
            break
        next_spans: list[tuple[int, int]] = []
        for span in current_spans:
            if span[1] - span[0] <= max_span_samples:
                next_spans.append(span)
                continue
            split_spans = _speech_spans_from_probabilities(
                speech_probs,
                window_size_samples=window_size_samples,
                audio_length_samples=audio_length_samples,
                threshold=threshold,
                neg_threshold=neg_threshold,
                min_speech_samples=min_speech_samples,
                min_silence_samples=next_silence_samples,
                range_start=span[0],
                range_end=span[1],
            )
            if not split_spans:
                raise RuntimeError(
                    "progressive VAD splitting unexpectedly removed an existing speech span"
                )
            next_spans.extend(split_spans)
        current_spans = next_spans
        current_silence_samples = next_silence_samples
    return current_spans


def _pad_speech_spans(
    spans: list[tuple[int, int]],
    *,
    speech_pad_samples: int,
    audio_length_samples: int,
) -> list[dict[str, int]]:
    speeches = [{"start": start, "end": end} for start, end in spans]
    for index, speech in enumerate(speeches):
        if index == 0:
            speech["start"] = max(0, speech["start"] - speech_pad_samples)
        if index != len(speeches) - 1:
            silence_duration = speeches[index + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += silence_duration // 2
                speeches[index + 1]["start"] = max(
                    0, speeches[index + 1]["start"] - silence_duration // 2
                )
            else:
                speech["end"] = min(
                    audio_length_samples, speech["end"] + speech_pad_samples
                )
                speeches[index + 1]["start"] = max(
                    0, speeches[index + 1]["start"] - speech_pad_samples
                )
        else:
            speech["end"] = min(
                audio_length_samples, speech["end"] + speech_pad_samples
            )
    return speeches


def _no_grad(fn):
    if _HAS_TORCH:
        return torch.no_grad()(fn)
    return fn


@_no_grad
def get_speech_timestamps(
    audio: np.ndarray,
    model: object,
    threshold: float = 0.5,
    sampling_rate: int = 16000,
    min_speech_duration_ms: int = 250,
    max_speech_duration_s: float = float("inf"),
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
    return_seconds: bool = False,
    time_resolution: int = 1,
    visualize_probs: bool = False,
    progress_tracking_callback: Callable[[float], None] | None = None,
    neg_threshold: float | None = None,
    window_size_samples: int = 512,
) -> list[dict[str, int | float]]:
    """Score audio with Silero and progressively split overlong speech spans.

    Works with both the torch silero model and onnx_backend.OnnxSileroVad:
    the model receives numpy chunks and must return an object with .item().
    """
    if _HAS_TORCH and torch.is_tensor(audio):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        while audio.ndim > 1 and audio.shape[0] == 1:
            audio = audio[0]
        if audio.ndim > 1:
            raise ValueError(
                "More than one dimension in audio. Are you processing stereo audio?"
            )

    if sampling_rate > 16000 and sampling_rate % 16000 == 0:
        step = sampling_rate // 16000
        sampling_rate = 16000
        audio = audio[::step]
        warnings.warn(
            "Sampling rate is a multiple of 16000; resampling by decimation.",
            stacklevel=2,
        )
    else:
        step = 1

    if sampling_rate not in (8000, 16000):
        raise ValueError(
            "Silero VAD supports 8000 and 16000 Hz, or integer multiples of 16000 Hz"
        )
    if min_silence_duration_ms < 0:
        raise ValueError("min_silence_duration_ms cannot be negative")
    if max_speech_duration_s <= 0:
        raise ValueError("max_speech_duration_s must be positive")

    # Silero's recurrent model consumes fixed 32 ms frames.
    window_size_samples = 512 if sampling_rate == 16000 else 256
    model.reset_states()  # type: ignore[attr-defined]
    audio_length_samples = len(audio)
    speech_probs: list[float] = []
    for current_start_sample in range(
        0, audio_length_samples, window_size_samples
    ):
        chunk = audio[
            current_start_sample : current_start_sample + window_size_samples
        ]
        if len(chunk) < window_size_samples:
            chunk = np.pad(chunk, (0, window_size_samples - len(chunk)))
        if _HAS_TORCH and isinstance(model, torch.nn.Module):
            chunk = torch.from_numpy(chunk)
        speech_prob = model(chunk, sampling_rate).item()  # type: ignore[union-attr]
        speech_probs.append(float(speech_prob))
        if progress_tracking_callback is not None:
            progress = min(
                current_start_sample + window_size_samples,
                audio_length_samples,
            )
            progress_tracking_callback(progress / audio_length_samples * 100)

    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
    speech_pad_samples = int(round(sampling_rate * speech_pad_ms / 1000))
    spans = _speech_spans_from_probabilities(
        speech_probs,
        window_size_samples=window_size_samples,
        audio_length_samples=audio_length_samples,
        threshold=threshold,
        neg_threshold=neg_threshold,
        min_speech_samples=min_speech_samples,
        min_silence_samples=sampling_rate * min_silence_duration_ms / 1000,
    )

    if math.isfinite(max_speech_duration_s):
        max_speech_samples = int(round(sampling_rate * max_speech_duration_s))
        max_unpadded_samples = max_speech_samples - 2 * speech_pad_samples
        if max_unpadded_samples <= 0:
            raise ValueError(
                "max_speech_duration_s must exceed twice speech_pad_ms"
            )
        spans = _progressively_split_long_spans(
            spans,
            speech_probs,
            window_size_samples=window_size_samples,
            audio_length_samples=audio_length_samples,
            threshold=threshold,
            neg_threshold=neg_threshold,
            min_speech_samples=min_speech_samples,
            initial_min_silence_samples=(
                sampling_rate * min_silence_duration_ms / 1000
            ),
            max_span_samples=max_unpadded_samples,
        )

    speeches = _pad_speech_spans(
        spans,
        speech_pad_samples=speech_pad_samples,
        audio_length_samples=audio_length_samples,
    )
    if return_seconds:
        audio_length_seconds = audio_length_samples / sampling_rate
        for speech in speeches:
            speech["start"] = max(
                round(speech["start"] / sampling_rate, time_resolution), 0
            )
            speech["end"] = min(
                round(speech["end"] / sampling_rate, time_resolution),
                audio_length_seconds,
            )
    elif step > 1:
        for speech in speeches:
            speech["start"] *= step
            speech["end"] *= step

    if visualize_probs:
        from silero_vad.utils_vad import make_visualization

        make_visualization(speech_probs, window_size_samples / sampling_rate)
    return speeches
