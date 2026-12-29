"""The clean voice a lipsync render hears (``lipsync``).

Room tone and noise in a job's audio make H3 invent things - overlay graphics,
punch-ins, flares - and blur the pauses the pins are placed in. So the render,
the transcription and the pin placement get the denoised voice:

1. the audio goes to 16 kHz mono;
2. ZipEnhancer (ModelScope ``iic/speech_zipenhancer_ans_multiloss_16k_base``;
   the network vendored in :mod:`h3.zipenhancer`) removes the noise, in the 2 s
   windows (1.5 s stride, each window's outer 0.25 s dropped) of ModelScope's own
   pipeline, batched on the GPU;
3. the result is set to the input's speech level, its peak kept under full scale;
4. where ZipEnhancer removed the voice itself - a sung held note, a shout: it
   takes a steady pitch for noise - the input is put back (:func:`keep_voiced`),
   so the render does not hear silence and shut the mouth on it (T-154).
   Noise, a backing track and other voices under the speech stay removed.

No music separation (Demucs was dropped): a song's backing track reaches the
render as it is. The caller's audio is still what the job delivers. ZipEnhancer
is ``data/lipsync/speech-cleanup/zipenhancer`` (``SPEECH_CLEANUP_ZIPENHANCER_*``
in :mod:`h3.compat`), loaded once and kept on the GPU.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any

import cancel

from .compat import log_event

SAMPLE_RATE = 16000
#: ZipEnhancer's STFT and its pipeline's windows, samples at 16 kHz.
N_FFT, HOP, WIN = 400, 100, 400
COMPRESS = 0.3
WINDOW, STRIDE = 2 * SAMPLE_RATE, int(2 * SAMPLE_RATE * 0.75)
#: Inputs up to this long are enhanced in one pass. Longer ones go one window per pass: a pass needs about
#: 1.2 GB per 2 s of audio (ModelScope's 6 s whole pass 6.3 GB, 16 windows 18.7 GB) and batching is no faster.
WHOLE_MAX = WINDOW
#: Speech level: the 90th percentile of 10 ms RMS, in dB.
LEVEL_HOP = SAMPLE_RATE // 100
PEAK = 0.98

_LOCK = threading.Lock()
_ZIPENHANCER: Any = None


def _zipenhancer():
    """ZipEnhancer, loaded once and kept on the GPU (about 8 MB of weights)."""
    global _ZIPENHANCER
    if _ZIPENHANCER is None:
        import torch

        from .compat import SPEECH_CLEANUP_ZIPENHANCER_CONFIG_PATH, SPEECH_CLEANUP_ZIPENHANCER_PATH, project_path
        from .zipenhancer.model import AttrDict, ZipEnhancer

        weights, config_path = project_path(SPEECH_CLEANUP_ZIPENHANCER_PATH), project_path(SPEECH_CLEANUP_ZIPENHANCER_CONFIG_PATH)
        missing = [str(path) for path in (weights, config_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"ZipEnhancer is missing (expected {', '.join(missing)})")
        config = json.loads(config_path.read_text())["model"]
        model = ZipEnhancer(AttrDict({key: config[key] for key in (
            "num_tsconformers", "dense_channel", "former_conf", "batch_first", "model_num_spks")}))
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["generator"])
        _ZIPENHANCER = model.eval().to(_device())
    return _ZIPENHANCER


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _decode(path: Path, *, rate: int, channels: int):
    import numpy as np

    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(pcm, dtype=np.float32).reshape(-1, channels).T.copy()


def _enhance_windows(windows, model, device: str):
    """ZipEnhancer on equal-length windows ``[N, L]``, as ModelScope's model wraps
    it: each window at unit RMS in, the compressed magnitude and the phase of its
    STFT through the network, back out at its own level (a silent window stays
    silent)."""
    import torch

    x = windows.to(device)
    energy = (x ** 2).sum(dim=1, keepdim=True)
    norm = torch.sqrt(x.shape[1] / energy.clamp_min(1e-20)) * (energy > 0)
    hann = torch.hann_window(WIN, device=device)
    spec = torch.stft(x * norm, N_FFT, hop_length=HOP, win_length=WIN, window=hann, center=True,
                      pad_mode="reflect", normalized=False, return_complex=True)
    magnitude = torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-9) ** COMPRESS
    phase = torch.atan2(spec.imag, spec.real + 1e-5)
    amplitude, phase = model(magnitude, phase)[:2]
    amplitude = amplitude ** (1.0 / COMPRESS)
    wav = torch.istft(torch.complex(amplitude * torch.cos(phase), amplitude * torch.sin(phase)), N_FFT,
                      hop_length=HOP, win_length=WIN, window=hann, center=True, length=x.shape[1])
    return (wav / norm.clamp_min(1e-20) * (energy > 0)).cpu()


def enhance(samples, model):
    """ZipEnhancer over 16 kHz mono ``samples``: in one pass up to ``WHOLE_MAX``,
    else in ``WINDOW``-long windows every ``STRIDE``, each keeping its middle (the
    first from the start, the last to the end)."""
    import numpy as np
    import torch

    samples = np.asarray(samples, dtype=np.float32)
    length = len(samples)
    if length <= WHOLE_MAX:
        span, steps = max(length, WINDOW), 0
    else:
        span, steps = WINDOW, -(-(length - WINDOW) // STRIDE)
    padded = torch.from_numpy(np.concatenate([samples, np.zeros(span + steps * STRIDE - length, dtype=np.float32)]))
    windows = torch.stack([padded[step * STRIDE:step * STRIDE + span] for step in range(steps + 1)])
    device = _device()
    try:
        with torch.no_grad():
            parts = []
            for i in range(len(windows)):
                cancel.check()
                parts.append(_enhance_windows(windows[i:i + 1], model, device))
            enhanced = torch.cat(parts)
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()  # the activations; the weights stay
    if steps == 0:
        return enhanced[0, :length].numpy()
    out = torch.zeros(len(padded))
    give_up = (WINDOW - STRIDE) // 2
    for step in range(steps + 1):
        keep_from = 0 if step == 0 else give_up
        keep_to = WINDOW if step == steps else WINDOW - give_up
        out[step * STRIDE + keep_from:step * STRIDE + keep_to] = enhanced[step, keep_from:keep_to]
    return out[:length].numpy()


def speech_level(samples) -> float:
    """The 90th percentile of 10 ms RMS, dB."""
    import numpy as np

    windows = len(samples) // LEVEL_HOP
    if windows == 0:
        return -240.0
    frames = np.asarray(samples[: windows * LEVEL_HOP], dtype=np.float64).reshape(windows, LEVEL_HOP)
    return float(np.percentile(20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12), 90))


def matched_level(samples, reference):
    """``samples`` at ``reference``'s speech level, the peak kept under ``PEAK``."""
    import numpy as np

    out = np.asarray(samples, dtype=np.float32) * np.float32(10 ** ((speech_level(reference) - speech_level(samples)) / 20))
    peak = float(np.abs(out).max()) if len(out) else 0.0
    return out * np.float32(PEAK / peak) if peak > PEAK else out


def write_wav(path: Path, samples) -> Path:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return path


def clean_voice(audio_path: Path, output_path: Path, *, job_id: str = "",
                report: dict[str, Any] | None = None) -> Path:
    """The job's voice, denoised, as a 16 kHz mono wav at ``output_path``: ZipEnhancer's, with the input
    kept where it removed the voice itself (:func:`keep_voiced`; ``report`` gets what was kept)."""
    from .minimax_h3_runtime import make_room_beside_h3

    with _LOCK:
        began = time.perf_counter()
        samples = _decode(audio_path, rate=SAMPLE_RATE, channels=1)[0]
        make_room_beside_h3()
        voice = matched_level(enhance(samples, _zipenhancer()), samples)
    guard: dict[str, Any] = {}
    voice = keep_voiced(samples, voice, report=guard)
    if report is not None:
        report.update(guard)
    write_wav(output_path, voice)
    log_event("voice_cleaned", job_id=job_id, audio_seconds=round(len(voice) / SAMPLE_RATE, 3),
              zipenhancer_seconds=round(time.perf_counter() - began, 3), **guard)
    return output_path


# ---------------------------------------------------------------------------
# voiced-audio guard
# ---------------------------------------------------------------------------

#: ZipEnhancer treats a steady pitched sound as noise: on prod job a2ZQbndxtFy31TpaYZhjwP it took a sung
#: held note from -15 to -75 dB and most of a shout after it, so the render heard silence and shut the
#: mouth on the note (T-154). The guard puts the input back where the cleaner removed the voice itself: a
#: voiced stretch it took ``GUARD_ATTENUATED_DB`` or more from that is as loud as the clip's speech (the
#: cleaned voice's level), with an unbroken pitch. Noise is not voiced; a backing track or a voice in the
#: background sits under the speech, so they stay removed. (A stretch is not started from kept speech
#: running on into removed audio: on speech over music that put the music back in the pauses, at the
#: speaker's pitch by chance.) Analysis runs on 10 ms hops of the 16 kHz voice.
GUARD_HOP = 160
GUARD_WINDOW = 640
GUARD_F0_RANGE = (70.0, 1000.0)
#: Periodicity (normalized autocorrelation at the pitch lag) of a voiced hop.
GUARD_VOICED = 0.5
#: A voiced hop the cleaner took this much from is restored, when it is part of a restored stretch.
GUARD_ATTENUATED_DB = 15.0
#: Pitch step allowed between voiced hops of one stretch (an octave slip of the estimate forgiven).
GUARD_SEMITONES = 2.0
#: A stretch starts on a voiced hop the cleaner took that is at least the clip's speech level (the cleaned
#: voice's 90th percentile hop) and walks on, both ways, over hops from GUARD_BELOW_DB under that level to
#: GUARD_ABOVE_DB over it; a stretch shorter than GUARD_LONG_HOPS keeps only its hops within
#: GUARD_SPEECH_BELOW_DB of the level.
GUARD_BELOW_DB = 8.0
GUARD_ABOVE_DB = 12.0
GUARD_SPEECH_BELOW_DB = 6.0
GUARD_LONG_HOPS = 30
#: Unvoiced hops (consonants) a stretch carries across; they are not restored for it.
GUARD_GAP_HOPS = 10
#: Fewest restored hops in a stretch; holes of at most GUARD_HOLE_HOPS inside restored audio are filled.
GUARD_MIN_HOPS = 10
GUARD_HOLE_HOPS = 6
#: A restored stretch also takes the input's rise and fade on either side of it (the note decaying), at most
#: GUARD_TAIL_HOPS, while the input stays within GUARD_TAIL_BELOW_DB of the clip's speech level and the
#: cleaner took that hop.
GUARD_TAIL_BELOW_DB = 20.0
GUARD_TAIL_HOPS = 25
#: Longest stretch restored from one start.
GUARD_MAX_SECONDS = 4.0
#: Crossfade into and out of restored audio, samples.
GUARD_FADE = 160


def _hop_db(samples):
    import numpy as np

    hops = len(samples) // GUARD_HOP
    frames = np.asarray(samples[: hops * GUARD_HOP], dtype=np.float64).reshape(hops, GUARD_HOP)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)


def hop_pitch(samples):
    """``(periodicity 0..1, f0 Hz)`` per 10 ms hop, from the normalized autocorrelation of a 40 ms
    window: the shortest lag at a local peak within 10% of the best, so the period and not a multiple."""
    import numpy as np

    samples = np.asarray(samples, dtype=np.float64)
    hops = len(samples) // GUARD_HOP
    if hops == 0:
        return np.zeros(0), np.zeros(0)
    padded = np.concatenate([samples, np.zeros(GUARD_WINDOW)])
    frames = padded[np.arange(hops)[:, None] * GUARD_HOP + np.arange(GUARD_WINDOW)[None, :]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(frames, 2 * GUARD_WINDOW, axis=1)
    corr = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :GUARD_WINDOW]
    lo, hi = int(SAMPLE_RATE / GUARD_F0_RANGE[1]), int(SAMPLE_RATE / GUARD_F0_RANGE[0])
    lags = np.arange(lo, hi + 1)
    norm = corr[:, lo:hi + 1] / (corr[:, :1] + 1e-12) * (GUARD_WINDOW / (GUARD_WINDOW - lags))[None, :]
    best = norm.max(axis=1)
    peak = np.zeros_like(norm, dtype=bool)
    peak[:, 1:-1] = (norm[:, 1:-1] >= norm[:, :-2]) & (norm[:, 1:-1] >= norm[:, 2:])
    near = peak & (norm >= 0.9 * best[:, None])
    pick = np.where(near.any(axis=1), near.argmax(axis=1), norm.argmax(axis=1))
    return np.clip(norm[np.arange(hops), pick], 0.0, 1.0), SAMPLE_RATE / lags[pick]


def _semitones(a: float, b: float) -> float:
    import math

    return min(abs(12 * math.log2(a * k / b)) for k in (0.5, 1.0, 2.0))


def voiced_restore_mask(samples, voice):
    """Per 10 ms hop, True where the guard takes the input ``samples`` instead of the cleaned ``voice``
    (both 16 kHz, ``voice`` at the input's speech level). See ``GUARD_ATTENUATED_DB``."""
    import numpy as np

    x_db, y_db = _hop_db(samples), _hop_db(voice)
    periodicity, f0 = hop_pitch(samples)
    hops = min(len(x_db), len(y_db), len(periodicity))
    x_db, y_db, periodicity, f0 = x_db[:hops], y_db[:hops], periodicity[:hops], f0[:hops]
    mask = np.zeros(hops, dtype=bool)
    if hops == 0:
        return mask
    level = float(np.percentile(y_db, 90))
    # A pitch on the search bound is no pitch (a drum hit, a click).
    voiced = (periodicity >= GUARD_VOICED) & (f0 > GUARD_F0_RANGE[0] * 1.02) & (f0 < GUARD_F0_RANGE[1] * 0.98)
    taken = (x_db - y_db >= GUARD_ATTENUATED_DB) & (x_db >= level - 20.0)
    # A start: a voiced hop the cleaner took that is as loud as the clip's speech (a sung or shouted
    # phrase removed whole).
    loud = voiced & taken & (x_db >= level)
    longest = int(GUARD_MAX_SECONDS * SAMPLE_RATE / GUARD_HOP)
    floor, ceiling = level - GUARD_BELOW_DB, level + GUARD_ABOVE_DB
    for step in (1, -1):
        for hop in range(hops):
            if not loud[hop] or mask[hop]:
                continue
            at, pitch, gap, run = hop, f0[hop], 0, []
            while 0 <= at < hops and len(run) < longest:
                if voiced[at] and _semitones(f0[at], pitch) <= GUARD_SEMITONES and floor <= x_db[at] <= ceiling:
                    if taken[at]:
                        run.append(at)
                    pitch, gap = f0[at], 0
                elif gap < GUARD_GAP_HOPS:
                    gap += 1
                else:
                    break
                at += step
            if len(run) < GUARD_LONG_HOPS:
                run = [h for h in run if x_db[h] >= level - GUARD_SPEECH_BELOW_DB]
            if len(run) >= GUARD_MIN_HOPS:
                mask[run] = True
    on = np.flatnonzero(mask)
    for a, b in zip(on, on[1:]):
        if 1 < b - a <= GUARD_HOLE_HOPS + 1:
            mask[a:b] = True
    tail = taken & (x_db >= level - GUARD_TAIL_BELOW_DB)
    for step in (1, -1):
        hops_in_order = range(hops) if step == 1 else range(hops - 1, -1, -1)
        grown, length = mask.copy(), 0
        for hop in hops_in_order:
            before = hop - step
            if mask[hop]:
                length = 0
            elif 0 <= before < hops and grown[before] and tail[hop] and length < GUARD_TAIL_HOPS:
                grown[hop], length = True, length + 1
        mask = grown
    return mask


def _spans(mask) -> list[list[float]]:
    spans, hop = [], 0
    while hop < len(mask):
        if mask[hop]:
            end = hop
            while end + 1 < len(mask) and mask[end + 1]:
                end += 1
            spans.append([round(hop * GUARD_HOP / SAMPLE_RATE, 2), round((end + 1) * GUARD_HOP / SAMPLE_RATE, 2)])
            hop = end + 1
        else:
            hop += 1
    return spans


def keep_voiced(samples, voice, *, report: dict[str, Any] | None = None):
    """The cleaned ``voice`` with the input ``samples`` put back where the cleaner removed the voice itself
    (:func:`voiced_restore_mask`), crossfaded over ``GUARD_FADE`` samples; ``report`` gets the restored
    spans (seconds) and their total."""
    import numpy as np

    mask = voiced_restore_mask(samples, voice)
    spans = _spans(mask)
    if report is not None:
        report.update(restored_spans=spans, restored_seconds=round(float(mask.sum()) * GUARD_HOP / SAMPLE_RATE, 2))
    n = min(len(samples), len(voice))
    voice = np.asarray(voice[:n], dtype=np.float32)
    if not mask.any():
        return voice
    weight = np.repeat(mask.astype(np.float32), GUARD_HOP)
    weight = np.concatenate([weight, np.zeros(max(0, n - len(weight)), dtype=np.float32)])[:n]
    weight = np.convolve(weight, np.ones(GUARD_FADE, dtype=np.float32) / GUARD_FADE, mode="same")
    out = voice * (1 - weight) + np.asarray(samples[:n], dtype=np.float32) * weight
    peak = float(np.abs(out).max())
    return out * np.float32(PEAK / peak) if peak > PEAK else out
