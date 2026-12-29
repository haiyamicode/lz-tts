"""T-154: the cleanup keeps voiced audio ZipEnhancer removed, and pause pins go only on quiet frames."""

from __future__ import annotations

import numpy as np

from h3.speech_chunks import QUIET_PIN_DB, frame_loudness, pause_pins
from h3.speech_cleanup import GUARD_HOP, SAMPLE_RATE, keep_voiced, voiced_restore_mask

RATE = SAMPLE_RATE
SHORTEST, LONGEST = 60, 120  # PIN_GAP_SECONDS at 24 fps


# -- pause pins ----------------------------------------------------------------------------------------------

def _loudness(frames: int, quiet=()):
    """30 dB everywhere (a held note, speech with no pause) except the ``quiet`` frames."""
    loud = np.full(frames, 30.0)
    loud[list(quiet)] = 0.0
    return loud


def test_no_quiet_frame_in_reach_drops_the_inner_pin_and_reports_it():
    dropped: list[dict] = []
    pins = pause_pins(_loudness(130), shortest=SHORTEST, longest=LONGEST, dropped=dropped)
    assert pins == [0, 129]
    assert dropped == [{"between": [0, 129], "window": [60, 69], "pins": 1, "quietest_db": 30.0,
                        "reason": "no quiet frame in reach"}]


def test_a_quiet_frame_in_reach_takes_the_pin():
    dropped: list[dict] = []
    pins = pause_pins(_loudness(130, quiet=range(64, 67)), shortest=SHORTEST, longest=LONGEST, dropped=dropped)
    assert pins[0] == 0 and pins[-1] == 129 and len(pins) == 3 and 64 <= pins[1] <= 66
    assert dropped == []


def test_a_loud_frame_never_takes_a_pin_even_when_it_is_the_only_frame_in_reach():
    # Quieter than the rest but still voice (QUIET_PIN_DB or more): no pin there.
    loud = _loudness(130)
    loud[62:68] = QUIET_PIN_DB + 1
    dropped: list[dict] = []
    assert pause_pins(loud, shortest=SHORTEST, longest=LONGEST, dropped=dropped) == [0, 129]
    assert dropped[0]["quietest_db"] == QUIET_PIN_DB + 1


def test_a_long_clip_with_pauses_keeps_every_gap_within_the_rule():
    # 30 s of speech with a short pause every 1.5 s, loud in between (continuous music under the voice is
    # loud in the raw audio but not in the cleaned voice the planner hears, so it looks like this).
    frames = 720
    quiet = [f for f in range(frames) if f % 36 in (33, 34, 35)]
    pins = pause_pins(_loudness(frames, quiet=quiet), shortest=SHORTEST, longest=LONGEST)
    steps = np.diff(pins)
    assert pins[0] == 0 and pins[-1] == frames - 1
    assert steps.max() <= LONGEST and steps[:-1].min() >= SHORTEST
    assert all(f in quiet for f in pins[1:-1])


def test_a_long_clip_drops_pins_only_where_no_pause_is_in_reach():
    frames = 720
    # Pauses every 2 s, except a 9 s held note from 8 s to 17 s.
    quiet = [f for f in range(frames) if f % 36 in (33, 34, 35) and not 8 * 24 <= f <= 17 * 24]
    dropped: list[dict] = []
    pins = pause_pins(_loudness(frames, quiet=quiet), shortest=SHORTEST, longest=LONGEST, dropped=dropped)
    long_steps = [(a, b) for a, b in zip(pins, pins[1:]) if b - a > LONGEST]
    assert [d["between"] for d in dropped] == [list(step) for step in long_steps]
    assert len(long_steps) == 1 and long_steps[0][0] <= 8 * 24 and long_steps[0][1] >= 17 * 24
    assert all(f in quiet for f in pins[1:-1])


def test_pin_loudness_reads_the_voice_not_room_tone():
    # Speech bursts over -60 dBFS room tone: the gaps measure 0 dB (quiet), the speech well over QUIET_PIN_DB.
    t = np.arange(4 * RATE) / RATE
    rng = np.random.default_rng(0)
    speech = (t % 2.0) < 1.5
    samples = rng.normal(0, 0.1, t.size) * speech + rng.normal(0, 0.001, t.size)
    loud = frame_loudness(samples.astype(np.float32), fps=24.0, frames=96)
    assert loud[[40, 88]].max() <= QUIET_PIN_DB and loud[[10, 60]].min() > QUIET_PIN_DB


# -- voiced-audio guard --------------------------------------------------------------------------------------

def _voiced(seconds: float, f0: float, level: float, *, vibrato: float = 0.0, syllables: bool = False):
    """A harmonic voice at ``f0`` and peak ``level``; ``syllables`` gates it into 200 ms syllables with
    40 ms gaps and a slow pitch glide, like speech."""
    t = np.arange(int(seconds * RATE)) / RATE
    pitch = f0 * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
    if syllables:
        pitch = pitch * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    wave = sum(np.sin(k * phase) / k for k in range(1, 8))
    if syllables:
        wave = wave * ((t % 0.24) < 0.2)
    return (level * wave / np.abs(wave).max()).astype(np.float32)


def _silence(seconds: float):
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def _floor(samples, seed=0):
    return samples + np.random.default_rng(seed).normal(0, 1e-4, samples.size).astype(np.float32)


def _restored_seconds(samples, voice):
    return float(voiced_restore_mask(samples, voice).sum()) * GUARD_HOP / RATE


def test_a_held_note_the_cleaner_removed_after_speech_is_put_back():
    speech = _voiced(1.5, 180, 0.3, syllables=True)
    note = _voiced(1.2, 185, 0.3, vibrato=0.01)
    samples = _floor(np.concatenate([speech, note, _silence(1.0)]))
    voice = _floor(np.concatenate([speech, _silence(1.2), _silence(1.0)]), seed=1)  # the note removed
    report: dict = {}
    out = keep_voiced(samples, voice, report=report)
    assert report["restored_seconds"] >= 1.0
    start, end = report["restored_spans"][0]
    assert start <= 1.6 and end >= 2.6 and report["restored_spans"][-1][1] <= 2.8
    held = slice(int(1.7 * RATE), int(2.6 * RATE))
    assert np.allclose(out[held], samples[held], atol=1e-6)
    assert np.abs(out[int(3.0 * RATE):]).max() < 1e-3  # the silence after it stays silent


def test_noise_the_cleaner_removed_stays_removed():
    rng = np.random.default_rng(2)
    speech = np.concatenate([_voiced(1.5, 180, 0.3, syllables=True), _silence(1.5), _voiced(1.5, 170, 0.3, syllables=True)])
    noise = rng.normal(0, 0.03, speech.size).astype(np.float32)
    samples = speech + noise
    assert _restored_seconds(samples, _floor(speech)) == 0.0
    out = keep_voiced(samples, _floor(speech))
    assert np.allclose(out, _floor(speech)[:out.size], atol=1e-6)


def test_a_music_bed_and_a_second_voice_under_the_speech_stay_removed():
    speech = np.concatenate([_voiced(1.5, 180, 0.3, syllables=True), _silence(1.5), _voiced(1.5, 170, 0.3, syllables=True)])
    # A sustained chord 10 dB under the speech, through the pauses too.
    chord = sum(_voiced(4.5, f, 0.1 / 3) for f in (220.0, 277.2, 329.6))
    # Another speaker 12 dB under, talking through the pause.
    other = np.concatenate([_silence(1.2), _voiced(2.0, 120, 0.075, syllables=True), _silence(1.3)])
    voice = _floor(speech)
    for under in (chord, other, chord + other):
        assert _restored_seconds(speech + under, voice) == 0.0


def test_a_pin_out_of_reach_drops_that_pin_only():
    # Pauses every 2 s: pins can only sit 4 s apart, so the end is out of reach of the last pause. The other
    # pins stay; one step runs long, not one step over the whole clip.
    frames = 530
    quiet = [f for f in range(frames) if f % 48 in (44, 45, 46)]
    dropped: list[dict] = []
    pins = pause_pins(_loudness(frames, quiet=quiet), shortest=SHORTEST, longest=LONGEST, dropped=dropped)
    assert len(pins) == 6 and all(f in quiet for f in pins[1:-1])
    assert len(dropped) == 1 and dropped[0]["between"][1] - dropped[0]["between"][0] < 2 * LONGEST


def test_a_rest_near_the_end_gets_a_pin_closer_than_the_shortest_gap():
    # a2ZQ: a held note to 3.1 s, a 1 s rest, a short shout, quiet at the end (5.4 s).
    loud = _loudness(130, quiet=list(range(74, 98)) + list(range(122, 130)))
    dropped: list[dict] = []
    assert pause_pins(loud, shortest=SHORTEST, longest=LONGEST, dropped=dropped) == [0, 129] and dropped
    dropped = []
    pins = pause_pins(loud, shortest=SHORTEST, longest=LONGEST, dropped=dropped, stretch=12, nearest=24)
    assert len(pins) == 3 and 82 <= pins[1] <= 90 and dropped == []


def test_the_relaxed_gap_never_moves_a_plan_that_drops_nothing():
    frames = 720
    quiet = [f for f in range(frames) if f % 36 in range(20, 36)]  # long rests everywhere
    loud = _loudness(frames, quiet=quiet)
    strict = pause_pins(loud, shortest=SHORTEST, longest=LONGEST)
    assert pause_pins(loud, shortest=SHORTEST, longest=LONGEST, stretch=12, nearest=24) == strict


def test_a_short_quiet_gap_does_not_relax_the_spacing():
    loud = _loudness(130, quiet=list(range(100, 104)))  # 4 quiet frames, under the stretch
    assert pause_pins(loud, shortest=SHORTEST, longest=LONGEST, stretch=12, nearest=24) == [0, 129]
