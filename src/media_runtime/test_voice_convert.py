import numpy as np

from voice_convert import FRAMES_PER_SECOND, protect_unvoiced

RATE = 1000
HOP = RATE // FRAMES_PER_SECOND


def test_lays_the_source_back_where_it_sounds_without_pitch():
    frames = 40
    converted = np.zeros(frames * HOP, dtype=np.float32)
    source = np.full(frames * HOP, 0.5, dtype=np.float32)
    source[30 * HOP :] = 0  # silence
    f0 = np.full(frames, 220.0)
    f0[10:20] = 0  # a consonant
    f0[30:] = 0

    out = protect_unvoiced(converted, source, f0, RATE, strength=0.8)

    assert np.allclose(out[15 * HOP : 16 * HOP], 0.4)  # the middle of the consonant: 0.8 of the source
    assert np.allclose(out[: 5 * HOP], 0)  # sung: the converter's
    assert np.allclose(out[35 * HOP :], 0)  # silent: the converter's
    edge = out[8 * HOP : 13 * HOP : HOP]
    assert np.all(np.diff(edge) >= 0) and 0 < edge[1] < 0.4  # ramps in


def test_keeps_the_shorter_length():
    out = protect_unvoiced(np.zeros(25 * HOP, np.float32), np.zeros(23 * HOP + 3, np.float32), np.zeros(10), RATE)
    assert len(out) == 23 * HOP + 3
