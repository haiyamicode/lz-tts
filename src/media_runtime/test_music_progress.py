"""A music job's progress (``progress.Timeline``), and how long YuE2's songs are expected to be."""

from __future__ import annotations

import time

import pytest

import progress
import song


class _Reports:
    """Stands in for the job being reported, keeping what it was told."""

    def __init__(self):
        self.sent: list[tuple[str, int | None, int | None]] = []

    def report(self, stage, done, total):
        self.sent.append((stage, done, total))

    @property
    def counts(self) -> list[int]:
        return [done for stage, done, _ in self.sent if stage == "rendering"]


@pytest.fixture()
def reports(monkeypatch):
    sink = _Reports()
    monkeypatch.setattr(progress, "_CURRENT", sink)
    return sink


def test_phases_move_the_job_by_the_time_they_take(reports):
    timeline = progress.Timeline([("load", 30.0), ("render", 60.0), ("mix", 10.0)])
    with timeline.phase("load"):
        pass
    assert reports.counts[-1] == 300
    with timeline.phase("render"):
        timeline.advance("render", 0.5)
        assert reports.counts[-1] == 600
    with timeline.phase("mix"):
        pass
    assert reports.counts[-1] == 1000
    timeline.finish()
    assert reports.sent[-1] == ("finishing", 1000, 1000)


def test_it_never_goes_back(reports):
    timeline = progress.Timeline([("render", 1.0)])
    with timeline.phase("render"):
        timeline.advance("render", 0.6)
        timeline.advance("render", 0.2)  # a retake starting again
    assert reports.counts == sorted(reports.counts)


def test_a_revised_expectation_lays_out_what_is_left_without_a_jump(reports):
    timeline = progress.Timeline([("plan", 10.0), ("sing", 40.0), ("decode", 50.0)])
    with timeline.phase("plan"):
        pass
    assert reports.counts[-1] == 100
    # The song turns out twice as long: the rest is laid out again from where the job is.
    timeline.expect({"sing": 120.0, "decode": 60.0})
    with timeline.phase("sing"):
        timeline.advance("sing", 0.5)
        assert reports.counts[-1] == 100 + 300
    with timeline.phase("decode"):
        timeline.advance("decode", 0.5)
        assert reports.counts[-1] == 100 + 600 + 150


def test_a_revision_inside_a_phase_keeps_what_it_has_done(reports):
    timeline = progress.Timeline([("sing", 10.0), ("decode", 10.0)])
    with timeline.phase("sing"):
        timeline.advance("sing", 0.5)
        assert reports.counts[-1] == 250
        timeline.expect({"sing": 30.0})  # 15 s of singing left against 10 s of decoding
        assert reports.counts[-1] == 250
        timeline.advance("sing", 0.75)
        assert reports.counts[-1] == 250 + int(750 * 0.6 * 0.5)


def test_a_phase_with_nothing_to_count_moves_with_its_clock_and_holds_short_of_its_end(reports, monkeypatch):
    monkeypatch.setattr(progress, "TIMED_TICK", 0.01)
    timeline = progress.Timeline([("load", 0.05), ("render", 0.05)])
    with timeline.phase("load", timed=True):
        time.sleep(0.2)  # runs long
        assert 0 < reports.counts[-1] <= 475
    assert reports.counts[-1] == 500


def test_phases_that_do_not_happen_give_their_ground_to_the_rest(reports):
    timeline = progress.Timeline([("load", 50.0), ("render", 50.0)])
    with timeline.phase("render"):  # already loaded
        timeline.advance("render", 0.5)
    assert reports.counts == [500, 1000]


def test_a_planned_score_says_how_long_the_song_is():
    # The 46 s song of the calibration run: 24 bars of 4/4 at 122 bpm.
    assert song.score_bars_seconds(JA_SCORE) == (24, pytest.approx(47.2, abs=0.1))
    assert song.score_bars_seconds("X:1\nM:3/4\nQ:1/4=90\nK:C\nV: Vocal\nabc|Z7|\nV: Ins\nZ4|\n") == (
        8,
        pytest.approx(16.0),
    )
    assert song.score_bars_seconds("X:1\nK:C\nabc|") is None


def test_before_its_score_a_song_is_guessed_from_its_lyrics():
    request = song.SongRequest(style="pop", lyrics="[verse]\na\nb\n\n[chorus]\nc\nd\n")
    bars, seconds = song.YuE2Song.estimate(request)
    assert bars == pytest.approx(4 * song.BARS_PER_LYRIC_LINE)
    assert seconds == pytest.approx(bars * song.SECONDS_PER_BAR)
    phases = dict(song.YuE2Song.phases(request))
    assert phases[song.PLANNING] > 0
    assert phases[song.SINGING] == pytest.approx(seconds * 25 / 103)


JA_SCORE = 'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=122\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\nK:D\n% intro\nV: Vocal\nz8d2e2f2g2|\nV: Ins\nZ|\n% verse\nV: Vocal\n"G"a6dd4z3d2|"A7sus4"e2de2f2f-"D"f2z2d2e2|"G"f4g4"A7"a2d2d2d2|"Bm7"e2de2f2d-"D"d2z2d2e2|\nV: Ins\nZ4|\nV: Vocal\n"G"f3g3a2"A7"e3d3d2|"A#dim7"e2de2f3"Bm7"e3d3a2|"Em7"a3d3a2a3d3d2|"A7sus4"d4z4g2fd2e3|\nV: Ins\nZ4|\nV: Vocal\n"D"d16|"D"z8f4g4|\nV: Ins\nZ2|\n% chorus\nV: Vocal\n"G"a6d\'2c\'3d\'3a2|"A7"a6d\'2c\'3d\'3a2|"F#m7"a6d\'2c\'3d\'3a2|"Bm7"a3g3f2f4z2d2|\nV: Ins\nZ4|\nV: Vocal\n"G"a6d\'2c\'3d\'3a2|"A7"a6d\'2c\'3d\'3e\'2|"D"d\'8z4f4|"D"g4f4e2d2d4|\nV: Ins\nZ4|\nV: Vocal\n"G"d16|"A7"z6d2e3d3c2|"D"d16|"D"z16|\nV: Ins\nZ3|f3f3g3g3a4|\nV: Vocal\nZ|\nV: Ins\nZ|\n'
