import numpy as np
import pytest

from music_sense import harmony, rhythm
from synth import A_MINOR, C_MAJOR, SR, chords, click_track, silence


@pytest.mark.parametrize("bpm", [100, 120])
def test_tempo_click_track(bpm):
    r = rhythm.analyze(click_track(bpm, 30, accent_every=4), SR)
    assert r["tempo_bpm"] == pytest.approx(bpm, rel=0.03)
    assert 0 <= r["tempo_confidence"] <= 1
    gaps = np.diff(r["beat_times"])
    assert np.median(gaps) == pytest.approx(60 / bpm, rel=0.05)


def test_time_signature_four_and_three():
    four = rhythm.analyze(click_track(120, 40, accent_every=4), SR)
    three = rhythm.analyze(click_track(120, 40, accent_every=3), SR)
    assert four["time_signature"] == "4/4" and four["beats_per_bar"] == 4
    assert three["time_signature"] == "3/4" and three["beats_per_bar"] == 3


def test_downbeats_follow_accents():
    r = rhythm.analyze(click_track(120, 40, accent_every=4), SR)
    d = r["downbeat_times"]
    assert len(d) >= 8
    assert np.median(np.diff(d)) == pytest.approx(2.0, rel=0.05)
    # accents sit at multiples of 2 s
    assert min(abs(d[1] % 2.0), abs(2.0 - d[1] % 2.0)) < 0.15


def test_rhythm_silence_has_no_beats():
    r = rhythm.analyze(silence(5), SR)
    assert r["beat_times"] == [] and r["downbeat_times"] == []
    assert r["tempo_confidence"] == 0
    assert r["time_signature"] == "4/4"


def test_rhythm_too_few_beats_defaults():
    y = click_track(60, 3.0)
    r = rhythm.analyze(y, SR)
    assert r["time_signature"] == "4/4"


def test_key_c_major():
    k = harmony.estimate_key(chords(C_MAJOR * 4, 2.0), SR)
    assert (k["tonic"], k["mode"]) == ("C", "major")
    assert k["name"] == "C major"
    assert 0 < k["confidence"] <= 1


def test_key_a_minor():
    k = harmony.estimate_key(chords(A_MINOR * 4, 2.0), SR)
    assert (k["tonic"], k["mode"]) == ("A", "minor")


def test_key_silence():
    k = harmony.estimate_key(silence(4), SR)
    assert k["name"] == "unknown" and k["confidence"] == 0


def test_single_beat_returns_empty(monkeypatch):
    import librosa

    monkeypatch.setattr(librosa.beat, "beat_track", lambda **kw: (120.0, np.array([5])))
    r = rhythm.analyze(click_track(120, 5), SR)
    assert r["beat_times"] == [] and r["tempo_bpm"] == 0.0


def test_double_time_is_halved_when_half_pulse_is_as_strong():
    # clicks at 150 BPM where every second click is accented: the felt pulse is 75
    r = rhythm.analyze(click_track(150, 40, accent_every=2), SR)
    assert r["tempo_bpm"] == pytest.approx(75, rel=0.04)
    assert r["tempo_alternatives"][1] == pytest.approx(150, rel=0.03)


def test_alternatives_listed():
    r = rhythm.analyze(click_track(100, 30, accent_every=4), SR)
    assert r["tempo_alternatives"] == [round(r["tempo_bpm"] / 2, 1), round(r["tempo_bpm"] * 2, 1)]


def test_very_short_clip_does_not_crash():
    from synth import noise

    r = rhythm.analyze(noise(0.3), SR)
    assert r["time_signature"] == "4/4"
