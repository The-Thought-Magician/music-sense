import numpy as np
import pytest

from music_sense import structure, voiceband
from synth import SR, bandpass, chords, noise, silence, speech_like, tone


def make_song():
    a = chords([[48, 52, 55]], 12.0, amp=0.15)
    n = noise(12.0, SR, 0.15)
    b = bandpass(n, 2000, 8000) * 3 + chords([[55, 59, 62]], 12.0, amp=0.3)
    return np.concatenate([a, b, a, b]).astype(np.float32)


def test_sections_found_and_labelled():
    y = make_song()
    s = structure.analyze(y, SR, beat_times=[], downbeat_times=[])
    secs = s["sections"]
    assert len(secs) == 4
    bounds = [x["start"] for x in secs][1:]
    for got, want in zip(bounds, [12, 24, 36], strict=True):
        assert abs(got - want) < 2.0
    assert [x["label"] for x in secs] == ["A", "B", "A", "B"]
    assert secs[0]["start"] == 0 and secs[-1]["end"] == pytest.approx(48, abs=0.5)
    assert all("role" in x and "energy_db" in x for x in secs)


def test_sections_snap_to_downbeats():
    y = make_song()
    downs = list(np.arange(0.4, 48, 2.0))
    s = structure.analyze(y, SR, beat_times=downs, downbeat_times=downs)
    for x in s["sections"][1:]:
        assert min(abs(x["start"] - d) for d in downs) < 1e-6


def test_short_clip_is_one_section():
    s = structure.analyze(tone([60], 6.0), SR, [], [])
    assert len(s["sections"]) == 1 and s["sections"][0]["label"] == "A"
    assert s["sections"][0]["role"] == "section"


def test_roles_assigned():
    y = make_song()
    secs = structure.analyze(y, SR, [], [])["sections"]
    roles = [x["role"] for x in secs]
    assert roles[0] == "intro-like"
    assert roles[-1] == "outro-like" or roles[-1].startswith("chorus")
    assert any(r.startswith("chorus") for r in roles)
    assert any(r.startswith("verse") for r in roles)


def test_unique_middle_is_bridge():
    a = chords([[48, 52, 55]], 12.0, amp=0.15)
    b = bandpass(noise(12.0, SR, 0.15), 2000, 8000) * 3
    c = chords([[62, 66, 69]], 12.0, amp=0.1)
    y = np.concatenate([a, b, c, b, a]).astype(np.float32)
    roles = [x["role"] for x in structure.analyze(y, SR, [], [])["sections"]]
    assert "bridge-like" in roles


def test_events_build_up_and_drop():
    energy = [-30.0] * 10 + list(np.linspace(-30, -12, 8)) + [-8.0] * 10
    ev = structure.detect_events(energy, boundaries=[18.0])
    kinds = [e["type"] for e in ev]
    assert "build-up" in kinds and "drop" in kinds
    bu = next(e for e in ev if e["type"] == "build-up")
    assert 8 <= bu["start"] <= 12 and bu["end"] >= 16


def test_events_flat_none():
    assert structure.detect_events([-20.0] * 30, boundaries=[10.0]) == []


def test_events_short_curve():
    assert structure.detect_events([-20.0, -10.0], boundaries=[]) == []


def test_voice_band_share_and_score():
    drone = tone([36], 20.0, amp=0.3, harmonics=1)  # 65 Hz
    speechy = speech_like(20.0, amp=0.3, pauses=())
    lo = voiceband.analyze(drone, SR)
    hi = voiceband.analyze(speechy, SR)
    assert lo["mean_share"] < 0.1 and hi["mean_share"] > 0.8
    assert len(lo["share_curve"]) == 20
    assert lo["talks_over_score"] > hi["talks_over_score"]
    assert 0 <= hi["talks_over_score"] <= 100
    assert hi["reasons"] and isinstance(hi["reasons"][0], str)


def test_voice_score_penalises_vocals_and_energy_swing():
    y = tone([60, 64, 67], 20.0, amp=0.2)
    base = voiceband.analyze(y, SR)
    vocal = voiceband.analyze(y, SR, has_vocals=True)
    assert vocal["talks_over_score"] < base["talks_over_score"]
    swing = np.concatenate([y[: SR * 10] * 0.05, y[SR * 10 :] * 1.0])
    s = voiceband.analyze(swing, SR)
    assert s["talks_over_score"] < base["talks_over_score"]


def test_voice_band_silence():
    r = voiceband.analyze(silence(5), SR)
    assert r["mean_share"] == 0.0 and r["talks_over_score"] >= 90


def test_band_levels_helper():
    sp = speech_like(5.0, amp=0.3, pauses=())
    lv = voiceband.band_level_db(sp, SR, hop_s=0.5)
    assert len(lv) >= 9 and np.isfinite(lv).all()


def test_build_up_then_drop_without_boundary():
    energy = [-30.0] * 10 + list(np.linspace(-30, -18, 8)) + [-8.0] * 10
    kinds = [e["type"] for e in structure.detect_events(energy, boundaries=[])]
    assert kinds.count("build-up") == 1 and kinds.count("drop") == 1


def test_short_unique_ending_is_outro():
    a = chords([[48, 52, 55]], 12.0, amp=0.15)
    b = bandpass(noise(12.0, SR, 0.15), 2000, 8000) * 3
    c = chords([[62, 66, 69]], 9.0, amp=0.05)
    y = np.concatenate([a, b, a, b, c]).astype(np.float32)
    roles = [x["role"] for x in structure.analyze(y, SR, [], [])["sections"]]
    assert roles[-1] == "outro-like"
