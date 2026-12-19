import subprocess

import numpy as np
import pytest

from music_sense import fit
from synth import SR, speech_like, tone, write_wav


def _music(amp, dur=20.0):
    return tone([60, 64, 67, 72], dur, SR, amp=amp)


def _voice(dur=20.0):
    return speech_like(dur, amp=0.3, pauses=((3.0, 4.2), (9.0, 10.5), (15.0, 16.0)))


def test_voice_activity_finds_pauses():
    act, step = fit.voice_activity(_voice(), SR)
    t = np.arange(len(act)) * step
    assert not act[(t > 3.4) & (t < 3.8)].any()
    assert act[(t > 5) & (t < 8)].mean() > 0.8


def test_voice_activity_silence():
    act, _ = fit.voice_activity(np.zeros(SR * 3, np.float32), SR)
    assert not act.any()


def test_loud_music_gets_negative_gain_and_low_score():
    r = fit.analyze(_music(0.9), _voice(), SR)
    q = fit.analyze(_music(0.01), _voice(), SR)
    assert r["recommended_music_gain_db"] < q["recommended_music_gain_db"]
    assert r["recommended_music_gain_db"] < 0
    assert 0 <= r["score"] <= 100
    assert r["clash_fraction_at_unity"] > q["clash_fraction_at_unity"]


def test_gain_hits_target_ratio():
    r = fit.analyze(_music(0.3), _voice(), SR, ratio_db=15)
    gain = r["recommended_music_gain_db"]
    after = fit.analyze(_music(0.3) * 10 ** (gain / 20), _voice(), SR, ratio_db=15)
    assert after["recommended_music_gain_db"] == pytest.approx(0.0, abs=1.0)


def test_swell_detected():
    m = _music(0.05)
    t = np.arange(len(m)) / SR
    swell = np.where((t > 6) & (t < 8), 12.0, 1.0).astype(np.float32)
    r = fit.analyze(m * swell, _voice(), SR)
    assert any(5.0 <= s["time"] <= 8.5 for s in r["swells"])
    flat = fit.analyze(m, _voice(), SR)
    assert flat["swells"] == []


def test_ducking_settings_and_filter_string():
    r = fit.analyze(_music(0.5), _voice(), SR)
    d = r["ducking"]
    assert 0.001 <= d["threshold"] <= 1 and 2 <= d["ratio"] <= 20
    assert 1 <= d["attack_ms"] <= 200 and 100 <= d["release_ms"] <= 1500
    assert "sidechaincompress" in d["ffmpeg_filter"]


def test_filter_runs_in_ffmpeg(tmp_path):
    r = fit.analyze(_music(0.5), _voice(), SR)
    m = write_wav(tmp_path / "m.wav", _music(0.5))
    v = write_wav(tmp_path / "v.wav", _voice())
    out = tmp_path / "o.wav"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(m),
        "-i",
        str(v),
        "-filter_complex",
        r["ducking"]["ffmpeg_filter"],
        "-map",
        "[out]",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode()
    assert out.stat().st_size > 1000


def test_video_length_logic():
    r = fit.analyze(_music(0.1, 20.0), _voice(20.0), SR, video_length=45.0)
    assert r["length"]["needs_cut"] and r["length"]["target_s"] == 45.0
    assert "music-sense cut" in r["length"]["advice"]
    r2 = fit.analyze(_music(0.1, 20.0), _voice(20.0), SR, video_length=10.0)
    assert (
        r2["length"]["needs_cut"]
        and "shorter" in r2["length"]["advice"].lower()
        or "trim" in r2["length"]["advice"].lower()
    )
    r3 = fit.analyze(_music(0.1, 20.0), _voice(20.0), SR)
    assert r3["length"]["target_s"] == pytest.approx(20.0, abs=0.1)
    assert not r3["length"]["needs_cut"]


def test_silent_voice_is_reported():
    r = fit.analyze(_music(0.1), np.zeros(SR * 5, np.float32), SR)
    assert r["voice_active_s"] == 0 and "no speech" in r["verdict"].lower()
    assert r["score"] is None


def test_verdict_bands():
    assert fit.verdict(90).startswith("Sits well")
    assert fit.verdict(60).startswith("Workable")
    assert fit.verdict(30).startswith("Fights")


def test_music_shorter_than_voice_handled():
    r = fit.analyze(tone([60], 8.0, SR, amp=0.1), _voice(20.0), SR)
    assert r["score"] is not None


def test_voice_activity_bridges_short_gaps():
    v = np.concatenate(
        [
            speech_like(1.0, pauses=(), amp=0.3),
            np.zeros(int(0.25 * SR), np.float32),
            speech_like(1.0, pauses=(), amp=0.3),
        ]
    )
    act, step = fit.voice_activity(v, SR)
    t = np.arange(len(act)) * step
    assert act[(t > 1.05) & (t < 1.2)].all()


def test_threshold_follows_voice_level_in_dbfs():
    quiet = fit.analyze(_music(0.1), speech_like(20.0, amp=0.02), SR)["ducking"]["threshold"]
    loud = fit.analyze(_music(0.1), speech_like(20.0, amp=0.5), SR)["ducking"]["threshold"]
    assert quiet < loud < 1.0


def test_stats_ignore_pauses_inside_bridged_gaps():
    # a 0.4 s digital-silence gap must not inject a huge music-minus-voice spike
    v = np.concatenate(
        [
            speech_like(5.0, pauses=(), amp=0.3),
            np.zeros(int(0.25 * SR), np.float32),
            speech_like(5.0, pauses=(), amp=0.3),
        ]
    )
    r = fit.analyze(_music(0.05, 10.25), v, SR)
    assert r["level_spread_db"] < 20
    act, _ = fit.voice_activity(v, SR, bridge=False)
    assert act.sum() < fit.voice_activity(v, SR)[0].sum()
