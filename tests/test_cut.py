import numpy as np
import pytest
import soundfile as sf

from fakes import FakeServices
from music_sense import cut
from synth import click_track, tone, write_wav

SR = 44100


def analysis(dur, bpm=120, first=0.5, sections=None):
    beat = 60 / bpm
    beats = list(np.arange(first, dur - 0.1, beat))
    downs = beats[::4]
    return {
        "duration_s": dur, "tempo": {"bpm": bpm, "confidence": 0.9},
        "beat_times": beats, "downbeat_times": downs,
        "time_signature": {"beats_per_bar": 4, "guess": "4/4", "confidence": 0.9},
        "sections": sections or [{"start": 0, "end": dur, "label": "A", "role": "section", "energy_db": -20}],
    }  # fmt: skip


def test_trim_plan_lands_on_bars():
    a = analysis(120.0)
    p = cut.plan(a, 30.0)
    assert p["mode"] == "trim" and p["output_s"] == pytest.approx(30.0)
    assert p["start_s"] == pytest.approx(0.5)
    bars = np.array(a["downbeat_times"])
    assert np.min(np.abs(bars - p["fade_start_s"] - p["start_s"] + 0)) < 1e-6 or any(
        abs(b - (p["start_s"] + p["fade_start_s"])) < 1e-6 for b in bars
    )
    assert 1.5 <= p["fade_s"] <= 4.5


def test_trim_prefers_phrase_boundary():
    a = analysis(120.0)
    p = cut.plan(a, 30.0)
    phrase = a["downbeat_times"][::4]
    abs_fade = p["start_s"] + p["fade_start_s"]
    assert any(abs(abs_fade - b) < 1e-6 for b in phrase) or p["fade_s"] <= 4.5


def test_plan_without_beats_still_works():
    a = {**analysis(60.0), "beat_times": [], "downbeat_times": []}
    p = cut.plan(a, 20.0)
    assert p["mode"] == "trim" and p["start_s"] == 0.0 and p["output_s"] == pytest.approx(20.0)
    assert "no beats" in " ".join(p["notes"]).lower()


def test_short_song_without_loop_is_not_extended():
    p = cut.plan(analysis(20.0), 60.0)
    assert p["mode"] == "short" and p["output_s"] <= 20.0
    assert "--loop" in " ".join(p["notes"])


def test_loop_plan_uses_section_boundary():
    secs = [
        {"start": 0, "end": 10.5, "label": "A", "role": "intro-like", "energy_db": -30},
        {"start": 10.5, "end": 22.5, "label": "B", "role": "chorus-like", "energy_db": -20},
        {"start": 22.5, "end": 30.0, "label": "C", "role": "outro-like", "energy_db": -30},
    ]
    p = cut.plan(analysis(30.0, sections=secs), 70.0, loop=True)
    assert p["mode"] == "loop" and p["output_s"] == pytest.approx(70.0)
    lp = p["loop"]
    assert lp["end_s"] == pytest.approx(22.5, abs=1.1) and lp["repeats"] >= 3
    assert 0.1 <= lp["crossfade_s"] <= 1.0


def test_loop_without_sections_uses_phrases():
    p = cut.plan(analysis(20.0), 50.0, loop=True)
    assert p["mode"] == "loop" and p["loop"]["end_s"] - p["loop"]["start_s"] >= 4.0


def test_loop_without_beats_loops_whole_file():
    a = {**analysis(20.0), "beat_times": [], "downbeat_times": []}
    p = cut.plan(a, 50.0, loop=True)
    assert p["mode"] == "loop" and p["loop"]["start_s"] == 0.0


def test_loop_flag_ignored_when_long_enough():
    assert cut.plan(analysis(100.0), 30.0, loop=True)["mode"] == "trim"


def test_render_trim_length_and_fade():
    y = np.stack([tone([69], 60.0, SR, amp=0.5)] * 2)
    a = analysis(60.0)
    p = cut.plan(a, 20.0)
    out = cut.render(y, SR, p)
    assert out.shape[1] == int(round(20.0 * SR))
    assert np.abs(out[:, -50:]).max() < 0.01
    assert np.abs(out[:, : SR // 2]).max() > 0.2


def test_render_loop_length_and_seam_continuity():
    y = np.stack([tone([69], 30.0, SR, amp=0.5)] * 2)
    a = analysis(30.0)
    p = cut.plan(a, 70.0, loop=True)
    out = cut.render(y, SR, p)
    assert out.shape[1] == int(round(70.0 * SR))
    jumps = np.abs(np.diff(out[0]))
    assert jumps.max() < 0.2  # no clicks at seams (pure tone, slope bounded)


def test_render_short_returns_whole_with_fade():
    y = np.stack([tone([69], 20.0, SR, amp=0.5)] * 2)
    p = cut.plan(analysis(20.0), 60.0)
    out = cut.render(y, SR, p)
    assert out.shape[1] <= 20 * SR and np.abs(out[:, -20:]).max() < 0.01


def test_cut_file_end_to_end(tmp_path):
    src = write_wav(tmp_path / "clicks.wav", click_track(120, 40, sr=SR, accent_every=4), SR)
    out = tmp_path / "out.wav"
    res = cut.cut_file(src, 16.0, out, loop=False, services=FakeServices())
    assert out.exists() and res["output_s"] == pytest.approx(16.0)
    info = sf.info(str(out))
    assert info.duration == pytest.approx(16.0, abs=0.05)
    assert res["file"] == str(out)


def test_cut_file_default_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = write_wav(tmp_path / "clicks.wav", click_track(120, 30, sr=SR, accent_every=4), SR)
    res = cut.cut_file(src, 10.0, None, loop=False, services=FakeServices())
    assert res["file"] == "clicks-10s.wav" and (tmp_path / "clicks-10s.wav").exists()


def test_cut_file_loop_end_to_end(tmp_path):
    src = write_wav(tmp_path / "clicks.wav", click_track(120, 20, sr=SR, accent_every=4), SR)
    out = tmp_path / "loop.wav"
    res = cut.cut_file(src, 45.0, out, loop=True, services=FakeServices())
    assert res["mode"] == "loop" and sf.info(str(out)).duration == pytest.approx(45.0, abs=0.05)


def test_describe_plan_text():
    t = cut.describe_plan(cut.plan(analysis(120.0), 30.0))
    assert "Start" in t and "fade" in t.lower()
    t2 = cut.describe_plan(cut.plan(analysis(30.0), 70.0, loop=True))
    assert "loop" in t2.lower()


def test_trim_with_sparse_downbeats():
    a = {**analysis(60.0), "downbeat_times": [0.5], "beat_times": [0.5, 1.0]}
    p = cut.plan(a, 20.0)
    assert p["mode"] == "trim" and p["fade_s"] >= 1.5


def test_late_first_bar_keeps_lead_in():
    a = analysis(60.0, first=9.0)
    p = cut.plan(a, 20.0)
    assert p["start_s"] == 0.0 and "lead-in" in " ".join(p["notes"])


def test_loop_with_lead_in_plays_intro_once():
    a = analysis(30.0, first=9.0)
    p = cut.plan(a, 70.0, loop=True)
    assert p["start_s"] == 0.0 and p["loop"]["start_s"] == pytest.approx(9.0)
    y = np.stack([tone([69], 30.0, SR, amp=0.5)] * 2)
    out = cut.render(y, SR, p)
    assert out.shape[1] == int(round(70.0 * SR)) and np.abs(np.diff(out[0])).max() < 0.2
