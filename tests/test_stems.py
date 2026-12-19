import numpy as np
import pytest

from music_sense import stems, util
from synth import tone

SR = stems.SR


class FakeSession:
    """Splits the mix into four scaled copies; checks the segment length."""

    def __init__(self, vocals_after=None):
        self.calls = 0
        self.vocals_after = vocals_after

    def run(self, names, feed):
        x = feed["mix"]
        assert x.shape == (1, 2, stems.SEGMENT) and x.dtype == np.float32
        self.calls += 1
        out = np.stack([x[0] * 0.1, x[0] * 0.2, x[0] * 0.3, x[0] * 0.4])[None]
        return [out]


def _mix(seconds, amp=0.2):
    mono = tone([57, 64], seconds, SR, amp=amp)
    return np.stack([mono, mono * 0.8]).astype(np.float32)


def test_separate_reconstructs_scaled_mix():
    mix = _mix(20.0)
    got = [np.zeros((2, mix.shape[1]), np.float32) for _ in range(4)]

    def sink(chunk, start):
        for i in range(4):
            got[i][:, start : start + chunk.shape[2]] = chunk[i]

    stems.separate(mix, FakeSession(), sink)
    for i, k in enumerate([0.1, 0.2, 0.3, 0.4]):
        assert np.allclose(got[i], mix * k, atol=2e-3)


def test_separate_short_clip_single_segment():
    mix = _mix(3.0)
    s = FakeSession()
    seen = []
    stems.separate(mix, s, lambda c, a: seen.append((a, c.shape[2])))
    assert s.calls == 1 and seen == [(0, mix.shape[1])]


def test_separate_chunks_cover_all_samples_in_order():
    mix = _mix(25.0)
    seen = []
    stems.separate(mix, FakeSession(), lambda c, a: seen.append((a, c.shape[2])))
    pos = 0
    for a, n in seen:
        assert a == pos
        pos += n
    assert pos == mix.shape[1]


def test_analyze_stems_levels_share_presence():
    mono = tone([57, 64], 30.0, SR, amp=0.2)
    mix = np.stack([mono, mono]).astype(np.float32)

    class Sess(FakeSession):
        def run(self, names, feed):
            x = feed["mix"][0]
            out = np.stack([x * 0.1, x * 0.2, x * 0.3, x * 0.4])[None]
            return [out]

    r = stems.analyze(mix, Sess())
    assert set(r["stems"]) == {"drums", "bass", "other", "vocals"}
    v = r["stems"]["vocals"]
    assert len(v["level_db"]) == 30
    shares = [r["stems"][k]["energy_share"] for k in r["stems"]]
    assert sum(shares) == pytest.approx(1.0, abs=0.01)
    assert v["energy_share"] > r["stems"]["drums"]["energy_share"]
    assert v["present"] and v["present"][0]["start"] == 0
    assert r["vocals_mono_16k"].ndim == 1 and abs(len(r["vocals_mono_16k"]) - 30 * 16000) < 400


def test_presence_ranges_merge_and_drop_short():
    present = np.array([0] * 3 + [1] * 10 + [0] + [1] * 5 + [0] * 5 + [1] * 2 + [0] * 4, bool)
    r = stems.presence_ranges(present)
    assert r == [{"start": 3.0, "end": 19.0}]


def test_presence_ranges_open_end():
    r = stems.presence_ranges(np.array([1] * 6, bool))
    assert r == [{"start": 0.0, "end": 6.0}]


def test_presence_none():
    assert stems.presence_ranges(np.zeros(10, bool)) == []


def test_fmt_time_and_ranges():
    assert util.fmt_time(0) == "0:00"
    assert util.fmt_time(100) == "1:40"
    assert util.fmt_time(3725) == "1:02:05"
    assert util.fmt_ranges([{"start": 12, "end": 100}, {"start": 130, "end": 140}]) == "0:12-1:40, 2:10-2:20"
    assert util.fmt_ranges([]) == "never"


def test_silent_mix_has_no_presence():
    mix = np.zeros((2, SR * 5), np.float32)
    r = stems.analyze(mix, FakeSession())
    assert all(s["present"] == [] for s in r["stems"].values())
