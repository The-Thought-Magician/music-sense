import json

import numpy as np
import pytest

from fakes import FakeServices
from music_sense import audio, core
from synth import A_MINOR, SR, chords, write_wav


@pytest.fixture
def song(tmp_path):
    y = chords(A_MINOR * 4, 2.5)
    return write_wav(tmp_path / "song.wav", y)


def test_probe(song):
    p = audio.probe(song)
    assert p["sample_rate"] == SR and p["duration_s"] == pytest.approx(40, abs=0.1)


def test_analyze_basic(song):
    sv = FakeServices()
    a = core.analyze_file(song, services=sv)
    assert a["file"] == "song.wav" and a["duration_s"] == pytest.approx(40, abs=0.2)
    assert a["key"]["name"] == "A minor"
    assert a["tags"]["genre"][0]["label"] == "Electronic / Ambient"
    assert a["stems"] is None and a["lyrics"] is None
    assert len(a["energy_curve_db"]) == 40 and len(a["brightness"]["curve_hz"]) == 40
    assert a["brightness"]["label"] in ("dark", "balanced", "bright")
    assert a["dynamics"]["label"] in ("very steady", "steady", "moderate", "wide")
    assert a["sections"][0]["start"] == 0
    assert a["voice_band"]["talks_over_score"] >= 0
    assert a["description"].endswith("not from listening.")
    json.dumps(a)
    assert sv.calls == ["tags"]


def test_analyze_no_tags(song):
    a = core.analyze_file(song, services=FakeServices(), tags=False)
    assert a["tags"] is None


def test_analyze_stems_and_lyrics(song):
    sv = FakeServices()
    a = core.analyze_file(song, services=sv, stems=True)
    assert set(a["stems"]) == {"drums", "bass", "other", "vocals"}
    assert a["lyrics"]["words"][0]["word"] == "la"
    assert sv.calls == ["tags", "stems", "whisper"]
    assert "vocals" in a["description"]


def test_analyze_stems_instrumental_skips_whisper(tmp_path):
    class Quiet(FakeServices):
        def stem_session(self):
            self.calls.append("stems")

            class S:
                def run(self, n, f):
                    x = f["mix"][0]
                    z = np.zeros_like(x)
                    return [np.stack([x * 0.5, x * 0.5, z, z])[None]]

            return S()

    sv = Quiet()
    p = write_wav(tmp_path / "i.wav", chords(A_MINOR * 4, 2.5))
    a = core.analyze_file(p, services=sv, stems=True)
    assert a["lyrics"] is None and "whisper" not in sv.calls
    assert a["stems"]["vocals"]["present"] == []


def test_get_analysis_caches(song):
    sv = FakeServices()
    a1 = core.get_analysis(song, services=sv)
    n = len(sv.calls)
    a2 = core.get_analysis(song, services=sv)
    assert a1 == a2 and len(sv.calls) == n
    core.get_analysis(song, services=sv, use_cache=False)
    assert len(sv.calls) > n


def test_stems_result_satisfies_plain_request(song):
    sv = FakeServices()
    core.get_analysis(song, services=sv, stems=True)
    n = len(sv.calls)
    a = core.get_analysis(song, services=sv, stems=False)
    assert a["stems"] is not None and len(sv.calls) == n


def test_analyze_silence(tmp_path):
    p = write_wav(tmp_path / "s.wav", np.zeros(SR * 5, np.float32))
    a = core.analyze_file(p, services=FakeServices())
    assert a["tempo"]["bpm"] == 0 and a["key"]["name"] == "unknown"
    assert a["loudness"]["integrated_lufs"] <= -70


def test_light_analysis_cached_separately(song):
    sv = FakeServices()
    core.get_analysis(song, services=sv, tags=False)
    n = len(sv.calls)
    assert core.get_analysis(song, services=sv, tags=False)["tags"] is None
    assert len(sv.calls) == n
    full = core.get_analysis(song, services=sv)
    assert full["tags"] is not None
