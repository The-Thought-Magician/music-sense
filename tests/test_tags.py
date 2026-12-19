import numpy as np
import pytest

from music_sense import tags
from synth import SR, noise, tone


class FakeModels:
    def __init__(self, voice=0.9):
        self.voice = voice
        self.embed_calls = []

    def labels(self, name):
        return {
            "genre": ["Electronic---Ambient", "Rock---Indie Rock", "Jazz---Bop"],
            "mood": ["calm", "energetic", "dark", "happy", "sad", "epic", "x"],
            "instrument": ["piano", "drums", "voice", "synthesizer", "bass", "violin", "z"],
            "voice": ["instrumental", "voice"],
            "dance": ["danceable", "not_danceable"],
        }[name]

    def embed(self, mel):
        self.embed_calls.append(len(mel))
        n = len(mel)
        act = np.tile([0.7, 0.2, 0.05], (n, 1)).astype(np.float32)
        return act, np.ones((n, 8), np.float32)

    def head(self, name, emb):
        n = len(emb)
        rows = {
            "mood": [0.9, 0.1, 0.02, 0.03, 0.01, 0.6, 0.0],
            "instrument": [0.8, 0.05, 0.4, 0.7, 0.1, 0.0, 0.0],
            "voice": [1 - self.voice, self.voice],
            "dance": [0.7, 0.3],
        }
        return np.tile(rows[name], (n, 1)).astype(np.float32)


def test_mel_patches_shape_and_finite():
    p = tags.mel_patches(noise(10.0, 16000), 16000)
    assert p.ndim == 3 and p.shape[1:] == (128, 96) and np.isfinite(p).all()
    assert p.dtype == np.float32


def test_mel_patches_short_audio_padded():
    p = tags.mel_patches(tone([69], 0.5, 16000), 16000)
    assert p.shape == (1, 128, 96)


def test_mel_patches_capped():
    p = tags.mel_patches(noise(400.0, 16000), 16000, max_patches=20)
    assert len(p) == 20


def test_tag_output():
    m = FakeModels()
    t = tags.tag(tone([60], 20.0, SR), SR, m)
    assert t["genre"][0]["label"] == "Electronic / Ambient"
    assert t["genre"][0]["score"] == pytest.approx(0.7, abs=0.01)
    assert [x["label"] for x in t["mood"][:2]] == ["calm", "epic"]
    assert all(x["score"] >= 0.06 for x in t["mood"])
    assert t["instruments"][0]["label"] == "piano"
    assert t["vocal"]["label"] == "vocal" and t["vocal"]["score"] == pytest.approx(0.9, abs=0.01)
    assert t["danceability"]["score"] == pytest.approx(0.7, abs=0.01)
    assert m.embed_calls and max(m.embed_calls) <= 32


def test_tag_instrumental():
    t = tags.tag(tone([60], 10.0, SR), SR, FakeModels(voice=0.1))
    assert t["vocal"]["label"] == "instrumental"
    assert t["vocal"]["score"] == pytest.approx(0.9, abs=0.01)


def test_tag_always_returns_top_even_if_low():
    class Low(FakeModels):
        def head(self, name, emb):
            r = super().head(name, emb)
            return r * 0.01 if name in ("mood", "instrument") else r

    t = tags.tag(tone([60], 10.0, SR), SR, Low())
    assert len(t["mood"]) >= 1 and len(t["instruments"]) >= 1
