"""Tests that need the real downloaded models. Run with: pytest -m models -p no:xdist"""

import shutil
import subprocess

import numpy as np
import pytest

from music_sense import audio, lyrics, runtime, stems, tags
from synth import A_MINOR, SR, chords

pytestmark = pytest.mark.models


def test_real_tags_shapes_and_ranges():
    y = chords(A_MINOR * 4, 2.5)
    t = tags.tag(y, SR, runtime.OrtTagModels())
    assert len(t["genre"]) >= 1 and 0 <= t["genre"][0]["score"] <= 1
    assert t["vocal"]["label"] in ("vocal", "instrumental")


def test_real_demucs_sums_back_to_mix():
    mono = chords(A_MINOR, 2.5, sr=stems.SR)
    mix = np.stack([mono, mono]).astype(np.float32)
    sess = runtime.RealServices().stem_session()
    total = np.zeros_like(mix)

    def sink(chunk, start):
        total[:, start : start + chunk.shape[2]] = chunk.sum(axis=0)

    stems.separate(mix, sess, sink)
    err = np.abs(total - mix).mean() / np.abs(mix).mean()
    assert err < 0.5


@pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="needs espeak-ng to make speech")
def test_real_whisper_hears_words(tmp_path):
    wav = tmp_path / "talk.wav"
    subprocess.run(["espeak-ng", "-s", "140", "-w", str(wav), "music and words"], check=True)
    y = audio.decode(wav, sr=16000)
    r = lyrics.transcribe(y, runtime.RealServices().whisper())
    assert "music" in r["text"].lower()
