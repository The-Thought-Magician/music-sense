from types import SimpleNamespace as NS

import numpy as np

from music_sense import lyrics


class FakeWhisper:
    def __init__(self, segments, language="en"):
        self.segments = segments
        self.kwargs = None

    def transcribe(self, audio, **kw):
        self.kwargs = kw
        assert audio.dtype == np.float32
        return iter(self.segments), NS(language="en", language_probability=0.93)


def W(s, e, t, p=0.9):
    return NS(start=s, end=e, word=t, probability=p)


def test_transcribe_words():
    segs = [NS(words=[W(1.0, 1.4, " hello"), W(1.5, 2.0, " world")]), NS(words=[W(5, 5.5, " again")])]
    m = FakeWhisper(segs)
    r = lyrics.transcribe(np.zeros(16000 * 8, np.float32), m)
    assert [w["word"] for w in r["words"]] == ["hello", "world", "again"]
    assert r["words"][0] == {"start": 1.0, "end": 1.4, "word": "hello", "probability": 0.9}
    assert r["text"] == "hello world again"
    assert r["language"] == "en"
    assert m.kwargs["word_timestamps"] is True and m.kwargs["vad_filter"] is True
    assert m.kwargs["condition_on_previous_text"] is False


def test_transcribe_nothing():
    r = lyrics.transcribe(np.zeros(16000, np.float32), FakeWhisper([]))
    assert r["words"] == [] and r["text"] == ""


def test_segment_without_words_ignored():
    r = lyrics.transcribe(np.zeros(16000, np.float32), FakeWhisper([NS(words=None)]))
    assert r["words"] == []


def test_should_transcribe():
    stems = {"vocals": {"present": [{"start": 0, "end": 20}], "energy_share": 0.2}}
    assert lyrics.vocals_present(stems)
    assert not lyrics.vocals_present({"vocals": {"present": [], "energy_share": 0.2}})
    assert not lyrics.vocals_present({"vocals": {"present": [{"start": 0, "end": 4}], "energy_share": 0.2}})
