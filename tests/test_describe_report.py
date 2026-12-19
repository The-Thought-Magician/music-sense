from music_sense import describe, report

A = {
    "file": "song.mp3",
    "duration_s": 187.0,
    "sample_rate": 44100,
    "tempo": {"bpm": 92.0, "confidence": 0.7},
    "time_signature": {"guess": "4/4", "confidence": 0.6, "beats_per_bar": 4},
    "key": {"name": "A minor", "tonic": "A", "mode": "minor", "confidence": 0.5},
    "loudness": {"integrated_lufs": -16.2, "loudness_range_lu": 4.1, "true_peak_db": -1.2},
    "energy_curve_db": [-20.0] * 10,
    "brightness": {"mean_hz": 1800.0, "label": "balanced"},
    "dynamics": {"crest_db": 12.0, "rms_range_db": 6.0, "label": "steady"},
    "sections": [
        {"start": 0, "end": 20, "label": "A", "role": "intro-like", "energy_db": -30.0},
        {"start": 20, "end": 90, "label": "B", "role": "chorus-like", "energy_db": -20.0},
        {"start": 90, "end": 187, "label": "A", "role": "verse-like", "energy_db": -25.0},
    ],
    "events": [{"type": "build-up", "start": 14.0, "end": 20.0}, {"type": "drop", "start": 20.0, "end": 22.0}],
    "voice_band": {
        "mean_share": 0.42,
        "share_curve": [0.4] * 10,
        "talks_over_score": 72,
        "reasons": ["42% of the energy sits in the speech band."],
    },
    "tags": {
        "genre": [{"label": "Electronic / Ambient", "score": 0.7}],
        "mood": [{"label": "calm", "score": 0.8}],
        "instruments": [{"label": "piano", "score": 0.6}],
        "vocal": {"label": "instrumental", "score": 0.9, "voice_probability": 0.1},
        "danceability": {"score": 0.2},
    },
    "stems": None,
    "lyrics": None,
    "beat_times": [0.5, 1.0],
    "downbeat_times": [0.5],
}


def test_description_mentions_numbers_and_caveat():
    d = describe.describe(A)
    assert "92 BPM" in d and "A minor" in d and "-16.2 LUFS" in d and "3:07" in d
    assert "Electronic / Ambient" in d and "calm" in d and "piano" in d
    assert "instrumental" in d
    assert "not from listening" in d
    assert "build-up" in d


def test_description_without_tags_and_low_confidence():
    a = dict(A, tags=None, events=[], key=dict(A["key"], confidence=0.1), tempo={"bpm": 0.0, "confidence": 0.0})
    d = describe.describe(a)
    assert "no clear pulse" in d
    assert "uncertain" in d
    assert "Tags were not computed" in d


def test_description_with_stems_and_lyrics():
    a = dict(
        A,
        stems={
            "vocals": {"energy_share": 0.3, "present": [{"start": 12, "end": 100}], "level_db": []},
            "drums": {"energy_share": 0.3, "present": [], "level_db": []},
            "bass": {"energy_share": 0.2, "present": [{"start": 0, "end": 187}], "level_db": []},
            "other": {"energy_share": 0.2, "present": [{"start": 0, "end": 187}], "level_db": []},
        },
        lyrics={"text": "la la", "words": [{"start": 13, "end": 14, "word": "la", "probability": 1}], "language": "en"},
    )
    d = describe.describe(a)
    assert "vocals" in d and "0:12-1:40" in d
    assert "words" in d


def test_tempo_words():
    assert describe.tempo_word(60) == "slow"
    assert describe.tempo_word(95) == "moderate"
    assert describe.tempo_word(125) == "upbeat"
    assert describe.tempo_word(160) == "fast"


def test_markdown_report():
    md = report.markdown(dict(A, description=describe.describe(A)))
    assert md.startswith("# song.mp3")
    for s in ("Tempo", "Key", "LUFS", "Sections", "Talks-over", "Tags", "from analysis"):
        assert s in md
    assert "| A |" in md or "A " in md
    assert all(not line.endswith("  ") for line in md.splitlines())


def test_markdown_with_stems_and_lyrics():
    a = dict(
        A,
        description="x",
        stems={"vocals": {"energy_share": 0.3, "present": [{"start": 12, "end": 100}], "level_db": [-20.0]}},
        lyrics={
            "text": "la la",
            "language": "en",
            "words": [{"start": 13.0, "end": 14.0, "word": "la", "probability": 1}],
        },
    )
    md = report.markdown(a)
    assert "## Stems" in md and "## Lyrics" in md and "0:13" in md


def test_markdown_without_tags():
    md = report.markdown(dict(A, tags=None, description="x"))
    assert "not computed" in md


def test_markdown_long_lyrics_wrap():
    words = [{"start": float(i), "end": i + 0.5, "word": f"w{i}", "probability": 1} for i in range(20)]
    md = report.markdown(dict(A, description="x", lyrics={"text": "", "language": "en", "words": words}))
    assert md.count("- 0:0") + md.count("- 0:1") >= 3
