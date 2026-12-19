import copy

import pytest

from music_sense import compare
from test_describe_report import A


def song(**kw):
    a = copy.deepcopy(A)
    for k, v in kw.items():
        a[k] = v
    return a


CALM = song(
    file="calm.mp3",
    tempo={"bpm": 70.0, "confidence": 0.8},
    events=[],
    dynamics={"crest_db": 10, "rms_range_db": 3.0, "label": "very steady"},
    voice_band={"mean_share": 0.2, "share_curve": [0.2] * 10, "talks_over_score": 90, "reasons": ["x"]},
    brightness={"mean_hz": 1200.0, "label": "dark"},
    loudness={"integrated_lufs": -24.0, "loudness_range_lu": 2.0, "true_peak_db": -6.0},
)
HYPE = song(
    file="hype.mp3",
    tempo={"bpm": 128.0, "confidence": 0.9},
    dynamics={"crest_db": 8, "rms_range_db": 14.0, "label": "moderate"},
    voice_band={"mean_share": 0.7, "share_curve": [0.7] * 10, "talks_over_score": 25, "reasons": ["x"]},
    brightness={"mean_hz": 3500.0, "label": "bright"},
    loudness={"integrated_lufs": -9.0, "loudness_range_lu": 7.0, "true_peak_db": -0.5},
    key={"name": "C major", "tonic": "C", "mode": "major", "confidence": 0.6},
    tags={
        **A["tags"],
        "vocal": {"label": "vocal", "score": 0.9, "voice_probability": 0.9},
        "danceability": {"score": 0.9},
    },
)
EPIC = song(
    file="epic.mp3",
    tempo={"bpm": 80.0, "confidence": 0.6},
    dynamics={"crest_db": 18, "rms_range_db": 18.0, "label": "wide"},
    loudness={"integrated_lufs": -18.0, "loudness_range_lu": 12.0, "true_peak_db": -1.0},
    tags={
        **A["tags"],
        "mood": [{"label": "epic", "score": 0.5}, {"label": "emotional", "score": 0.5}],
        "instruments": [{"label": "violin", "score": 0.6}, {"label": "piano", "score": 0.5}],
    },
    sections=A["sections"] + [{"start": 187, "end": 200, "label": "C", "role": "outro-like", "energy_db": -40}],
)


@pytest.mark.parametrize(
    "text,use,fallback",
    [
        ("calm background under narration", "narration", False),
        ("energetic promo video", "promo", False),
        ("focus music for studying", "focus", False),
        ("emotional cinematic scene", "cinematic", False),
        ("", "narration", True),
        ("something unrelated xyz", "narration", True),
    ],
)
def test_resolve_use(text, use, fallback):
    got, note = compare.resolve_use(text)
    assert got == use
    assert bool(note) == fallback
    if fallback:
        assert "narration" in note and "did not match" in note


def test_scores_rank_by_use():
    by = {
        u: sorted([("calm", CALM), ("hype", HYPE), ("epic", EPIC)], key=lambda p: -compare.score(p[1], u)[0])[0][0]
        for u in ("narration", "promo", "focus", "cinematic")
    }
    assert by["narration"] == "calm"
    assert by["promo"] == "hype"
    assert by["focus"] == "calm"
    assert by["cinematic"] == "epic"


def test_score_in_range_and_reasons():
    for u in compare.USES:
        s, reasons = compare.score(CALM, u)
        assert 0 <= s <= 100 and reasons and all(isinstance(r, str) for r in reasons)


def test_rules_documented():
    for u in compare.USES:
        assert compare.RULES[u]


def test_rank_table_json_md():
    r = compare.rank({"calm.mp3": CALM, "hype.mp3": HYPE, "epic.mp3": EPIC}, "calm background under narration")
    assert r["use"] == "narration" and r["use_note"] is None
    assert [x["file"] for x in r["ranking"]][0] == "calm.mp3"
    assert r["ranking"][0]["rank"] == 1 and r["ranking"][0]["reason"]
    md = compare.markdown(r)
    assert "| 1 |" in md and "calm.mp3" in md and "narration" in md
    assert md.count("\n|") >= 5


def test_rank_fallback_note_in_markdown():
    r = compare.rank({"calm.mp3": CALM}, "weird")
    assert "did not match" in compare.markdown(r)


def test_summary_line():
    line = compare.summary_line(CALM)
    assert "calm.mp3" in line and "70 BPM" in line and "-24.0 LUFS" in line and "instrumental" in line


def test_summary_line_without_tags():
    assert "no tags" in compare.summary_line(song(tags=None))
