"""Rank several songs for a stated use with explicit scoring rules."""

import numpy as np

from .util import fmt_time

USES = ["narration", "promo", "focus", "cinematic"]
TITLES = {
    "narration": "narration bed", "promo": "energetic promo",
    "focus": "focus/study", "cinematic": "emotional/cinematic",
}  # fmt: skip
KEYWORDS = {
    "narration": [
        "narrat",
        "voiceover",
        "voice-over",
        "voice over",
        "background",
        "under",
        "podcast",
        "speech",
        "talk",
        "bed",
    ],
    "promo": ["promo", "energetic", "upbeat", "advert", "commercial", "hype", "workout", "high energy", "ad "],
    "focus": ["focus", "study", "concentrat", "lofi", "lo-fi", "reading", "work music", "coding"],
    "cinematic": ["emotional", "cinematic", "film", "epic", "dramatic", "movie", "trailer", "sad"],
}
RULES = {
    "narration": [
        "45%: talks-over score (how little the music crowds 300-3400 Hz and swings in level)",
        "20%: instrumental (1 minus the chance of sung vocals)",
        "15%: steady level (loudness swing of 4 dB or less is full marks, 16 dB or more is zero)",
        "10%: tempo at or below 110 BPM (zero at 150 BPM)",
        "10%: no build-ups or drops (each event costs a third)",
    ],
    "promo": [
        "25%: tempo (full marks at 118 BPM and up, zero at 90 BPM)",
        "20%: loudness (full at -10 LUFS or louder, zero at -22 LUFS)",
        "15%: danceability tag",
        "15%: has at least one build-up or drop",
        "10%: brightness (full at 3000 Hz centroid, zero at 1200 Hz)",
        "10%: major key",
        "5%: level swing of 8 dB or more (some punch)",
    ],
    "focus": [
        "30%: instrumental",
        "20%: steady level",
        "15%: tempo from 60 to 110 BPM (falls off outside)",
        "15%: talks-over score (little mid-range clutter)",
        "10%: no build-ups or drops",
        "10%: not bright (full below 1800 Hz centroid, zero at 3500 Hz)",
    ],
    "cinematic": [
        "20%: wide dynamics (full at a 14 dB level swing, zero at 4 dB)",
        "20%: mood tags such as emotional, epic, dramatic, film, sad, dark, inspiring",
        "15%: has at least one build-up",
        "15%: minor key",
        "15%: orchestral or piano-like instrument tags",
        "10%: tempo at or below 100 BPM",
        "5%: three or more sections",
    ],
}
MOODS = {
    "emotional",
    "epic",
    "dramatic",
    "film",
    "sad",
    "dark",
    "inspiring",
    "melancholic",
    "powerful",
    "heavy",
    "deep",
    "love",
}
ORCH = {"piano", "violin", "cello", "strings", "orchestra", "viola", "harp", "flute", "brass", "pad"}


def resolve_use(text):
    t = (text or "").lower()
    hits = {u: sum(k in t for k in KEYWORDS[u]) for u in USES}
    best = max(USES, key=lambda u: (hits[u], -USES.index(u)))
    if hits[best] == 0:
        return "narration", (
            f'The use "{text}" did not match a known use, so this ranks for a narration bed. '
            "Known uses: narration bed, energetic promo, focus/study, emotional/cinematic."
        )
    return best, None


def _ramp(x, zero, full):
    return float(np.clip((x - zero) / (full - zero), 0, 1))


def _voice_prob(a):
    return a["tags"]["vocal"]["voice_probability"] if a.get("tags") else 0.5


def _events(a, kinds=("build-up", "drop")):
    return sum(e["type"] in kinds for e in a["events"])


def score(a, use):
    """Return (0-100 score, list of reason strings), following RULES[use]."""
    swing = a["dynamics"]["rms_range_db"]
    bpm = a["tempo"]["bpm"]
    steady = _ramp(-swing, -16, -4)
    instr = 1 - _voice_prob(a)
    lufs = a["loudness"]["integrated_lufs"]
    bright = a["brightness"]["mean_hz"]
    talks = a["voice_band"]["talks_over_score"] / 100
    ev = _events(a)
    if use == "narration":
        parts = [
            (0.45, talks, f"talks-over score {a['voice_band']['talks_over_score']}/100"),
            (0.20, instr, f"{instr * 100:.0f}% likely instrumental"),
            (0.15, steady, f"level swing {swing:.0f} dB"),
            (0.10, _ramp(-bpm, -150, -110), f"{bpm:.0f} BPM"),
            (0.10, max(0.0, 1 - ev / 3), f"{ev} build-up/drop event(s)"),
        ]
    elif use == "promo":
        dance = a["tags"]["danceability"]["score"] if a.get("tags") else 0.5
        parts = [
            (0.25, _ramp(bpm, 90, 118), f"{bpm:.0f} BPM"),
            (0.20, _ramp(lufs, -22, -10), f"{lufs:.1f} LUFS"),
            (0.15, dance, f"danceability {dance:.2f}"),
            (0.15, 1.0 if ev else 0.0, f"{ev} build-up/drop event(s)"),
            (0.10, _ramp(bright, 1200, 3000), f"brightness {bright:.0f} Hz"),
            (0.10, 1.0 if a["key"]["mode"] == "major" else 0.0, f"key {a['key']['name']}"),
            (0.05, 1.0 if swing >= 8 else 0.0, f"level swing {swing:.0f} dB"),
        ]
    elif use == "focus":
        tempo_fit = 1.0 if 60 <= bpm <= 110 else (_ramp(bpm, 30, 60) if bpm < 60 else _ramp(-bpm, -150, -110))
        parts = [
            (0.30, instr, f"{instr * 100:.0f}% likely instrumental"),
            (0.20, steady, f"level swing {swing:.0f} dB"),
            (0.15, tempo_fit, f"{bpm:.0f} BPM"),
            (0.15, talks, f"talks-over score {a['voice_band']['talks_over_score']}/100"),
            (0.10, max(0.0, 1 - ev / 3), f"{ev} build-up/drop event(s)"),
            (0.10, _ramp(-bright, -3500, -1800), f"brightness {bright:.0f} Hz"),
        ]
    else:
        moods = [m for m in (a["tags"]["mood"] if a.get("tags") else []) if m["label"] in MOODS]
        mood_pts = min(1.0, sum(m["score"] for m in moods) / 0.8)
        inst = [i for i in (a["tags"]["instruments"] if a.get("tags") else []) if i["label"] in ORCH]
        inst_pts = min(1.0, sum(i["score"] for i in inst) / 0.6)
        parts = [
            (0.20, _ramp(swing, 4, 14), f"level swing {swing:.0f} dB"),
            (0.20, mood_pts, "mood tags: " + (", ".join(m["label"] for m in moods) or "none matching")),
            (0.15, 1.0 if _events(a, ("build-up",)) else 0.0, f"{_events(a, ('build-up',))} build-up(s)"),
            (0.15, 1.0 if a["key"]["mode"] == "minor" else 0.0, f"key {a['key']['name']}"),
            (0.15, inst_pts, "instrument tags: " + (", ".join(i["label"] for i in inst) or "none matching")),
            (0.10, _ramp(-bpm, -140, -100) if bpm else 0.0, f"{bpm:.0f} BPM"),
            (0.05, 1.0 if len(a["sections"]) >= 3 else 0.0, f"{len(a['sections'])} sections"),
        ]
    total = 100 * sum(w * v for w, v, _ in parts)
    good = [f"{t}" for w, v, t in sorted(parts, key=lambda p: -p[0] * p[1]) if v >= 0.6][:2]
    bad = [f"{t}" for w, v, t in sorted(parts, key=lambda p: -p[0] * (1 - p[1])) if v < 0.4][:2]
    reasons = []
    if good:
        reasons.append("helps: " + "; ".join(good))
    if bad:
        reasons.append("hurts: " + "; ".join(bad))
    return int(round(total)), reasons or ["middle of the road on every rule"]


def summary_line(a):
    tg = a.get("tags")
    kind = f"{tg['vocal']['label']}, {tg['genre'][0]['label']}" if tg else "no tags"
    return (
        f"{a['file']} | {fmt_time(a['duration_s'])} | {a['tempo']['bpm']:.0f} BPM | {a['key']['name']} | "
        f"{a['loudness']['integrated_lufs']:.1f} LUFS | talks-over {a['voice_band']['talks_over_score']}/100 | {kind}"
    )


def rank(analyses, use_text):
    use, note = resolve_use(use_text)
    rows = []
    for name, a in analyses.items():
        s, reasons = score(a, use)
        rows.append({"file": name, "score": s, "reason": "; ".join(reasons), "summary": summary_line(a),
                     "tempo_bpm": a["tempo"]["bpm"], "key": a["key"]["name"],
                     "lufs": a["loudness"]["integrated_lufs"], "talks_over": a["voice_band"]["talks_over_score"],
                     "duration_s": a["duration_s"]})  # fmt: skip
    rows.sort(key=lambda r: -r["score"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return {"use": use, "use_title": TITLES[use], "use_text": use_text, "use_note": note,
            "rules": RULES[use], "ranking": rows}  # fmt: skip


def markdown(r):
    L = [f"# Comparison for: {r['use_title']}", ""]
    if r["use_note"]:
        L += [r["use_note"], ""]
    L += ["| Rank | File | Score | BPM | Key | LUFS | Talks-over | Why |", "|---|---|---|---|---|---|---|---|"]
    for x in r["ranking"]:
        L.append(
            f"| {x['rank']} | {x['file']} | {x['score']} | {x['tempo_bpm']:.0f} | {x['key']} | "
            f"{x['lufs']:.1f} | {x['talks_over']} | {x['reason']} |"
        )
    L += ["", "Scoring rules used:", ""] + [f"- {x}" for x in r["rules"]]
    L += ["", "_Scores come from analysis, not from listening._", ""]
    return "\n".join(L)
