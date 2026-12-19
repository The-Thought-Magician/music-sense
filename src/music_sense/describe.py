"""Plain-English description written from the measured numbers."""

from .util import fmt_ranges, fmt_time


def tempo_word(bpm):
    if bpm < 76:
        return "slow"
    if bpm < 108:
        return "moderate"
    if bpm < 140:
        return "upbeat"
    return "fast"


def _pct(x):
    return f"{round(x * 100)}%"


def describe(a):
    parts = []
    t, k, ls = a["tempo"], a["key"], a["loudness"]
    head = f"This is a {fmt_time(a['duration_s'])} piece"
    if t["bpm"] > 0:
        head += f" at about {t['bpm']:.0f} BPM ({tempo_word(t['bpm'])}"
        head += ", steady pulse)" if t["confidence"] >= 0.4 else ", pulse is loose)"
        head += f" in {a['time_signature']['guess']}"
    else:
        head += " with no clear pulse"
    parts.append(head + ".")
    if k["name"] != "unknown":
        qual = "" if k["confidence"] >= 0.3 else " (key estimate is uncertain)"
        parts.append(f"The key looks like {k['name']}{qual}.")
    parts.append(
        f"It measures {ls['integrated_lufs']:.1f} LUFS with a true peak of {ls['true_peak_db']:.1f} dB "
        f"and a loudness range of {ls['loudness_range_lu']:.1f} LU, so the level is {a['dynamics']['label']}. "
        f"The tone is {a['brightness']['label']} (average brightness {a['brightness']['mean_hz']:.0f} Hz)."
    )
    secs = a["sections"]
    if len(secs) > 1:
        shape = "-".join(s["label"] for s in secs)
        parts.append(f"It has {len(secs)} sections ({shape}).")
    ev = [e for e in a["events"] if e["type"] == "build-up"]
    dr = [e for e in a["events"] if e["type"] == "drop"]
    if ev:
        parts.append(f"There are {len(ev)} build-up(s), the first at {fmt_time(ev[0]['start'])}.")
    if dr:
        parts.append(f"There are {len(dr)} drop(s), the first at {fmt_time(dr[0]['start'])}.")
    tg = a.get("tags")
    if tg:
        g = ", ".join(x["label"] for x in tg["genre"][:3])
        m = ", ".join(x["label"] for x in tg["mood"][:3])
        i = ", ".join(x["label"] for x in tg["instruments"][:3])
        parts.append(f"The model tags suggest {g}; mood {m}; instruments {i}.")
        parts.append(f"It reads as {tg['vocal']['label']} ({_pct(tg['vocal']['score'])} sure).")
    else:
        parts.append("Tags were not computed.")
    st = a.get("stems")
    if st:
        v = st["vocals"]
        parts.append(
            f"Stem separation puts vocals at {_pct(v['energy_share'])} of the energy, present {fmt_ranges(v['present'])}."
        )
    ly = a.get("lyrics")
    if ly:
        parts.append(f"The vocal stem was transcribed into {len(ly['words'])} timed words.")
    vb = a["voice_band"]
    parts.append(
        f"Under a narrator it scores {vb['talks_over_score']}/100 for talks-over-ability, "
        f"with {_pct(vb['mean_share'])} of its energy in the speech band."
    )
    parts.append("All of this comes from signal analysis and model tags, not from listening.")
    return " ".join(parts)
