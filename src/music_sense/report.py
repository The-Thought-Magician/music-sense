"""Markdown report for one analysis."""

from .util import fmt_ranges, fmt_time


def markdown(a):
    L = [f"# {a['file']}", "", a["description"], ""]
    t, k, ls, ts = a["tempo"], a["key"], a["loudness"], a["time_signature"]
    L += ["## Numbers", ""]
    L += [
        f"- Duration: {fmt_time(a['duration_s'])} ({a['duration_s']:.1f} s), sample rate {a['sample_rate']} Hz",
        f"- Tempo: {t['bpm']:.1f} BPM (confidence {t['confidence']:.2f}), {len(a['beat_times'])} beats found",
        f"- Time signature guess: {ts['guess']} (confidence {ts['confidence']:.2f})",
        f"- Key: {k['name']} (confidence {k['confidence']:.2f})",
        f"- Integrated loudness: {ls['integrated_lufs']:.1f} LUFS; loudness range {ls['loudness_range_lu']:.1f} LU; true peak {ls['true_peak_db']:.1f} dB",
        f"- Brightness: {a['brightness']['mean_hz']:.0f} Hz average ({a['brightness']['label']})",
        f"- Dynamics: crest {a['dynamics']['crest_db']:.1f} dB, level swing {a['dynamics']['rms_range_db']:.1f} dB ({a['dynamics']['label']})",
        "",
        "## Sections",
        "",
        "| Start | End | Label | Role | Level (dB) |",
        "|---|---|---|---|---|",
    ]  # fmt: skip
    for s in a["sections"]:
        L.append(f"| {fmt_time(s['start'])} | {fmt_time(s['end'])} | {s['label']} | {s['role']} | {s['energy_db']} |")
    if a["events"]:
        L += ["", "Events:", ""]
        L += [f"- {e['type']} at {fmt_time(e['start'])}-{fmt_time(e['end'])}" for e in a["events"]]
    vb = a["voice_band"]
    L += [
        "",
        "## Talks-over-ability",
        "",
        f"Score: {vb['talks_over_score']}/100. Speech-band share: {vb['mean_share'] * 100:.0f}%.",
        "",
    ]
    L += [f"- {r}" for r in vb["reasons"]]
    L += ["", "## Tags", ""]
    tg = a.get("tags")
    if tg:
        for name, key in (("Genre", "genre"), ("Mood", "mood"), ("Instruments", "instruments")):
            L.append(f"- {name}: " + ", ".join(f"{x['label']} ({x['score']:.2f})" for x in tg[key]))
        L.append(f"- Vocal: {tg['vocal']['label']} ({tg['vocal']['score']:.2f})")
        L.append(f"- Danceability: {tg['danceability']['score']:.2f}")
    else:
        L.append("Tags were not computed.")
    st = a.get("stems")
    if st:
        L += ["", "## Stems", "", "| Stem | Share of energy | Present |", "|---|---|---|"]
        for name, s in st.items():
            L.append(f"| {name} | {s['energy_share'] * 100:.0f}% | {fmt_ranges(s['present'])} |")
    ly = a.get("lyrics")
    if ly:
        L += ["", "## Lyrics", "", f"Language: {ly['language']}. Words with start times:", ""]
        line, start = [], None
        for w in ly["words"]:
            if start is None:
                start = w["start"]
            line.append(w["word"])
            if len(line) >= 8:
                L.append(f"- {fmt_time(start)} {' '.join(line)}")
                line, start = [], None
        if line:
            L.append(f"- {fmt_time(start)} {' '.join(line)}")
    L += ["", "_Made from analysis, not from listening._", ""]
    return "\n".join(L)
