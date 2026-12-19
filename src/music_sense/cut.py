"""Cut or loop a song to a length, on bar and phrase boundaries."""

from pathlib import Path

import numpy as np

from . import audio, core
from .util import fmt_time

SR = 44100
MIN_FADE = 1.5


def _bars(a):
    downs = list(a["downbeat_times"]) or list(a["beat_times"])
    if len(downs) >= 2:
        bar = float(np.median(np.diff(downs)))
    else:
        bar = 4 * 60.0 / a["tempo"]["bpm"] if a["tempo"]["bpm"] else 2.0
    return downs, bar


def _trim_fade(downs, start, end, bar):
    """Pick the bar (preferably phrase) boundary where the fade begins."""
    cands = [d for d in downs if start + (end - start) * 0.5 <= d <= end - MIN_FADE]
    if not cands:
        return max(start, end - max(MIN_FADE, bar)), False
    best = max(cands)
    phrase = [d for i, d in enumerate(downs) if (d - downs[0]) >= 0 and downs.index(d) % 4 == 0 and d in cands]
    if phrase and best - max(phrase) <= bar * 1.01:
        return max(phrase), True
    return best, False


def plan(a, to_sec, loop=False):
    dur = float(a["duration_s"])
    downs, bar = _bars(a)
    notes = []
    if not downs:
        notes.append("No beats were found, so the cut is not beat-aligned.")
    first = float(downs[0]) if downs else 0.0
    start = first if first <= 1.5 * bar else 0.0
    if start == 0.0 and first > 0:
        notes.append(f"The song has a {first:.0f} s lead-in before its first bar; the cut keeps it.")
    if dur - start >= to_sec:
        end = start + to_sec
        fade_abs, phrase = _trim_fade(downs, start, end, bar) if downs else (end - 2.0, False)
        if downs:
            notes.append("Fade starts on a phrase boundary." if phrase else "Fade starts on a bar boundary.")
        return {
            "mode": "trim", "requested_s": to_sec, "input_s": dur, "output_s": float(to_sec),
            "start_s": start, "fade_start_s": round(fade_abs - start, 3),
            "fade_s": round(end - fade_abs, 3), "notes": notes,
        }  # fmt: skip
    if not loop:
        fade_abs, _ = _trim_fade(downs, start, dur, bar) if downs else (dur - 2.0, False)
        notes.append(f"The song is {dur:.0f} s, shorter than {to_sec:.0f} s. Add --loop to extend it.")
        return {
            "mode": "short", "requested_s": to_sec, "input_s": dur, "output_s": round(dur - start, 3),
            "start_s": start, "fade_start_s": round(fade_abs - start, 3),
            "fade_s": round(dur - fade_abs, 3), "notes": notes,
        }  # fmt: skip
    beat = 60.0 / a["tempo"]["bpm"] if a["tempo"]["bpm"] else 0.5
    cf = float(np.clip(beat, 0.1, 1.0))
    limit = dur - cf - 0.05
    b = None
    if downs:
        secs = [s["start"] for s in a["sections"][1:]]
        snapped = [min(downs, key=lambda d: abs(d - s)) for s in secs]
        ok = [d for d in snapped if first + 4 * bar <= d <= limit]
        if ok:
            b, kind = max(ok), "section boundary"
        else:
            phr = [d for i, d in enumerate(downs) if i % 4 == 0 and first + 4 * bar <= d <= limit]
            ok = phr or [d for d in downs if first + 4 * bar <= d <= limit]
            if ok:
                b, kind = max(ok), "phrase boundary" if phr else "bar boundary"
    if b is None:
        b, kind = limit, "end of the file (no usable boundary)"
        first = start = 0.0
        notes.append("No beat grid found, so the loop seam is only cross-faded.")
    first_len = b - start
    length = b - first
    repeats = 1 + int(np.ceil(max(0.0, to_sec - first_len) / length))
    notes.append(f"Loop ends on a {kind}; seams are cross-faded over {cf:.2f} s.")
    # fade-out: last bar boundary in output time at least MIN_FADE before the end
    outs = [d - start for d in downs if start <= d <= b]
    for k in range(1, repeats):
        base = first_len + (k - 1) * length
        outs += [base + (d - first) for d in downs if first <= d <= b]
    cands = [t for t in outs if to_sec * 0.5 <= t <= to_sec - MIN_FADE]
    fade_out = max(cands) if cands else max(0.0, to_sec - 2.0)
    return {
        "mode": "loop", "requested_s": to_sec, "input_s": dur, "output_s": float(to_sec),
        "start_s": start, "fade_start_s": round(fade_out, 3), "fade_s": round(to_sec - fade_out, 3),
        "loop": {"start_s": first, "end_s": float(b), "repeats": repeats, "crossfade_s": round(cf, 3)},
        "notes": notes,
    }  # fmt: skip


def _fade(n):
    return 0.5 * (1 + np.cos(np.pi * np.arange(n) / max(1, n - 1)))


def render(x, sr, p):
    """Build the audio for a plan. x has shape (channels, n)."""
    if p["mode"] in ("trim", "short"):
        s = int(round(p["start_s"] * sr))
        n = int(round(p["output_s"] * sr))
        out = x[:, s : s + n].copy()
    else:
        lp = p["loop"]
        s = int(round(p["start_s"] * sr))
        a, b = int(round(lp["start_s"] * sr)), int(round(lp["end_s"] * sr))
        cf = min(int(round(lp["crossfade_s"] * sr)), x.shape[1] - b)
        total = int(round(p["output_s"] * sr))
        length, first_len = b - a, b - s
        out = np.zeros((x.shape[0], total + length + 2 * cf), np.float32)
        up, down = np.sqrt(1 - _fade(cf)), np.sqrt(_fade(cf))  # equal-power in and out
        for i in range(lp["repeats"]):
            unit = x[:, (s if i == 0 else a) : b + cf].copy()
            if i > 0:
                unit[:, :cf] *= up
            if i < lp["repeats"] - 1:
                unit[:, -cf:] *= down
            pos = 0 if i == 0 else first_len + (i - 1) * length
            seg = unit[:, : out.shape[1] - pos]
            out[:, pos : pos + seg.shape[1]] += seg
        out = out[:, :total]
    fs = int(round(p["fade_start_s"] * sr))
    n = out.shape[1]
    if fs < n:
        out[:, fs:] *= _fade(n - fs)
    return out


def describe_plan(p):
    lines = [
        f"Mode: {p['mode']}. Input {fmt_time(p['input_s'])}, requested {p['requested_s']:.1f} s, output {p['output_s']:.1f} s.",
        f"Start at {fmt_time(p['start_s'])} ({p['start_s']:.2f} s). Fade-out begins {p['fade_start_s']:.2f} s into the output and lasts {p['fade_s']:.2f} s.",
    ]
    if p["mode"] == "loop":
        lp = p["loop"]
        lines.append(
            f"Loop {lp['start_s']:.2f}-{lp['end_s']:.2f} s, repeated {lp['repeats']} time(s), "
            f"cross-fade {lp['crossfade_s']:.2f} s."
        )
    lines += p["notes"]
    return "\n".join(lines)


def cut_file(path, to_sec, out, loop, services, analysis=None):
    path = Path(path)
    a = analysis or core.get_analysis(path, services=services, tags=False)
    p = plan(a, to_sec, loop)
    x = audio.decode(path, sr=SR, channels=2)
    y = render(x, SR, p)
    dest = Path(out) if out else Path(f"{path.stem}-{to_sec:g}s.wav")
    audio.encode(dest, y, SR)
    return {**p, "file": str(dest), "plan_text": describe_plan(p)}
