"""PNG figures meant to be read by an AI image reader: big text, one image per command."""

import matplotlib

matplotlib.use("Agg")
import librosa  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from .util import fmt_time  # noqa: E402

W, H, DPI = 20, 14, 100
PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2", "#9d755d", "#bab0ac"]
STEM_COLORS = {"drums": "#f58518", "bass": "#54a24b", "other": "#4c78a8", "vocals": "#e45756"}
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold"})


def _tick_axis(ax, duration):
    step = 10 if duration <= 120 else 30 if duration <= 600 else 60
    ticks = np.arange(0, duration + 1, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_time(t) for t in ticks])
    ax.set_xlim(0, duration)


def _boundaries(ax, sections):
    for s in sections[1:]:
        ax.axvline(s["start"], color="black", lw=1.6, ls="--", alpha=0.8)


def _envelope(y, n=2000):
    k = max(1, len(y) // n)
    m = len(y) // k
    seg = y[: m * k].reshape(m, k)
    return seg.min(axis=1), seg.max(axis=1)


def _header(fig, a):
    k, t, ld = a["key"], a["tempo"], a["loudness"]
    fig.text(0.01, 0.985, a["file"], fontsize=24, fontweight="bold", va="top")
    line = (
        f"Key {k['name']}   |   {t['bpm']:.0f} BPM ({a['time_signature']['guess']})   |   "
        f"{ld['integrated_lufs']:.1f} LUFS   |   LRA {ld['loudness_range_lu']:.1f} LU   |   "
        f"peak {ld['true_peak_db']:.1f} dB   |   {fmt_time(a['duration_s'])}   |   "
        f"talks-over {a['voice_band']['talks_over_score']}/100"
    )
    fig.text(0.01, 0.955, line, fontsize=17, va="top")


def render_analysis(a, y, sr, out):
    stems = a.get("stems")
    n_stem = len(stems) if stems else 0
    dur = a["duration_s"]
    ratios = [2.2, 3.2, 2.2, 1.6, 0.9] + [1.1] * n_stem
    fig = plt.figure(figsize=(W, H + 1.8 * n_stem), dpi=DPI)
    gs = GridSpec(len(ratios), 1, height_ratios=ratios, hspace=0.55, left=0.06, right=0.985, top=0.925, bottom=0.04)
    _header(fig, a)

    ax = fig.add_subplot(gs[0])
    lo, hi = _envelope(y)
    t = np.linspace(0, len(y) / sr, len(lo))
    ax.fill_between(t, lo, hi, color="#4c78a8", lw=0)
    for b in a["beat_times"]:
        ax.axvline(b, color="#999999", lw=0.4, alpha=0.5)
    for b in a["downbeat_times"]:
        ax.axvline(b, color="#e45756", lw=0.9, alpha=0.6)
    _boundaries(ax, a["sections"])
    ax.set_title("Waveform (grey = beats, red = bar starts, dashed = section boundaries)")
    _tick_axis(ax, dur)

    ax = fig.add_subplot(gs[1])
    hop = max(512, int(len(y) / 2000))
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=hop, n_mels=128, fmax=10000)
    db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    freqs = librosa.mel_frequencies(n_mels=128, fmax=10000)
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma", extent=[0, len(y) / sr, 0, 128])
    marks = [100, 300, 1000, 3000, 8000]
    ax.set_yticks([int(np.argmin(np.abs(freqs - f))) for f in marks])
    ax.set_yticklabels([f"{f} Hz" for f in marks])
    ax.axhspan(int(np.argmin(np.abs(freqs - 300))), int(np.argmin(np.abs(freqs - 3400))), fill=False, ec="cyan", lw=1.2, ls=":")
    _boundaries(ax, a["sections"])
    ax.set_title("Spectrogram (log-spaced pitch axis; cyan dotted box = speech band 300-3400 Hz)")
    _tick_axis(ax, dur)

    ax = fig.add_subplot(gs[2])
    e = np.array(a["energy_curve_db"])
    ax.plot(np.arange(len(e)) + 0.5, e, color="#f58518", lw=2.2)
    ax.axhline(a["loudness"]["integrated_lufs"], color="black", lw=1.2, ls=":")
    ax.text(dur * 0.995, a["loudness"]["integrated_lufs"], " integrated", ha="right", va="bottom", fontsize=13)
    for ev in a["events"]:
        ax.axvspan(ev["start"], ev["end"], color="#54a24b" if ev["type"] == "build-up" else "#e45756", alpha=0.25)
        ax.text(ev["start"], ax.get_ylim()[1], ev["type"], fontsize=12, va="top", rotation=90)
    _boundaries(ax, a["sections"])
    ax.set_ylabel("dB (LUFS-ish)")
    ax.set_title("Energy per second (green = build-up, red = drop)")
    _tick_axis(ax, dur)

    ax = fig.add_subplot(gs[3])
    sc = np.array(a["voice_band"]["share_curve"]) * 100
    ax.fill_between(np.arange(len(sc)) + 0.5, sc, color="#b279a2", alpha=0.7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of energy")
    _boundaries(ax, a["sections"])
    ax.set_title(f"Speech-band overlap, 300-3400 Hz (mean {a['voice_band']['mean_share'] * 100:.0f}%)")
    _tick_axis(ax, dur)

    ax = fig.add_subplot(gs[4])
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for i, s in enumerate(a["sections"]):
        ax.axvspan(s["start"], s["end"], color=PALETTE[ord(s["label"]) % len(PALETTE)], alpha=0.5, ec="black")
        ax.text((s["start"] + s["end"]) / 2, 0.5, f"{s['label']}\n{s['role'].replace('-like', '')}", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_title("Sections (same letter = similar sound)")
    _tick_axis(ax, dur)

    for i, (name, s) in enumerate((stems or {}).items()):
        ax = fig.add_subplot(gs[5 + i])
        lv = np.array(s["level_db"])
        ax.fill_between(np.arange(len(lv)) + 0.5, lv, -90, color=STEM_COLORS.get(name, "#777"), alpha=0.8)
        ax.set_ylim(-70, 0)
        for r in s["present"]:
            ax.axvspan(r["start"], r["end"], color="#dddddd", alpha=0.35, zorder=0)
        ax.set_ylabel("dBFS")
        ax.set_title(f"Stem: {name} ({s['energy_share'] * 100:.0f}% of energy; shaded = present)")
        _tick_axis(ax, dur)

    fig.savefig(out, dpi=DPI)
    plt.close(fig)
