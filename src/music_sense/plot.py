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
    gs = GridSpec(len(ratios), 1, height_ratios=ratios, hspace=0.55, left=0.06, right=0.985, top=0.89, bottom=0.04)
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
    ax.axhspan(
        int(np.argmin(np.abs(freqs - 300))), int(np.argmin(np.abs(freqs - 3400))), fill=False, ec="cyan", lw=1.2, ls=":"
    )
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
        ax.text(ev["end"], 0.05, ev["type"], transform=ax.get_xaxis_transform(), fontsize=13, ha="left")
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
    for s in a["sections"]:
        ax.axvspan(s["start"], s["end"], color=PALETTE[ord(s["label"]) % len(PALETTE)], alpha=0.5, ec="black")
        ax.text(
            (s["start"] + s["end"]) / 2,
            0.5,
            f"{s['label']}\n{s['role'].replace('-like', '')}",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
        )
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


def render_fit(r, music_name, voice_name, out):
    step = r["time_step_s"]
    t = np.arange(len(r["music_band_db"])) * step
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    gs = GridSpec(3, 1, height_ratios=[3, 2.4, 1.2], hspace=0.5, left=0.06, right=0.985, top=0.86, bottom=0.05)
    score = "n/a" if r["score"] is None else f"{r['score']}/100"
    fig.text(0.01, 0.985, f"Fit: {music_name} under {voice_name}", fontsize=24, fontweight="bold", va="top")
    gain = "n/a" if r["recommended_music_gain_db"] is None else f"{r['recommended_music_gain_db']:+.1f} dB"
    fig.text(
        0.01,
        0.95,
        f"score {score}   |   recommended music gain {gain}   |   voice speaks {r['voice_active_s']:.0f} s   |   {r['verdict']}",
        fontsize=16,
        va="top",
    )
    if r["ducking"]:
        d = r["ducking"]
        fig.text(
            0.01,
            0.915,
            f"sidechaincompress threshold={d['threshold']} ratio={d['ratio']} attack={d['attack_ms']:.0f} ms release={d['release_ms']} ms",
            fontsize=15,
            va="top",
        )
    dur = t[-1] + step if len(t) else 1
    act = np.array(r["voice_active"], bool)

    def shade(ax):
        for a, b in _active_runs(act):
            ax.axvspan(a * step, b * step, color="#54a24b", alpha=0.18, lw=0)

    ax = fig.add_subplot(gs[0])
    shade(ax)
    ax.plot(t, r["music_band_db"], color="#f58518", lw=2, label="music, speech band (300-3400 Hz)")
    ax.plot(t, r["voice_band_db"], color="#4c78a8", lw=2, label="voice, speech band")
    ax.set_ylabel("dB")
    ax.legend(loc="upper right")
    ax.set_title("Speech-band level (green = voice speaking)")
    _tick_axis(ax, dur)

    ax = fig.add_subplot(gs[1])
    shade(ax)
    diff = np.array(r["music_band_db"]) - np.array(r["voice_band_db"])
    if r["recommended_music_gain_db"] is not None:
        ax.plot(t, diff, color="#999999", lw=1.2, label="music minus voice at unity gain")
        ax.plot(t, diff + r["recommended_music_gain_db"], color="#e45756", lw=2, label="after recommended gain")
        ax.axhline(
            -r["ratio_db"], color="black", ls="--", lw=1.4, label=f"target: music {r['ratio_db']:.0f} dB under voice"
        )
        for s in r["swells"]:
            ax.axvline(s["time"], color="#b279a2", lw=3, alpha=0.7)
            ax.text(s["time"], ax.get_ylim()[1], f" swell +{s['rise_db']:.0f} dB", rotation=90, va="top", fontsize=13)
        ax.legend(loc="upper right")
    ax.set_ylabel("dB")
    ax.set_title("Clash: where the music is loud compared with the voice (above the dashed line = too loud)")
    _tick_axis(ax, dur)

    ax = fig.add_subplot(gs[2])
    ax.fill_between(t, act.astype(float), color="#54a24b", step="post")
    ax.set_yticks([])
    ax.set_title("Voice activity")
    _tick_axis(ax, dur)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def _active_runs(act):
    runs, i = [], 0
    while i < len(act):
        if act[i]:
            j = i
            while j + 1 < len(act) and act[j + 1]:
                j += 1
            runs.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return runs


def render_compare(r, analyses, out):
    rows = r["ranking"]
    n = len(rows)
    height = max(14.0, 3.0 + 2.6 * n)
    fig = plt.figure(figsize=(W, height), dpi=DPI)
    gs = GridSpec(n, 2, width_ratios=[1, 2.4], hspace=0.7, wspace=0.12, left=0.04, right=0.985,
                  top=1 - 2.2 / height, bottom=0.04)  # fmt: skip
    fig.text(0.01, 1 - 0.3 / height, f"Compared for: {r['use_title']}", fontsize=26, fontweight="bold", va="top")
    if r["use_note"]:
        fig.text(0.01, 1 - 1.0 / height, r["use_note"][:150], fontsize=14, va="top")
    for i, row in enumerate(rows):
        a = analyses[row["file"]]
        ax = fig.add_subplot(gs[i, 0])
        ax.axis("off")
        ax.barh([0], [row["score"]], color="#54a24b" if i == 0 else "#4c78a8", height=0.35)
        ax.barh([0], [100 - row["score"]], left=[row["score"]], color="#eeeeee", height=0.35)
        ax.set_xlim(0, 100)
        ax.set_ylim(-1.6, 1.0)
        ax.text(0, 0.75, f"#{row['rank']}  {row['file'][:34]}", fontsize=16, fontweight="bold", va="center")
        ax.text(
            row["score"] / 2,
            0,
            f"{row['score']}",
            ha="center",
            va="center",
            color="white",
            fontsize=17,
            fontweight="bold",
        )
        ax.text(
            0,
            -0.55,
            f"{a['tempo']['bpm']:.0f} BPM | {a['key']['name']} | {a['loudness']['integrated_lufs']:.1f} LUFS",
            fontsize=13,
            va="center",
        )
        ax.text(
            0,
            -0.95,
            f"talks-over {a['voice_band']['talks_over_score']}/100 | {a['tags']['vocal']['label'] if a.get('tags') else 'no tags'}",
            fontsize=13,
            va="center",
        )
        ax.text(0, -1.35, row["reason"][:70], fontsize=11.5, va="center")
        ax2 = fig.add_subplot(gs[i, 1])
        e = np.array(a["energy_curve_db"])
        ax2.plot(np.arange(len(e)) + 0.5, e, color="#f58518", lw=2)
        ax2.set_ylabel("dB")
        ax3 = ax2.twinx()
        ax3.fill_between(
            np.arange(len(a["voice_band"]["share_curve"])) + 0.5,
            np.array(a["voice_band"]["share_curve"]) * 100,
            color="#b279a2",
            alpha=0.3,
        )
        ax3.set_ylim(0, 100)
        ax3.set_ylabel("speech band %")
        _boundaries(ax2, a["sections"])
        _tick_axis(ax2, a["duration_s"])
        ax2.set_title("energy (orange) and speech-band share (purple); dashed = sections", fontsize=13)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
