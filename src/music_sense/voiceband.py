"""Energy in the speech band (300-3400 Hz) and a 0-100 talks-over-ability score."""

import librosa
import numpy as np

LO, HI = 300.0, 3400.0
N_FFT = 2048


def _power_spec(y, sr, hop):
    s = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    return s, (freqs >= LO) & (freqs <= HI)


def band_level_db(y, sr, hop_s=1.0):
    """Speech-band level in dB for each hop_s block (mean power), used by fit."""
    s, band = _power_spec(y, sr, hop=512)
    p = s[band].sum(axis=0)
    per = max(1, int(round(hop_s * sr / 512)))
    n = max(1, len(p) // per)
    blocks = p[: n * per].reshape(n, per).mean(axis=1) if len(p) >= per else np.array([p.mean()])
    return 10 * np.log10(blocks + 1e-12)


def analyze(y, sr, has_vocals=False):
    hop = sr // 4
    s, band = _power_spec(y, sr, hop)
    total = s.sum(axis=0)
    inband = s[band].sum(axis=0)
    per = 4
    n = len(total) // per
    if n == 0 or total.sum() <= 1e-9:
        share_curve = [0.0] * max(1, int(np.ceil(len(y) / sr)))
        mean_share = 0.0
        db = np.full(max(1, len(share_curve)), -90.0)
    else:
        t = total[: n * per].reshape(n, per).sum(axis=1)
        b = inband[: n * per].reshape(n, per).sum(axis=1)
        share = b / (t + 1e-12)
        share_curve = [round(float(v), 3) for v in share]
        mean_share = float(b.sum() / (t.sum() + 1e-12))
        db = 10 * np.log10(t / per + 1e-12)
    swing = float(np.percentile(db, 95) - np.percentile(db, 5)) if len(db) > 2 else 0.0
    quiet_gate = np.abs(np.diff(db)) if len(db) > 1 else np.array([0.0])
    jumps = int(np.sum(quiet_gate > 6.0))

    band_pen = float(np.clip((mean_share - 0.15) / 0.6, 0, 1))
    swing_pen = float(np.clip((swing - 6.0) / 24.0, 0, 1))
    vocal_pen = 1.0 if has_vocals else 0.0
    jump_pen = float(np.clip(jumps / 6.0, 0, 1))
    score = 100 * (1 - 0.40 * band_pen - 0.25 * swing_pen - 0.20 * vocal_pen - 0.15 * jump_pen)
    reasons = [
        f"{mean_share * 100:.0f}% of the energy sits in the speech band (300-3400 Hz); "
        + ("this competes with a voice." if band_pen > 0.5 else "this leaves room for a voice."),
        f"Level moves by about {swing:.0f} dB between quiet and loud parts; "
        + ("big swings can cover words." if swing_pen > 0.4 else "steady level is easy to sit under."),
    ]
    if has_vocals:
        reasons.append("Sung vocals compete with a narrator for the same words-and-melody space.")
    if jumps:
        reasons.append(f"{jumps} sudden level jump(s) above 6 dB could surprise a mix.")
    return {
        "share_curve": share_curve,
        "mean_share": round(mean_share, 3),
        "talks_over_score": int(round(max(0.0, min(100.0, score)))),
        "reasons": reasons,
    }
