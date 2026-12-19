"""Deterministic synthetic audio for tests."""

import numpy as np
import soundfile as sf
from scipy import signal

SR = 22050


def note_freq(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def tone(midis, dur, sr=SR, amp=0.2, harmonics=3):
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for m in midis:
        f = note_freq(m)
        for h in range(1, harmonics + 1):
            y += np.sin(2 * np.pi * f * h * t) / h
    y *= amp / max(1, len(midis))
    return y.astype(np.float32)


def chords(progression, each, sr=SR, amp=0.3):
    return np.concatenate([tone(c, each, sr, amp) for c in progression])


C_MAJOR = [[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]]
A_MINOR = [[57, 60, 64], [62, 65, 69], [64, 68, 71], [57, 60, 64]]


def click_track(bpm, dur, sr=SR, accent_every=None, amp=0.8):
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm
    k = 0
    t = 0.0
    tt = np.arange(int(0.03 * sr)) / sr
    while t < dur - 0.05:
        a = amp
        if accent_every and k % accent_every != 0:
            a = amp * 0.35
        burst = a * np.sin(2 * np.pi * (1500 if k % (accent_every or 1) == 0 else 1000) * tt)
        burst *= np.exp(-tt * 120)
        i = int(t * sr)
        y[i : i + len(burst)] += burst[: n - i]
        k += 1
        t = k * period
    return y


def noise(dur, sr=SR, amp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(dur * sr)) * amp).astype(np.float32)


def noise_bursts(dur, sr=SR, burst=0.2, gap=0.8, amp=0.5):
    y = np.zeros(int(dur * sr), dtype=np.float32)
    n = noise(dur, sr, amp)
    t = 0.0
    while t < dur:
        i, j = int(t * sr), int(min(dur, t + burst) * sr)
        y[i:j] = n[i:j]
        t += burst + gap
    return y


def bandpass(y, lo, hi, sr=SR):
    sos = signal.butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return signal.sosfilt(sos, y).astype(np.float32)


def speech_like(dur, sr=SR, amp=0.3, pauses=((3.0, 4.0),), seed=1):
    """Band-limited noise with a 4 Hz syllable rhythm and silent pauses."""
    y = bandpass(noise(dur, sr, 1.0, seed), 300, 3400, sr)
    t = np.arange(len(y)) / sr
    y *= 0.5 * (1 + np.sin(2 * np.pi * 4 * t))
    for a, b in pauses:
        y[int(a * sr) : int(b * sr)] = 0
    y *= amp / max(1e-9, np.abs(y).max())
    return y.astype(np.float32)


def silence(dur, sr=SR):
    return np.zeros(int(dur * sr), dtype=np.float32)


def write_wav(path, y, sr=SR):
    sf.write(str(path), y, sr, subtype="FLOAT")
    return path
