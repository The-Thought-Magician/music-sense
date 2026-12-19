"""Sections from self-similarity novelty, repeat labels, roles, build-ups and drops."""

import librosa
import numpy as np
from scipy.signal import find_peaks

HOP = 2048
BLOCK = 5 * HOP / 22050  # seconds per feature block at the analysis rate
KERNEL = 8  # blocks on each side of the checkerboard kernel
MIN_GAP = 7.0  # seconds between boundaries
SAME = 0.90  # cosine similarity above which two sections share a label


def _features(y, sr):
    hop = HOP
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=2048, hop_length=hop)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=2048, hop_length=hop, tuning=0.0)
    f = np.vstack([mfcc[1:], chroma * 3])
    per = 5
    n = f.shape[1] // per
    f = f[:, : n * per].reshape(f.shape[0], n, per).mean(axis=2)
    f = (f - f.mean(axis=1, keepdims=True)) / (f.std(axis=1, keepdims=True) + 1e-6)
    return f.T  # (blocks, dims)


def _novelty(f):
    norm = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    ssm = norm @ norm.T
    k = KERNEL
    sign = np.ones((2 * k, 2 * k))
    sign[:k, k:] = -1
    sign[k:, :k] = -1
    padded = np.pad(ssm, k, mode="edge")
    nov = np.array([np.sum(padded[i : i + 2 * k, i : i + 2 * k] * sign) for i in range(len(f))])
    return np.maximum(nov, 0) / (2 * k)


def _snap(t, grid):
    if not len(grid):
        return t
    g = np.asarray(grid)
    i = int(np.argmin(np.abs(g - t)))
    return float(g[i]) if abs(g[i] - t) <= 2.5 else t


def _label(vectors):
    labels, reps = [], []
    for v in vectors:
        v = v / (np.linalg.norm(v) + 1e-9)
        for i, r in enumerate(reps):
            if float(v @ r) >= SAME:
                labels.append(i)
                break
        else:
            reps.append(v)
            labels.append(len(reps) - 1)
    return labels


def _roles(labels, energies, durations):
    n = len(labels)
    if n == 1:
        return ["section"]
    counts = {lab: labels.count(lab) for lab in labels}
    repeated = [lab for lab in counts if counts[lab] > 1]
    chorus = None
    if repeated:
        chorus = max(repeated, key=lambda lab: np.mean([e for l_, e in zip(labels, energies, strict=True) if l_ == lab]))
    total = sum(durations)
    roles = []
    for i, lab in enumerate(labels):
        if i == 0 and counts[lab] == 1 and durations[i] <= 0.3 * total:
            roles.append("intro-like")
        elif i == 0 and counts[lab] > 1 and lab != chorus and i == 0:
            roles.append("intro-like")
        elif i == n - 1 and counts[lab] == 1 and durations[i] <= 0.3 * total:
            roles.append("outro-like")
        elif lab == chorus:
            roles.append("chorus-like")
        elif counts[lab] > 1:
            roles.append("verse-like")
        else:
            roles.append("bridge-like")
    return roles


def analyze(y, sr, beat_times, downbeat_times):
    duration = len(y) / sr
    f = _features(y, sr)
    grid = downbeat_times if len(downbeat_times) else beat_times
    cuts = []
    if len(f) >= 2 * KERNEL:
        nov = _novelty(f)
        peaks, _ = find_peaks(nov, distance=int(MIN_GAP / BLOCK), height=max(nov.mean() + 0.6 * nov.std(), 0.15 * nov.max()))
        for p in peaks:
            t = _snap(p * BLOCK, grid)
            if MIN_GAP / 2 < t < duration - MIN_GAP / 2:
                cuts.append(t)
    edges = [0.0, *sorted(cuts), duration]
    vecs, energies = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        i, j = int(a / BLOCK), max(int(a / BLOCK) + 1, int(b / BLOCK))
        vecs.append(f[i:j].mean(axis=0))
        seg = y[int(a * sr) : int(b * sr)]
        energies.append(10 * np.log10(np.mean(seg**2) + 1e-12))
    labels = _label(vecs)
    durations = [b - a for a, b in zip(edges[:-1], edges[1:], strict=True)]
    roles = _roles(labels, energies, durations)
    sections = [
        {
            "start": round(a, 2), "end": round(b, 2), "label": chr(ord("A") + lab),
            "role": role, "energy_db": round(float(e), 1),
        }  # fmt: skip
        for (a, b), lab, role, e in zip(zip(edges[:-1], edges[1:], strict=True), labels, roles, energies, strict=True)
    ]
    return {"sections": sections, "boundaries": [round(c, 2) for c in sorted(cuts)]}


def detect_events(energy_db, boundaries, min_rise=3.0, min_len=4):
    """Build-ups (sustained rise) and drops (sudden jump up after it or at a boundary)."""
    e = np.asarray(energy_db, dtype=float)
    events = []
    if len(e) < min_len + 2:
        return events
    smooth = np.convolve(np.pad(e, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    d = np.diff(smooth)
    i, n = 0, len(d)
    while i < n:
        if d[i] > 0.4:
            j = i
            while j + 1 < n and d[j + 1] > 0.1:
                j += 1
            if j - i + 1 >= min_len and smooth[j + 1] - smooth[i] >= min_rise * 2:
                events.append({"type": "build-up", "start": float(i), "end": float(j + 1)})
            i = j + 1
        else:
            i += 1
    for b in boundaries:
        k = int(round(b))
        if 2 <= k <= len(e) - 2:
            jump = e[k : k + 2].mean() - e[k - 2 : k].mean()
            if jump >= 4.0:
                events.append({"type": "drop", "start": float(b), "end": float(b) + 2.0})
    for ev in list(events):
        if ev["type"] == "build-up":
            k = int(ev["end"])
            if k + 1 < len(e) and e[k + 1] - e[k - 1] >= 4.0 and not any(
                x["type"] == "drop" and abs(x["start"] - ev["end"]) < 3 for x in events
            ):
                events.append({"type": "drop", "start": ev["end"], "end": ev["end"] + 2.0})
    return sorted(events, key=lambda x: x["start"])
