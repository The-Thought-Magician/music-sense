"""Four-stem separation with an HTDemucs ONNX session, streamed in overlapping segments."""

import librosa
import numpy as np

SR = 44100
SEGMENT = 343980  # 7.8 s, the length the model was exported for
OVERLAP = 0.25
NAMES = ["drums", "bass", "other", "vocals"]
FLOOR_DB = -90.0
REL_DB = 25.0  # a stem counts as present within this many dB of the stem total
ABS_DB = -50.0


def separate(mix, session, on_chunk, overlap=OVERLAP):
    """Run the model over overlapping segments and cross-fade them.

    Calls on_chunk(stems (4, 2, m), start_sample) in order, once per finished region,
    so callers never hold more than one segment of output.
    """
    n = mix.shape[1]
    ref = mix.mean(axis=0)
    mean, std = float(ref.mean()), float(ref.std()) + 1e-8
    ov = int(SEGMENT * overlap)
    stride = SEGMENT - ov
    half = SEGMENT // 2
    weight = np.concatenate([np.arange(1, half + 1), np.arange(SEGMENT - half, 0, -1)]).astype(np.float32)
    acc = np.zeros((4, 2, SEGMENT), np.float32)
    wsum = np.zeros(SEGMENT, np.float32)
    start = 0
    while True:
        seg = mix[:, start : start + SEGMENT]
        x = np.zeros((1, 2, SEGMENT), np.float32)
        x[0, :, : seg.shape[1]] = (seg - mean) / std
        out = np.asarray(session.run(None, {"mix": x})[0], dtype=np.float32).reshape(4, 2, SEGMENT)
        out = out * std + mean
        acc += out * weight
        wsum += weight
        last = start + SEGMENT >= n
        emit = min(n - start, SEGMENT) if last else stride
        on_chunk(acc[:, :, :emit] / wsum[:emit], start)
        if last:
            return
        acc = np.concatenate([acc[:, :, stride:], np.zeros((4, 2, stride), np.float32)], axis=2)
        wsum = np.concatenate([wsum[stride:], np.zeros(stride, np.float32)])
        start += stride


def presence_ranges(present, max_gap=2, min_len=3):
    """Turn per-second booleans into [{'start','end'}] after bridging short gaps."""
    p = np.asarray(present, bool).copy()
    idx = np.flatnonzero(p)
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if 1 < b - a <= max_gap + 1:
            p[a:b] = True
    out, i = [], 0
    while i < len(p):
        if p[i]:
            j = i
            while j + 1 < len(p) and p[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append({"start": float(i), "end": float(j + 1)})
            i = j + 1
        else:
            i += 1
    return out


def analyze(mix, session):
    """Per-stem level per second, energy share and presence; plus the vocal stem at 16 kHz."""
    n = mix.shape[1]
    secs = int(np.ceil(n / SR))
    power = np.zeros((4, secs))
    vocals = np.zeros(n, np.float32)

    def sink(chunk, start):
        idx = (np.arange(chunk.shape[2]) + start) // SR
        for i in range(4):
            p = (chunk[i] ** 2).mean(axis=0)
            power[i] += np.bincount(idx, weights=p, minlength=secs)[:secs]
        vocals[start : start + chunk.shape[2]] = chunk[3].mean(axis=0)

    separate(mix, session, sink)
    counts = np.bincount(np.arange(n) // SR, minlength=secs)[:secs]
    mean_p = power / np.maximum(counts, 1)
    level = 10 * np.log10(mean_p + 1e-12)
    total = 10 * np.log10(mean_p.sum(axis=0) + 1e-12)
    energy = power.sum(axis=1)
    shares = energy / max(energy.sum(), 1e-12)
    result = {}
    for i, name in enumerate(NAMES):
        present = (level[i] >= ABS_DB) & (level[i] >= total - REL_DB)
        result[name] = {
            "level_db": [round(float(max(v, FLOOR_DB)), 1) for v in level[i]],
            "energy_share": round(float(shares[i]), 4),
            "present": presence_ranges(present),
        }
    return {"stems": result, "vocals_mono_16k": librosa.resample(vocals, orig_sr=SR, target_sr=16000)}
