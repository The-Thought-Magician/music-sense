"""Key estimation with Krumhansl-Schmuckler profiles on chroma."""

import librosa
import numpy as np

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(y, sr):
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=4096, hop_length=2048, tuning=0.0)
    profile = chroma.sum(axis=1)
    if profile.max() <= 1e-6 or np.std(profile) < 1e-9:
        return {"tonic": None, "mode": None, "name": "unknown", "confidence": 0.0}
    scores = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for i in range(12):
            r = np.corrcoef(profile, np.roll(prof, i))[0, 1]
            scores.append((float(r), NAMES[i], mode))
    r = np.array([s[0] for s in scores])
    p = np.exp((r - r.max()) / 0.05)
    p /= p.sum()
    best = int(np.argmax(r))
    _, tonic, mode = scores[best]
    return {
        "tonic": tonic, "mode": mode, "name": f"{tonic} {mode}",
        "confidence": round(float(p[best]), 3), "correlation": round(float(r[best]), 3),
    }  # fmt: skip
