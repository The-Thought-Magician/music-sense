"""Genre, mood, instrument and vocal tags from Discogs-EffNet embeddings and small heads."""

import librosa
import numpy as np

SR = 16000
PATCH = 128
HOP_PATCH = 62
BATCH = 32


def mel_patches(y, sr, max_patches=96):
    """Log-mel patches (n, 128 frames, 96 bands) as the Discogs-EffNet model expects."""
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=512, hop_length=256, win_length=512, window="hann", n_mels=96,
        fmin=0.0, fmax=8000.0, power=2.0, htk=False, norm="slaney",
    )  # fmt: skip
    logmel = np.log10(10000.0 * mel + 1.0).T.astype(np.float32)  # (frames, 96)
    if len(logmel) < PATCH:
        logmel = np.pad(logmel, ((0, PATCH - len(logmel)), (0, 0)))
    starts = np.arange(0, len(logmel) - PATCH + 1, HOP_PATCH)
    if len(starts) > max_patches:
        starts = starts[np.linspace(0, len(starts) - 1, max_patches).astype(int)]
    return np.stack([logmel[s : s + PATCH] for s in starts]).astype(np.float32)


def _top(probs, labels, k, floor):
    order = np.argsort(probs)[::-1]
    picked = [i for i in order[:k] if probs[i] >= floor] or [order[0]]
    return [{"label": labels[i].replace("---", " / "), "score": round(float(probs[i]), 3)} for i in picked]


def tag(y, sr, models):
    mel = mel_patches(y, sr)
    acts, embs = [], []
    for i in range(0, len(mel), BATCH):
        a, e = models.embed(mel[i : i + BATCH])
        acts.append(a)
        embs.append(e)
    act = np.concatenate(acts).mean(axis=0)
    emb = np.concatenate(embs)

    def mean_head(name):
        return models.head(name, emb).mean(axis=0)

    voice = mean_head("voice")
    voice_labels = models.labels("voice")
    v_idx = voice_labels.index("voice")
    p_voice = float(voice[v_idx])
    dance = mean_head("dance")
    d_idx = models.labels("dance").index("danceable")
    return {
        "genre": _top(act, models.labels("genre"), 5, 0.05),
        "mood": _top(mean_head("mood"), models.labels("mood"), 5, 0.06),
        "instruments": _top(mean_head("instrument"), models.labels("instrument"), 5, 0.15),
        "vocal": {
            "label": "vocal" if p_voice >= 0.5 else "instrumental",
            "score": round(p_voice if p_voice >= 0.5 else 1 - p_voice, 3),
            "voice_probability": round(p_voice, 3),
        },
        "danceability": {"score": round(float(dance[d_idx]), 3)},
    }
