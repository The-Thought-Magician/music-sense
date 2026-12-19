"""Tempo, beats, downbeats and time signature."""

import librosa
import numpy as np

HOP = 512


def _strength_at(env, frames):
    frames = np.clip(frames, 0, len(env) - 1)
    return env[frames]


def _fold_score(strengths, n):
    """How strongly beat strength repeats with period n; returns (score, phase)."""
    m = len(strengths) // n
    if m < 2:
        return 0.0, 0
    folded = strengths[: m * n].reshape(m, n).mean(axis=0)
    spread = (folded.max() - np.median(folded)) / (folded.mean() + 1e-9)
    return float(spread), int(np.argmax(folded))


def analyze(y, sr):
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    empty = {
        "tempo_bpm": 0.0, "tempo_confidence": 0.0, "tempo_alternatives": [], "beat_times": [], "downbeat_times": [],
        "time_signature": "4/4", "beats_per_bar": 4, "time_signature_confidence": 0.0,
    }  # fmt: skip
    if env.max() <= 1e-6:
        return empty
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    ac = librosa.autocorrelate(env - env.mean())

    def pulse(bpm):
        lag = int(round(60.0 / bpm * sr / HOP))
        if not 0 < lag < len(ac) - 1 or ac[0] <= 0:
            return 0.0
        return float(ac[max(1, lag - 1) : lag + 2].max() / ac[0])

    if tempo > 135 and pulse(tempo / 2) >= 0.8 * pulse(tempo):
        tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, bpm=tempo / 2)
        tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    if len(beat_times) < 2:
        return empty
    conf = float(np.clip(pulse(tempo) * 1.5, 0, 1))
    strengths = _strength_at(env, beats)
    s3, p3 = _fold_score(strengths, 3)
    s4, p4 = _fold_score(strengths, 4)
    if s3 > s4 * 1.25 and s3 > 0.3:
        n, phase, sig_conf = 3, p3, min(1.0, s3 / (s3 + s4 + 1e-9))
    else:
        n, phase = 4, p4 if s4 > 0.3 else 0
        sig_conf = min(1.0, s4 / (s3 + s4 + 1e-9)) if s4 > 0.3 else 0.0
    downbeats = beat_times[phase::n]
    return {
        "tempo_bpm": round(tempo, 2),
        "tempo_confidence": round(conf, 3),
        "tempo_alternatives": [round(tempo / 2, 1), round(tempo * 2, 1)],
        "beat_times": [round(float(t), 3) for t in beat_times],
        "downbeat_times": [round(float(t), 3) for t in downbeats],
        "time_signature": f"{n}/4",
        "beats_per_bar": n,
        "time_signature_confidence": round(float(sig_conf), 3),
    }
