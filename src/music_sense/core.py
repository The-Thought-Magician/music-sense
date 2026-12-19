"""The analysis pipeline and its cache."""

import gc
import time
from pathlib import Path

import librosa
import numpy as np

from . import audio, cache, describe, harmony, loudness, lyrics, rhythm, structure, voiceband
from . import stems as stems_mod
from . import tags as tags_mod

ASR = 22050


def _brightness(y, sr):
    c = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=2048, hop_length=sr // 4)[0]
    n = len(c) // 4
    per_sec = c[: n * 4].reshape(n, 4).mean(axis=1) if n else c
    mean = float(np.mean(c))
    label = "dark" if mean < 1500 else "balanced" if mean < 3000 else "bright"
    return {"mean_hz": round(mean, 1), "label": label, "curve_hz": [round(float(v)) for v in per_sec]}


def _dynamics(y, sr):
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rms = float(np.sqrt(np.mean(y**2))) if len(y) else 0.0
    crest = 20 * np.log10((peak + 1e-9) / (rms + 1e-9))
    win = int(0.4 * sr)
    frames = [np.mean(y[i : i + win] ** 2) for i in range(0, max(1, len(y) - win + 1), win)]
    db = 10 * np.log10(np.maximum(frames, 1e-12))
    swing = float(np.percentile(db, 95) - np.percentile(db, 5)) if len(db) > 2 else 0.0
    label = "very steady" if swing < 4 else "steady" if swing < 9 else "moderate" if swing < 16 else "wide"
    return {"crest_db": round(float(crest), 1), "rms_range_db": round(swing, 1), "label": label}


def analyze_file(path, *, services=None, stems=False, tags=True):
    """Full analysis of one file; returns a JSON-ready dict."""
    path = Path(path)
    t0 = time.time()
    probe = audio.probe(path)
    y = audio.decode(path, sr=ASR)
    ld = loudness.measure(path)
    rh = rhythm.analyze(y, ASR)
    key = harmony.estimate_key(y, ASR)
    curve = loudness.energy_curve(y, ASR, ld["integrated_lufs"])
    st = structure.analyze(y, ASR, rh["beat_times"], rh["downbeat_times"])
    events = structure.detect_events(curve, st["boundaries"])
    tg = tags_mod.tag(y, ASR, services.tag_models()) if tags else None
    gc.collect()
    vb = voiceband.analyze(y, ASR, has_vocals=bool(tg and tg["vocal"]["label"] == "vocal"))
    out = {
        "schema": 1,
        "file": path.name,
        "duration_s": round(len(y) / ASR, 2),
        "sample_rate": probe["sample_rate"],
        "analysis_sample_rate": ASR,
        "tempo": {
            "bpm": rh["tempo_bpm"],
            "confidence": rh["tempo_confidence"],
            "alternatives": rh["tempo_alternatives"],
        },  # fmt: skip
        "time_signature": {
            "guess": rh["time_signature"],
            "confidence": rh["time_signature_confidence"],
            "beats_per_bar": rh["beats_per_bar"],
        },  # fmt: skip
        "beat_times": rh["beat_times"],
        "downbeat_times": rh["downbeat_times"],
        "key": key,
        "loudness": ld,
        "energy_curve_db": curve,
        "brightness": _brightness(y, ASR),
        "dynamics": _dynamics(y, ASR),
        "sections": st["sections"],
        "events": events,
        "voice_band": vb,
        "tags": tg,
        "stems": None,
        "lyrics": None,
    }
    del y
    gc.collect()
    if stems:
        mix = audio.decode(path, sr=stems_mod.SR, channels=2)
        sess = services.stem_session()
        res = stems_mod.analyze(mix, sess)
        del sess, mix
        gc.collect()
        out["stems"] = res["stems"]
        if lyrics.vocals_present(res["stems"]):
            out["lyrics"] = lyrics.transcribe(res["vocals_mono_16k"], services.whisper())
    out["description"] = describe.describe(out)
    out["seconds_to_analyze"] = round(time.time() - t0, 1)
    return out


def get_analysis(path, *, services=None, stems=False, tags=True, use_cache=True):
    """Cached analysis. A fuller cached result also answers a lighter request."""
    h = audio.file_hash(path)
    keys = [cache.key(h, True)]
    if not stems:
        keys.append(cache.key(h, False))
        if not tags:
            keys.append(cache.key(h, False, tags=False))
    if use_cache:
        for k in keys:
            hit = cache.load(k)
            if hit is not None:
                return hit
    a = analyze_file(path, services=services, stems=stems, tags=tags)
    cache.store(cache.key(h, stems, tags), a)
    return a
