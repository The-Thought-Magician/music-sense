"""How well a piece of music sits under a narration track."""

import numpy as np

from . import voiceband

HOP = 512  # STFT hop used by voiceband
PER = 8  # STFT frames per analysis frame
SUBN = 2  # STFT frames per voice-activity sub-frame


def step_s(sr):
    """Seconds per analysis frame (about 0.19 s); exact multiple of the STFT hop."""
    return PER * HOP / sr


RATIO_DB = 18.0
GAIN_PERCENTILE = 85
MAX_DUCK_DB = 10.0  # most ducking we credit
CLEAR_LOW_DB = 6.0  # voice this far above the music: barely clear
CLEAR_HIGH_DB = 15.0  # voice this far above the music: clear


def voice_activity(voice, sr, bridge=True):
    """Per-frame speech-active booleans from the voice track's speech band.

    Activity is decided on 50 ms sub-frames, then a frame counts as speech when half of its
    sub-frames are active. With bridge=True, gaps up to 0.3 s between syllables count as speech.
    """
    sub = PER // SUBN
    step = step_s(sr)
    db = voiceband.band_level_db(voice, sr, hop_s=SUBN * HOP / sr)
    n = len(db) // sub
    if db.max() < -80 or n == 0:
        return np.zeros(max(n, 1), bool), step
    act = db > np.percentile(db, 95) - 30.0
    if bridge:
        idx = np.flatnonzero(act)
        for a, b in zip(idx[:-1], idx[1:], strict=True):
            if 1 < b - a <= 7:
                act[a:b] = True
    return act[: n * sub].reshape(n, sub).mean(axis=1) >= 0.5, step


def verdict(score):
    if score >= 75:
        return "Sits well under a voice with little work."
    if score >= 50:
        return "Workable under a voice if you lower it and duck it."
    return "Fights with a voice: it fills the speech band, so even a low level may mask words."


def _runs(act):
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


def _swells(music_db, act, step, min_rise=6.0):
    sm = np.convolve(np.pad(music_db, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    out, last = [], -99
    look = int(2.0 / step)
    for i in range(look, len(sm)):
        if act[i] and sm[i] - sm[i - look : i].min() >= min_rise and i - last > 2.0 / step:
            out.append({"time": round(i * step, 1), "rise_db": round(float(sm[i] - sm[i - look : i].min()), 1)})
            last = i
    return out


def _rms_db(y, sr):
    n = PER * HOP
    k = len(y) // n
    p = (y[: k * n].reshape(k, n) ** 2).mean(axis=1) if k else np.array([np.mean(y**2)])
    return 10 * np.log10(p + 1e-12)


def _ducking(diff_after, voice_db_act, gaps_s):
    depth = float(max(0.0, np.percentile(diff_after, 98) + RATIO_DB))
    typical = float(np.percentile(voice_db_act, 50))
    low = float(np.percentile(voice_db_act, 25)) - 6.0
    over = max(typical - low, 1.0)
    frac = min(depth / over, 0.9) if depth > 0 else 0.5
    ratio = float(np.clip(1 / (1 - frac), 2, 20))
    thr = float(np.clip(10 ** (low / 20), 0.001, 1.0))
    release = float(np.clip(np.median(gaps_s) * 500 if len(gaps_s) else 400, 150, 1200))
    attack = 15.0
    return {
        "threshold": round(thr, 4), "ratio": round(ratio, 1), "attack_ms": attack,
        "release_ms": round(release), "depth_needed_db": round(depth, 1),
    }  # fmt: skip


def analyze(music, voice, sr, ratio_db=RATIO_DB, video_length=None):
    act, step = voice_activity(voice, sr)
    music_db = voiceband.band_level_db(music, sr, hop_s=step)
    voice_db = voiceband.band_level_db(voice, sr, hop_s=step)
    n = min(len(music_db), len(voice_db), len(act))
    music_db, voice_db, act = music_db[:n], voice_db[:n], act[:n]
    voice_len = len(voice) / sr
    music_len = len(music) / sr
    target = float(video_length) if video_length else voice_len
    needs_cut = abs(music_len - target) > 1.0
    if music_len < target - 1.0:
        advice = f"Music is {music_len:.0f} s, video is {target:.0f} s: run `music-sense cut <music> --to {target:.0f} --loop`."
    elif music_len > target + 1.0:
        advice = f"Music is {music_len:.0f} s, video is {target:.0f} s: run `music-sense cut <music> --to {target:.0f}` to trim it with a phrase-end fade."
    else:
        advice = "Music length matches the video length."
    length = {
        "music_s": round(music_len, 1), "voice_s": round(voice_len, 1), "target_s": round(target, 1),
        "needs_cut": needs_cut, "advice": advice,
    }  # fmt: skip
    base = {
        "ratio_db": ratio_db, "length": length, "time_step_s": step,
        "voice_active_s": round(float(act.sum() * step), 1),
        "music_band_db": [round(float(v), 1) for v in music_db],
        "voice_band_db": [round(float(v), 1) for v in voice_db],
        "voice_active": [int(v) for v in act],
    }  # fmt: skip
    if not act.any():
        return {**base, "score": None, "verdict": "No speech found in the voice file, so fit cannot be judged.",
                "recommended_music_gain_db": None, "swells": [], "ducking": None, "clash_fraction_at_unity": None}  # fmt: skip
    strict = voice_activity(voice, sr, bridge=False)[0][:n]
    diff = music_db[strict] - voice_db[strict]
    gain = float(-ratio_db - np.percentile(diff, GAIN_PERCENTILE))
    diff_after = diff + gain
    clash = float(np.mean(diff > -ratio_db))
    runs = _runs(act)
    gaps = [(b[0] - a[1]) * step for a, b in zip(runs[:-1], runs[1:], strict=True)]
    swells = _swells(music_db, act, step)
    duck = _ducking(diff_after, _rms_db(voice, sr)[:n][strict], gaps)
    spread = float(np.percentile(diff, 95) - np.percentile(diff, 50))
    share = voiceband.analyze(music, sr)["mean_share"]
    # Voice-to-music ratio in the speech band while the voice speaks, after the recommended
    # gain and the ducking (capped at what a compressor can do cleanly).
    applied_duck = min(duck["depth_needed_db"], MAX_DUCK_DB)
    clear = -(diff + gain - applied_duck)
    clarity = float(np.mean(np.clip((clear - CLEAR_LOW_DB) / (CLEAR_HIGH_DB - CLEAR_LOW_DB), 0, 1)))
    overlap = float(np.clip((share - 0.3) / 0.6, 0, 1))
    swell_factor = 1 - min(0.2, 0.04 * len(swells))
    score = int(round(100 * clarity * (1 - 0.7 * overlap) * swell_factor))
    afilter = (
        f"[1:a]asplit=2[vo][sc];[0:a]volume={gain:.1f}dB[m];"
        f"[m][sc]sidechaincompress=threshold={duck['threshold']}:ratio={duck['ratio']}:"
        f"attack={duck['attack_ms']:.0f}:release={duck['release_ms']}[duck];"
        "[duck][vo]amix=inputs=2:duration=longest:normalize=0[out]"
    )
    duck["ffmpeg_filter"] = afilter
    return {
        **base,
        "score": score, "verdict": verdict(score),
        "recommended_music_gain_db": round(gain, 1),
        "clash_fraction_at_unity": round(clash, 3),
        "music_speech_band_share": round(share, 3),
        "level_spread_db": round(spread, 1),
        "swells": swells, "ducking": duck,
        "clarity": round(clarity, 3),
        "clear_ratio_db": round(float(np.percentile(clear, 10)), 1),
    }  # fmt: skip
