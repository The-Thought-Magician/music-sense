"""How well a piece of music sits under a narration track."""

import numpy as np

from . import voiceband

STEP = 0.2  # seconds per analysis frame
RATIO_DB = 18.0
GAIN_PERCENTILE = 85


def voice_activity(voice, sr):
    """Per-frame speech-active booleans, using the speech band level of the voice track."""
    db = voiceband.band_level_db(voice, sr, hop_s=STEP)
    if db.max() < -80:
        return np.zeros(len(db), bool), STEP
    thr = max(np.percentile(db, 95) - 30.0, np.percentile(db, 10) + 10.0)
    act = db > thr
    idx = np.flatnonzero(act)
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if 1 < b - a <= 3:  # bridge gaps up to 0.4 s between syllables
            act[a:b] = True
    return act, STEP


def verdict(score):
    if score >= 75:
        return "Sits well under a voice with little work."
    if score >= 50:
        return "Workable under a voice if you lower it and duck it."
    return "Fights with a voice: expect clashes even after lowering and ducking."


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


def _swells(music_db, act, min_rise=5.0):
    sm = np.convolve(np.pad(music_db, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    out, last = [], -99
    look = int(1.5 / STEP)
    for i in range(look, len(sm)):
        if act[i] and sm[i] - sm[i - look : i].min() >= min_rise and i - last > 2.0 / STEP:
            out.append({"time": round(i * STEP, 1), "rise_db": round(float(sm[i] - sm[i - look : i].min()), 1)})
            last = i
    return out


def _ducking(diff_after, voice_db_act, gaps_s):
    depth = float(max(0.0, np.percentile(diff_after, 98) + RATIO_DB))
    typical = float(np.percentile(voice_db_act, 50))
    low = float(np.percentile(voice_db_act, 25)) - 6.0
    over = max(typical - low, 1.0)
    frac = min(depth / over, 0.9) if depth > 0 else 0.5
    ratio = float(np.clip(1 / (1 - frac), 2, 20))
    thr = float(np.clip(10 ** ((low - 15.0) / 20), 0.001, 1.0))  # band dB is power; shift to a level
    release = float(np.clip(np.median(gaps_s) * 500 if len(gaps_s) else 400, 150, 1200))
    attack = 15.0
    return {
        "threshold": round(thr, 4), "ratio": round(ratio, 1), "attack_ms": attack,
        "release_ms": round(release), "depth_needed_db": round(depth, 1),
    }  # fmt: skip


def analyze(music, voice, sr, ratio_db=RATIO_DB, video_length=None):
    act, _ = voice_activity(voice, sr)
    music_db = voiceband.band_level_db(music, sr, hop_s=STEP)
    voice_db = voiceband.band_level_db(voice, sr, hop_s=STEP)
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
        "ratio_db": ratio_db, "length": length, "time_step_s": STEP,
        "voice_active_s": round(float(act.sum() * STEP), 1),
        "music_band_db": [round(float(v), 1) for v in music_db],
        "voice_band_db": [round(float(v), 1) for v in voice_db],
        "voice_active": [int(v) for v in act],
    }  # fmt: skip
    if not act.any():
        return {**base, "score": None, "verdict": "No speech found in the voice file, so fit cannot be judged.",
                "recommended_music_gain_db": None, "swells": [], "ducking": None, "clash_fraction_at_unity": None}  # fmt: skip
    diff = music_db[act] - voice_db[act]
    gain = float(-ratio_db - np.percentile(diff, GAIN_PERCENTILE))
    diff_after = diff + gain
    clash = float(np.mean(diff > -ratio_db))
    runs = _runs(act)
    gaps = [(b[0] - a[1]) * STEP for a, b in zip(runs[:-1], runs[1:], strict=True)]
    swells = _swells(music_db, act)
    duck = _ducking(diff_after, voice_db[act], gaps)
    spread = float(np.percentile(diff, 95) - np.percentile(diff, 50))
    minutes = max(act.sum() * STEP / 60, 1e-9)
    share = voiceband.analyze(music, sr)["mean_share"]
    pen_spread = float(np.clip((spread - 4) / 14, 0, 1))
    pen_swell = float(np.clip(len(swells) / minutes / 4, 0, 1))
    pen_share = float(np.clip((share - 0.2) / 0.6, 0, 1))
    pen_duck = float(np.clip(duck["depth_needed_db"] / 12, 0, 1))
    score = int(round(100 * (1 - 0.3 * pen_spread - 0.25 * pen_swell - 0.25 * pen_share - 0.2 * pen_duck)))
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
    }  # fmt: skip
