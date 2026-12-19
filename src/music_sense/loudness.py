"""EBU R128 loudness through ffmpeg, plus a per-second energy curve."""

import re
import subprocess
from pathlib import Path

import numpy as np

from .audio import DecodeError

FLOOR_DB = -90.0


def measure(path):
    """Integrated LUFS, loudness range (LU) and true peak (dBTP) from ffmpeg ebur128."""
    path = Path(path)
    if not path.exists():
        raise DecodeError(f"file not found: {path}")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
        "-filter_complex", "ebur128=peak=true", "-f", "null", "-",
    ]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True)
    text = r.stderr.decode(errors="replace")
    summary = text[text.rfind("Summary:") :] if "Summary:" in text else ""
    if r.returncode != 0 or not summary:
        raise DecodeError(f"cannot measure loudness of {path.name}")

    def grab(label, unit):
        m = re.search(rf"{label}:\s+(-?inf|-?[\d.]+)\s+{unit}", summary)
        v = m.group(1)
        return FLOOR_DB if "inf" in v else float(v)

    return {
        "integrated_lufs": round(grab("I", "LUFS"), 2),
        "loudness_range_lu": round(grab("LRA", "LU"), 2),
        "true_peak_db": round(grab("Peak", "dBFS"), 2),
    }


def energy_curve(y, sr, integrated_lufs):
    """RMS in dB per second, shifted so its power mean matches the integrated LUFS."""
    n = int(np.ceil(len(y) / sr))
    p = np.array([np.mean(y[i * sr : (i + 1) * sr] ** 2) for i in range(n)], dtype=np.float64)
    db = 10 * np.log10(np.maximum(p, 1e-12))
    mean_db = 10 * np.log10(max(np.mean(p), 1e-12))
    out = db + (integrated_lufs - mean_db)
    return [round(float(v), 2) for v in np.maximum(out, FLOOR_DB)]
