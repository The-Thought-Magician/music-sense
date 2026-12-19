"""Decode and encode audio through ffmpeg, and hash files."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np


class DecodeError(RuntimeError):
    """Raised when ffmpeg cannot read or write a file."""


def decode(path, sr=22050, channels=1):
    """Decode any format to float32. Mono returns shape (n,), else (channels, n)."""
    path = Path(path)
    if not path.exists():
        raise DecodeError(f"file not found: {path}")
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
        "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-",
    ]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        msg = r.stderr.decode(errors="replace").strip().splitlines()
        raise DecodeError(f"cannot decode {path.name}: {msg[-1] if msg else 'no audio'}")
    y = np.frombuffer(r.stdout, dtype=np.float32)
    if channels == 1:
        return y.copy()
    n = len(y) // channels
    return y[: n * channels].reshape(n, channels).T.copy()


def encode(path, y, sr):
    """Write float32 audio of shape (channels, n) or (n,) with ffmpeg; format from extension."""
    y = np.atleast_2d(np.asarray(y, dtype=np.float32))
    ch = y.shape[0]
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(sr),
        "-ac", str(ch), "-i", "-", str(path),
    ]  # fmt: skip
    r = subprocess.run(cmd, input=np.ascontiguousarray(y.T).tobytes(), capture_output=True)
    if r.returncode != 0:
        raise DecodeError(f"cannot write {path}: {r.stderr.decode(errors='replace').strip()[-200:]}")


def file_hash(path):
    if not Path(path).exists():
        raise DecodeError(f"file not found: {path}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe(path):
    """Original sample rate and duration through ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate:format=duration", "-of", "default=nw=1", str(path),
    ]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    info = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    if r.returncode != 0 or "sample_rate" not in info:
        raise DecodeError(f"cannot probe {Path(path).name}")
    return {"sample_rate": int(info["sample_rate"]), "duration_s": float(info.get("duration", 0))}
