"""Model registry, cache location and checked downloads."""

import hashlib
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    urls: tuple
    sha256: str
    size_mb: float
    license: str
    source: str


def cache_dir():
    env = os.environ.get("MUSIC_SENSE_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "music-sense"


_ESS = "https://essentia.upf.edu/models/"
_NC = "CC BY-NC-SA 4.0 (non-commercial)"
_ESS_SRC = "https://essentia.upf.edu/models.html"


def _head(name, folder, stem, sha_onnx, size_onnx, sha_json, size_json):
    base = f"{_ESS}classification-heads/{folder}/{stem}"
    return (
        ModelSpec(name, f"{stem}.onnx", (f"{base}.onnx",), sha_onnx, size_onnx, _NC, _ESS_SRC),
        ModelSpec(f"{name}_labels", f"{stem}.json", (f"{base}.json",), sha_json, size_json, _NC, _ESS_SRC),
    )  # fmt: skip


_SPECS = [
    ModelSpec(
        "effnet",
        "discogs-effnet-bsdynamic-1.onnx",
        (
            f"{_ESS}feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx",
            "https://huggingface.co/Heyian/discogs-effnet-onnx/resolve/main/discogs-effnet-bsdynamic-1.onnx",
        ),
        "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
        17.2,
        _NC,
        _ESS_SRC,
    ),  # fmt: skip
    ModelSpec(
        "htdemucs",
        "htdemucs.onnx",
        ("https://huggingface.co/smank/htdemucs-onnx/resolve/main/htdemucs.onnx",),
        "d2b401f322558cd57d67a752ed7be3fa55178a0626011eda8ac7bb74e17280c0",
        290.2,
        "MIT",
        "https://huggingface.co/smank/htdemucs-onnx",
    ),  # fmt: skip
]
_SPECS += [
    *_head(
        "mood",
        "mtg_jamendo_moodtheme",
        "mtg_jamendo_moodtheme-discogs-effnet-1",
        "7d6270acaa5f4bba4b115a0d6849aca05ed6bd153dcb6d9da4f6ab9f99ef10ff",
        2.61,
        "d62cd90263e4d613fa7fcce7a831e339450394794af63685f96e065c1a896ab0",
        0.0035,
    ),
    *_head(
        "instrument",
        "mtg_jamendo_instrument",
        "mtg_jamendo_instrument-discogs-effnet-1",
        "9ae2d9e763d66bd8eed654d1ac3aa171e6539cb8a0e11f3dcd53df1428980802",
        2.58,
        "7d02204c6451b5615e2968ec6364bbae3b915c886e608f05f00d3a38dc5177c4",
        0.0032,
    ),
    *_head(
        "voice",
        "voice_instrumental",
        "voice_instrumental-discogs-effnet-1",
        "20155e4c439714b0c45c08644b73c8e12d9dccb173bd4ab9934bf1e5aee837ca",
        0.49,
        "43ac2c3b055dfaed20f6232e0f10636c287f1c5a6e5bd02c5585860031964c8f",
        0.0019,
    ),
    *_head(
        "dance",
        "danceability",
        "danceability-discogs-effnet-1",
        "9ce9b8c44f1dd5df5ffc124e5d41d67acf254232c1b90c7e057e079ab7cead73",
        0.49,
        "589e61dc05f0d7935be4b5fa7ab4341e5dc7cfecc6898f83503558564790cd75",
        0.0019,
    ),
    ModelSpec(
        "genre_labels",
        "genre_discogs400-discogs-effnet-1.json",
        (f"{_ESS}classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json",),
        "2d367319d9b782ffa10f69abf0e805b3ac4e10899025e5bdbaceda3919b243e0",
        0.0143,
        _NC,
        _ESS_SRC,
    ),
]

REGISTRY = {s.name: s for s in _SPECS}
TAG_MODELS = (
    "effnet",
    "genre_labels",
    "mood",
    "mood_labels",
    "instrument",
    "instrument_labels",
    "voice",
    "voice_labels",
    "dance",
    "dance_labels",
)


def _announce(spec, folder):
    print(
        f"music-sense: downloading model '{spec.name}' ({spec.size_mb:.1f} MB, license "
        f"{spec.license}) from {spec.urls[0]} to {folder}",
        file=sys.stderr,
    )


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_url(urls, dest, progress=None):  # pragma: no cover - network
    last = None
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "music-sense"})
                with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                return
            except OSError as e:
                last = e
                time.sleep(2 * (attempt + 1))
    raise ModelError(f"could not download from any source: {last}")


def ensure(spec, root=None, fetch=None):
    """Return the local path of a model, downloading and SHA-256 checking it if needed."""
    root = Path(root) if root else cache_dir()
    dest = root / "models" / spec.filename
    if dest.exists() and sha256_file(dest) == spec.sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    _announce(spec, dest.parent)
    part = dest.with_suffix(dest.suffix + ".part")
    (fetch or fetch_url)(spec.urls, part)
    if sha256_file(part) != spec.sha256:
        part.unlink()
        raise ModelError(f"SHA-256 mismatch for {spec.name}; refusing to use the download")
    part.replace(dest)
    return dest
