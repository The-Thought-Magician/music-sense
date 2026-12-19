import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def cache_dir(request, tmp_path, monkeypatch):
    if request.node.get_closest_marker("models"):
        return None  # real-model tests use the real cache
    d = tmp_path / "cache"
    monkeypatch.setenv("MUSIC_SENSE_CACHE", str(d))
    return d
