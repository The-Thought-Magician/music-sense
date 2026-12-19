import hashlib
import json

import pytest

from music_sense import cache, models


def _fake_fetch(content):
    calls = []

    def fetch(urls, dest, progress=None):
        calls.append(urls)
        dest.write_bytes(content)

    fetch.calls = calls
    return fetch


def _spec(content, name="tiny"):
    return models.ModelSpec(
        name=name, filename=f"{name}.bin", urls=("https://example.test/x",),
        sha256=hashlib.sha256(content).hexdigest(), size_mb=1.0,
        license="MIT", source="https://example.test",
    )  # fmt: skip


def test_cache_dir_env_and_default(monkeypatch, tmp_path):
    monkeypatch.setenv("MUSIC_SENSE_CACHE", str(tmp_path / "c"))
    assert models.cache_dir() == tmp_path / "c"
    monkeypatch.delenv("MUSIC_SENSE_CACHE")
    assert models.cache_dir().name == "music-sense"


def test_ensure_downloads_once(tmp_path):
    spec = _spec(b"hello")
    fetch = _fake_fetch(b"hello")
    p = models.ensure(spec, root=tmp_path, fetch=fetch)
    assert p.read_bytes() == b"hello"
    models.ensure(spec, root=tmp_path, fetch=fetch)
    assert len(fetch.calls) == 1


def test_ensure_redownloads_corrupt(tmp_path):
    spec = _spec(b"hello")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "tiny.bin").write_bytes(b"broken")
    fetch = _fake_fetch(b"hello")
    p = models.ensure(spec, root=tmp_path, fetch=fetch)
    assert p.read_bytes() == b"hello" and len(fetch.calls) == 1


def test_ensure_rejects_bad_download(tmp_path):
    spec = _spec(b"hello")
    with pytest.raises(models.ModelError, match="SHA-256"):
        models.ensure(spec, root=tmp_path, fetch=_fake_fetch(b"evil"))
    assert not (tmp_path / "models" / "tiny.bin").exists()


def test_ensure_tells_user(tmp_path, capsys):
    models.ensure(_spec(b"hello"), root=tmp_path, fetch=_fake_fetch(b"hello"))
    err = capsys.readouterr().err
    assert "downloading" in err and "tiny" in err and "MIT" in err


def test_registry_complete():
    for name in (*models.TAG_MODELS, "htdemucs"):
        s = models.REGISTRY[name]
        assert len(s.sha256) == 64 and s.urls and s.license
    labels = models.REGISTRY["genre_labels"]
    assert labels.filename.endswith(".json")


def test_tag_models_total_size_within_budget():
    tag = list(models.TAG_MODELS)
    assert sum(models.REGISTRY[n].size_mb for n in tag) < 300


def test_analysis_cache_roundtrip(tmp_path):
    key = cache.key("abc", stems=False)
    assert cache.load(key) is None
    cache.store(key, {"a": 1})
    assert cache.load(key) == {"a": 1}
    assert cache.key("abc", stems=True) != key


def test_analysis_cache_ignores_corrupt(tmp_path):
    key = cache.key("zzz", stems=False)
    cache.path(key).parent.mkdir(parents=True, exist_ok=True)
    cache.path(key).write_text("{not json")
    assert cache.load(key) is None
    cache.store(key, {"ok": True})
    assert json.loads(cache.path(key).read_text()) == {"ok": True}
