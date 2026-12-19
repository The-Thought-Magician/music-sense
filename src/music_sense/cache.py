"""Analysis cache keyed by content hash."""

import json

from . import models

SCHEMA = "v1"


def key(file_hash, stems):
    return f"{file_hash[:32]}-{SCHEMA}-{'stems' if stems else 'plain'}"


def path(k):
    return models.cache_dir() / "analysis" / f"{k}.json"


def load(k):
    p = path(k)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def store(k, data):
    p = path(k)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)
