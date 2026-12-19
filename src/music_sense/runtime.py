"""Real model services: onnxruntime sessions and faster-whisper. Tested by the `models` marker."""

import json
import sys

from . import models

WHISPER_REPO = "Systran/faster-whisper-small"
WHISPER_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
WHISPER_SHA256 = "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"
THREADS = 4


def _session(path):  # pragma: no cover - onnxruntime
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class OrtTagModels:  # pragma: no cover - onnxruntime
    _FILES = {"genre": "genre_labels", "mood": "mood_labels", "instrument": "instrument_labels",
              "voice": "voice_labels", "dance": "dance_labels"}  # fmt: skip

    def __init__(self):
        self._effnet = _session(models.ensure(models.REGISTRY["effnet"]))
        self._heads = {}
        self._labels = {}
        for name in ("mood", "instrument", "voice", "dance"):
            self._heads[name] = _session(models.ensure(models.REGISTRY[name]))
        for name, spec in self._FILES.items():
            path = models.ensure(models.REGISTRY[spec])
            self._labels[name] = json.loads(path.read_text())["classes"]

    def labels(self, name):
        return self._labels[name]

    def embed(self, mel):
        names = [o.name for o in self._effnet.get_outputs()]
        out = dict(zip(names, self._effnet.run(None, {"melspectrogram": mel}), strict=True))
        return out["activations"], out["embeddings"]

    def head(self, name, emb):
        s = self._heads[name]
        return s.run(None, {s.get_inputs()[0].name: emb})[0]


class RealServices:  # pragma: no cover - onnxruntime, whisper
    def tag_models(self):
        return OrtTagModels()

    def stem_session(self):
        return _session(models.ensure(models.REGISTRY["htdemucs"]))

    def whisper(self):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        root = models.cache_dir() / "whisper"
        print("music-sense: preparing faster-whisper 'small' (about 480 MB, MIT license)", file=sys.stderr)
        folder = snapshot_download(WHISPER_REPO, revision=WHISPER_REVISION, cache_dir=str(root))
        if models.sha256_file(f"{folder}/model.bin") != WHISPER_SHA256:
            raise models.ModelError("SHA-256 mismatch for the whisper model; refusing to use it")
        return WhisperModel(folder, device="cpu", compute_type="int8", cpu_threads=THREADS)
