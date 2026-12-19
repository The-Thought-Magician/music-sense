from types import SimpleNamespace as NS

import numpy as np


class FakeTagModels:
    def __init__(self, voice=0.1):
        self.voice = voice

    def labels(self, name):
        return {
            "genre": ["Electronic---Ambient", "Rock---Indie Rock", "Jazz---Bop"],
            "mood": ["calm", "energetic", "dark", "happy", "sad", "epic", "x"],
            "instrument": ["piano", "drums", "voice", "synthesizer", "bass", "violin", "z"],
            "voice": ["instrumental", "voice"],
            "dance": ["danceable", "not_danceable"],
        }[name]

    def embed(self, mel):
        n = len(mel)
        return np.tile([0.7, 0.2, 0.05], (n, 1)).astype(np.float32), np.ones((n, 8), np.float32)

    def head(self, name, emb):
        rows = {
            "mood": [0.9, 0.1, 0.02, 0.03, 0.01, 0.6, 0.0],
            "instrument": [0.8, 0.05, 0.4, 0.7, 0.1, 0.0, 0.0],
            "voice": [1 - self.voice, self.voice],
            "dance": [0.7, 0.3],
        }
        return np.tile(rows[name], (len(emb), 1)).astype(np.float32)


class FakeStemSession:
    def run(self, names, feed):
        x = feed["mix"][0]
        return [np.stack([x * 0.1, x * 0.2, x * 0.3, x * 0.4])[None]]


class FakeWhisper:
    def transcribe(self, audio, **kw):
        seg = NS(words=[NS(start=1.0, end=1.5, word=" la", probability=0.9)])
        return iter([seg]), NS(language="en", language_probability=0.9)


class FakeServices:
    def __init__(self, voice=0.1):
        self.voice = voice
        self.calls = []

    def tag_models(self):
        self.calls.append("tags")
        return FakeTagModels(self.voice)

    def stem_session(self):
        self.calls.append("stems")
        return FakeStemSession()

    def whisper(self):
        self.calls.append("whisper")
        return FakeWhisper()
