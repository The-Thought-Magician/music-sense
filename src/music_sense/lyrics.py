"""Words with timestamps from the vocal stem, via a faster-whisper model."""

MIN_VOCAL_SECONDS = 8


def vocals_present(stems):
    v = stems["vocals"]
    return sum(r["end"] - r["start"] for r in v["present"]) >= MIN_VOCAL_SECONDS


def transcribe(audio, model):
    segments, info = model.transcribe(
        audio, word_timestamps=True, vad_filter=True, condition_on_previous_text=False,
        beam_size=1, temperature=0.0,
    )  # fmt: skip
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append(
                {
                    "start": round(float(w.start), 2),
                    "end": round(float(w.end), 2),
                    "word": w.word.strip(),
                    "probability": round(float(w.probability), 3),
                }
            )
    return {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
        "text": " ".join(w["word"] for w in words),
        "words": words,
    }
