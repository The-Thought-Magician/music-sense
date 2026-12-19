# music-sense

![music-sense: an AI robot with headphones turning a waveform into analysis panels](docs/banner.jpg)

Lets an AI that cannot hear analyze music.

`music-sense` is a Python command line tool plus a Claude Code skill.
It turns an audio file into numbers, a PNG an image reader can look at, and a plain-English description.
It answers questions like: what tempo and key is this, how loud, where are the sections, is it sung, will it fit under a narrator, and how do I cut it to 90 seconds.

Everything it says comes from signal analysis and small models.
None of it comes from listening, and the reports say so.

## Install

You need Python 3.10 to 3.13, [uv](https://docs.astral.sh/uv/) and ffmpeg on the PATH.

```
uv tool install git+https://github.com/The-Thought-Magician/music-sense
```

From a clone: `uv tool install .`

Models download on first use into `~/.cache/music-sense/` (set `MUSIC_SENSE_CACHE` to change it).
Each download is checked against a pinned SHA-256 and announced on stderr.
See [MODELS.md](MODELS.md) for sizes, sources and licenses.

## Commands

Every command prints a short summary and writes files.
Add `--json` to print JSON to stdout instead.
Add `--verbose` to print peak memory and time on stderr.

### analyze

```
music-sense analyze song.mp3 [--out DIR] [--stems]
```

Writes `DIR/song.json`, `DIR/song.md` and `DIR/song.png` (default `music-sense-out/`).
The report has duration, sample rate, tempo with confidence and beat times, a time signature guess, key and mode with confidence, integrated loudness (LUFS), loudness range, true peak, an energy curve per second, brightness, dynamics, sections with repeat labels, build-ups and drops, speech-band overlap with a 0 to 100 talks-over score and its reasons, tags (genre, mood, instruments, vocal or instrumental, danceability) and a description paragraph.

```
$ music-sense analyze demo.wav
demo.wav: 1:12, 99 BPM (4/4), A minor, -17.2 LUFS
Loudness range 4.4 LU, true peak -2.7 dB, tone balanced, level very steady
Sections: A 0:00-0:10 intro | A 0:10-0:24 verse | B 0:24-0:36 chorus | A 0:36-0:48 verse | B 0:48-1:12 chorus
Tags: instrumental; Electronic / Experimental, Electronic / Glitch; slow, relaxing
Talks-over-ability: 60/100
Wrote music-sense-out/demo.json, music-sense-out/demo.md, music-sense-out/demo.png
```

A sample report of a synthetic test tone is in [docs/example/](docs/example/).
The PNG (about 2000 by 1400 pixels) has the waveform, a spectrogram, the energy curve, the beat grid, section boundaries with labels, the speech-band overlap curve and a header with key, BPM and LUFS.

With `--stems` the song is split into drums, bass, other and vocals with HTDemucs (ONNX, no PyTorch).
Each stem gets a level curve, a share of the energy and presence ranges, and the PNG gets one row per stem.
If vocals are present, the vocal stem is transcribed with faster-whisper `small` (int8, CPU) after Demucs has freed its memory, giving words with timestamps.

```
$ music-sense analyze song.mp3 --stems
...
Stems: drums 0:00-0:24, 0:27-1:41, 1:44-2:10; bass 0:15-0:49, 0:52-1:14, 1:17-1:39, 1:44-1:54, 1:57-2:04; other 0:01-2:22; vocals never
Lyrics: none (no vocals found)
```

### fit

```
music-sense fit song.mp3 --voice narration.wav [--video-length 90] [--ratio-db 18]
```

Says how well the music sits under a narration track.
It finds where the voice speaks, compares the music and the voice in the speech band, and reports:

- the recommended music gain in dB so the music sits `--ratio-db` under the voice in the speech band,
- where the music is loud while the voice speaks (clash),
- moments where the music swells under words,
- sidechain ducking settings and a ready `ffmpeg` filter using `sidechaincompress`,
- an overall score (voice-to-music ratio in the speech band after the recommended gain and ducking, reduced for music that fills the speech band and for swells under words) and whether the music needs a cut to match the video length.

```
$ music-sense fit song.mp3 --voice narration.wav --video-length 74
song.mp3 under narration.wav: score 96/100. Sits well under a voice with little work.
Recommended music gain: -25.0 dB (music 18 dB under the voice in the speech band)
Ducking: sidechaincompress=threshold=0.0289:ratio=10.0:attack=15:release=279
Swells under words: 1 at 0:02
Music is 154 s, video is 74 s: run `music-sense cut <music> --to 74` to trim it with a phrase-end fade.
```

It writes `DIR/song__under__narration.{json,md,png}`; the PNG overlays voice activity on the music level.

### compare

```
music-sense compare a.mp3 b.mp3 c.mp3 --for "calm background under narration"
```

Analyzes each file (cached by content hash), then ranks them for the stated use with a short reason each.
It writes `DIR/compare.md`, `compare.json` and one combined `compare.png`.

```
Ranked for: narration bed
1.  65  inspirational.mp3 | 2:34 | 117 BPM | A minor | -21.7 LUFS | talks-over 71/100 | instrumental, Electronic / Ambient
      helps: talks-over score 71/100; 98% likely instrumental; hurts: level swing 14 dB; 2 build-up/drop event(s)
2.  61  sunrise.mp3 | 2:47 | 129 BPM | E major | -11.0 LUFS | talks-over 49/100 | instrumental, Folk, World, & Country / Folk
...
```

Uses with explicit scoring rules (the rules are printed in `compare.md`): narration bed, energetic promo, focus/study, emotional/cinematic.
Text that matches none of them falls back to narration bed and says so.

### cut

```
music-sense cut song.mp3 --to 90 [--out bed.wav] [--loop]
```

Makes a version of exactly the length you ask for.
It starts on a bar, and the fade-out begins on a bar or phrase boundary.
If the song is too short, `--loop` loops it between beat-aligned section boundaries with cross-fades at the seams.

```
$ music-sense cut song.mp3 --to 60 --out bed.wav
Mode: trim. Input 2:34, requested 60.0 s, output 60.0 s.
Start at 0:01 (0.97 s). Fade-out begins 57.42 s into the output and lasts 2.58 s.
Fade starts on a phrase boundary.
Wrote bed.wav
```

## Speed and memory

Measured on a 12-core CPU with threads capped at 4, on songs of 1:48 to 2:47.

| Command | Time | Peak memory |
|---|---|---|
| `analyze` (with tags) | 3.5 to 5 s | about 0.5 GB |
| `analyze --stems`, 2:22 song, no vocals found | 101 s | 1.65 GB |
| `compare` of four songs, no cache | 8 s | 0.5 GB |
| `fit` | 2 s | 0.3 GB |
| `cut` | 1.5 s | 0.25 GB |

Stem separation takes about 0.7 times the song length on CPU.
With vocals found, a 70 s mix of a song and speech took 58 s and peaked at 1.5 GB, including loading the speech model.
The speech model is loaded only after Demucs has released its memory.
Analysis decodes to 22050 Hz mono; stems use 44100 Hz stereo in 7.8 s segments, so memory does not grow with song length.

## Models and licenses

| Part | License |
|---|---|
| This code | MIT |
| Genre, mood, instrument, voice and danceability tags (Essentia Discogs-EffNet and heads) | CC BY-NC-SA 4.0, non-commercial only |
| HTDemucs stems (ONNX export) | MIT |
| faster-whisper `small` | MIT |

The tag models are free for non-commercial use only.
The code does not include them: it downloads them from their original host on first use.
If you use the tags commercially you need a license from the Music Technology Group at UPF.
Details, URLs and checksums are in [MODELS.md](MODELS.md).

## Claude Code skill

The `skill/` folder is a Claude Code skill that teaches an AI when to use each command, how to read the PNG and JSON, and how to describe music honestly.
Install it by copying the folder:

```
mkdir -p ~/.claude/skills
cp -r skill ~/.claude/skills/music-sense
```

Install the CLI too, because the skill calls `music-sense`.

## Development

```
uv sync --extra dev
uv run ruff check . && uv run ruff format --check .
uv run pytest -n 4 --cov=music_sense
```

Tests use synthetic audio only (sine chords, click tracks, noise, band-limited noise).
The coverage target is 100% of the package, except the real model wiring in `runtime.py` and the network download function.
Those are tested through small fakes, and by tests marked `models` that need the real downloads:

```
uv run pytest -m models -p no:xdist --no-cov -o addopts=""
```

## Limits

- Tempo can be half or double the felt pulse.
  The JSON lists both.
- Key and section labels are estimates and can be wrong on music without clear harmony or repeats.
- Tags are model guesses trained on other music.
- Lyrics from singing are often wrong; treat them as a draft.
- Only analysis, never listening: the tool cannot judge taste.
