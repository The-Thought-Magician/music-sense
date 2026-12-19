---
name: music-sense
description: Analyze music you cannot hear. Use when choosing, judging, describing, comparing, trimming, looping or fitting music, picking background music for a video or voiceover, answering "what does this song sound like", checking if a track works under narration, finding tempo, key, loudness or sections of a song, or getting lyrics from a song. Runs the music-sense CLI and reads its JSON and PNG.
---

# music-sense

You cannot hear audio.
`music-sense` turns a music file into numbers, a PNG you can look at, and a plain-English description, so you can still judge music with evidence.

## Be honest about what you know

- Everything comes from signal analysis and small model tags, not from listening.
- Say "the analysis shows" or "the numbers suggest", never "it sounds like".
- Tempo can be off by a factor of two: check `tempo.alternatives`.
- Key and section labels are estimates: check `key.confidence` and look at the PNG.
- Genre, mood and instrument tags are guesses from a model trained on other music.
- When the numbers and the tags disagree, say so and do not pick a side without a reason.

## Commands

All commands need `music-sense` on the PATH.
Add `--json` to get JSON on stdout.
Without it you get a short summary and files in `music-sense-out/` (change with `--out`).

| Need | Command |
|---|---|
| Describe one song | `music-sense analyze song.mp3` |
| Singing, lyrics, which instruments play when | `music-sense analyze song.mp3 --stems` |
| Choose between songs for a purpose | `music-sense compare a.mp3 b.mp3 c.mp3 --for "calm background under narration"` |
| Check one song under a narration track | `music-sense fit song.mp3 --voice narration.wav --video-length 90` |
| Make a version of a given length | `music-sense cut song.mp3 --to 90 --out bed.wav` (add `--loop` if the song is shorter) |

Use `--stems` only when you need it.
It takes about as long as the song (CPU only) and downloads about 290 MB the first time.
Lyrics need `--stems`, and a speech model (about 480 MB) is downloaded the first time vocals are found.
Plain `analyze` takes a few seconds.
Results are cached by file content, so asking again is free.

## Reading the PNG

Open `<name>.png` with the image reader.
From top to bottom:

1. Header: key, BPM, LUFS, loudness range, true peak, length and talks-over score.
2. Waveform: grey lines are beats, red lines are bar starts, dashed lines are section boundaries.
   A flat, thick shape means little dynamics.
3. Spectrogram: low sounds at the bottom, high at the top.
   The cyan dotted box is the speech band, 300 to 3400 Hz.
   Bright texture inside it means the music competes with a voice.
4. Energy per second: the loudness shape.
   Green bands are build-ups, red bands are drops.
5. Speech-band overlap: the share of energy in 300 to 3400 Hz.
   High and steady means a narrator will fight it.
6. Sections: same letter means similar sound.
   Labels like "chorus" or "bridge" are guesses from repeats and level.
7. With `--stems`: one row per stem (drums, bass, other, vocals) with its level over time.
   Shaded means present.

## Reading the JSON

- `tempo.bpm`, `tempo.confidence` (0 to 1), `tempo.alternatives` (half and double), `beat_times`, `downbeat_times`.
- `key.name`, `key.confidence`.
  Below 0.3 call it uncertain.
- `loudness.integrated_lufs`, `loudness_range_lu`, `true_peak_db`.
  A true peak above -1 dB is hot.
  Streaming and video targets are often near -14 to -16 LUFS; music under speech usually sits much lower in the mix.
- `energy_curve_db`: one value per second.
- `sections[]`: `start`, `end`, `label`, `role`, `energy_db`.
  `events[]`: build-ups and drops.
- `voice_band.talks_over_score` (0 to 100, higher is easier under a voice) and `voice_band.reasons`.
- `tags`: `genre`, `mood`, `instruments` (top guesses with scores), `vocal` (`vocal` or `instrumental`), `danceability`.
- `stems.<name>.present`: time ranges where the stem is present.
  `stems.vocals.present` answers "when is someone singing".
- `lyrics.words[]`: words with `start` and `end` times, only with `--stems` and vocals present.
  Transcription of singing is often wrong; treat it as a draft.
- `description`: a ready paragraph.
  Use it as a base and add your own judgment.

## Workflow: music under a narrated video

1. Get candidates (3 to 6 files).
2. `music-sense compare c1.mp3 c2.mp3 ... --for "calm background under narration"`.
   Read the ranking and the `reason` for each.
   Known uses: narration bed, energetic promo, focus/study, emotional/cinematic.
   Unknown text falls back to narration bed and the output says so.
3. For the top two, run `music-sense fit song.mp3 --voice narration.wav --video-length <seconds>`.
   Look at the PNG: green is the voice speaking, and the red curve should stay under the dashed line.
   Note the recommended gain, the swells and the ducking settings.
4. `music-sense cut song.mp3 --to <seconds> --out bed.wav` (add `--loop` for a short song).
   It starts on a bar, fades on a phrase end and gives you exactly the length asked.
5. Mix with ffmpeg.
   `fit` prints a ready `ffmpeg_filter` in its JSON and Markdown.
   Example:
   `ffmpeg -i bed.wav -i narration.wav -filter_complex "<ffmpeg_filter>" -map "[out]" mixed.wav`
6. Tell the user what you chose, the numbers that support it, and that you could not listen to the result.

## Tips

- If `fit` says "No speech found", the voice file is silent or too quiet: check the path.
- If `cut` says the song is shorter than asked, rerun with `--loop`.
- Compare files of the same kind.
  A mastered track and a quiet demo differ in loudness, which changes `fit` gain but not the ranking much.
- Do not claim a song "feels" a certain way.
  Say what the numbers and tags suggest and let the user confirm by ear.
