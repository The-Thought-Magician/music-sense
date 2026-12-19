# Models

music-sense never ships model files.
It downloads them on first use into `~/.cache/music-sense/` (set `MUSIC_SENSE_CACHE` to move it).
Every download is checked against the SHA-256 pinned in `src/music_sense/models.py`, and a mismatch is refused.
Nothing is downloaded unless you ask for a feature that needs it: tags for `analyze`, `compare`; stems for `analyze --stems`; speech to text for lyrics.

## License summary

| Part | License | What it means for you |
|---|---|---|
| music-sense code | MIT | Use it for anything. |
| Essentia Discogs-EffNet and the genre, mood, instrument, voice and danceability heads | **CC BY-NC-SA 4.0** (see the note below) | **Non-commercial use only.** Share-alike applies to adapted models. If you use the tags in a commercial product you need a license from the Music Technology Group (UPF). |
| HTDemucs weights (Meta) and the ONNX export | MIT | Free for any use. |
| faster-whisper `small` (Systran conversion of OpenAI Whisper) | MIT | Free for any use. |

The Essentia documentation states CC BY-NC-SA 4.0 for the models.
The `LICENSE` file that a public mirror of the EffNet file carries holds the CC BY-NC-ND 4.0 text instead.
The two sources disagree on share-alike versus no-derivatives, and both forbid commercial use.
This project treats the stricter reading as the safe one: use the tags for non-commercial work only, and do not redistribute changed copies of the models.
The tag models are the only non-commercial part.
The code that calls them is MIT and does not copy them.
If you need a fully commercial-safe build, replace `tags.py` models with your own and leave the rest as is.

## Tag models (about 21 MB in total)

All come from the Essentia model collection (https://essentia.upf.edu/models.html), made by the Music Technology Group, Universitat Pompeu Fabra.
The EffNet file is the ONNX build that Essentia hosts.
The download tries essentia.upf.edu first and a byte-identical mirror (https://huggingface.co/Heyian/discogs-effnet-onnx) second, and checks the same SHA-256 either way.
Discogs-EffNet gives the 400 Discogs styles (genre) directly and a 1280 value embedding.
Small heads on that embedding give mood/theme (MTG-Jamendo), instruments (MTG-Jamendo), voice or instrumental, and danceability.

| File | MB | License | SHA-256 | Source |
|---|---|---|---|---|
| `discogs-effnet-bsdynamic-1.onnx` | 17.20 | CC BY-NC-SA 4.0 (non-commercial) | `a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c` | https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx |
| `mtg_jamendo_moodtheme-discogs-effnet-1.onnx` | 2.61 | CC BY-NC-SA 4.0 (non-commercial) | `7d6270acaa5f4bba4b115a0d6849aca05ed6bd153dcb6d9da4f6ab9f99ef10ff` | https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.onnx |
| `mtg_jamendo_instrument-discogs-effnet-1.onnx` | 2.58 | CC BY-NC-SA 4.0 (non-commercial) | `9ae2d9e763d66bd8eed654d1ac3aa171e6539cb8a0e11f3dcd53df1428980802` | https://essentia.upf.edu/models/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.onnx |
| `voice_instrumental-discogs-effnet-1.onnx` | 0.49 | CC BY-NC-SA 4.0 (non-commercial) | `20155e4c439714b0c45c08644b73c8e12d9dccb173bd4ab9934bf1e5aee837ca` | https://essentia.upf.edu/models/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.onnx |
| `danceability-discogs-effnet-1.onnx` | 0.49 | CC BY-NC-SA 4.0 (non-commercial) | `9ce9b8c44f1dd5df5ffc124e5d41d67acf254232c1b90c7e057e079ab7cead73` | https://essentia.upf.edu/models/classification-heads/danceability/danceability-discogs-effnet-1.onnx |

Label files (class names for each head), also downloaded and pinned:

- `genre_discogs400-discogs-effnet-1.json` `2d367319d9b782ffa10f69abf0e805b3ac4e10899025e5bdbaceda3919b243e0`
- `mtg_jamendo_moodtheme-discogs-effnet-1.json` `d62cd90263e4d613fa7fcce7a831e339450394794af63685f96e065c1a896ab0`
- `mtg_jamendo_instrument-discogs-effnet-1.json` `7d02204c6451b5615e2968ec6364bbae3b915c886e608f05f00d3a38dc5177c4`
- `voice_instrumental-discogs-effnet-1.json` `43ac2c3b055dfaed20f6232e0f10636c287f1c5a6e5bd02c5585860031964c8f`
- `danceability-discogs-effnet-1.json` `589e61dc05f0d7935be4b5fa7ab4341e5dc7cfecc6898f83503558564790cd75`

Reference: Alonso-Jimenez, Serra and Bogdanov, "Music Representation Learning Based on Editorial Metadata from Discogs", ISMIR 2022.

## Stem separation (about 290 MB)

| File | MB | License | SHA-256 | Source |
|---|---|---|---|---|
| `htdemucs.onnx` | 290.20 | MIT | `d2b401f322558cd57d67a752ed7be3fa55178a0626011eda8ac7bb74e17280c0` | https://huggingface.co/smank/htdemucs-onnx/resolve/main/htdemucs.onnx |

This is the 4-stem `htdemucs` model (drums, bass, other, vocals) exported to ONNX with the STFT inside the graph, so no PyTorch is needed.
Export by smank (https://huggingface.co/smank/htdemucs-onnx), MIT, derived from Meta's Demucs (https://github.com/facebookresearch/demucs, MIT) and the Mixxx ONNX-ready fork (MIT).
Segments are 7.8 s long with 25% overlap and a triangular cross-fade.

## Lyrics (about 480 MB)

`faster-whisper` model `small` from https://huggingface.co/Systran/faster-whisper-small, MIT.
The download is pinned to revision `536b0662742c02347bc0e980a01041f333bce120`, and `model.bin` is checked against SHA-256 `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`.
It runs on CPU in int8 and only after Demucs has finished and released its memory.
It also loads the small Silero voice activity model that ships inside the `faster-whisper` package.
