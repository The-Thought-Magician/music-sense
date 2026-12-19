import json

import numpy as np
import pytest
import soundfile as sf

from fakes import FakeServices
from music_sense import cli
from synth import A_MINOR, C_MAJOR, SR, chords, click_track, speech_like, write_wav


@pytest.fixture
def song(tmp_path):
    return write_wav(tmp_path / "song.wav", chords(A_MINOR * 4, 2.5))


def run(argv, capsys, services=None):
    code = cli.main(argv, services=services or FakeServices())
    out = capsys.readouterr()
    return code, out.out, out.err


def test_analyze_writes_three_files_and_summary(song, tmp_path, capsys):
    out = tmp_path / "out"
    code, so, se = run(["analyze", str(song), "--out", str(out)], capsys)
    assert code == 0
    for ext in ("json", "md", "png"):
        assert (out / f"song.{ext}").exists()
    data = json.loads((out / "song.json").read_text())
    assert data["key"]["name"] == "A minor"
    assert "A minor" in so and "LUFS" in so and "song.png" in so
    assert len(so.splitlines()) < 15


def test_analyze_json_flag(song, tmp_path, capsys):
    code, so, _ = run(["analyze", str(song), "--out", str(tmp_path / "o"), "--json"], capsys)
    assert code == 0 and json.loads(so)["file"] == "song.wav"
    assert (tmp_path / "o" / "song.png").exists()


def test_analyze_stems_and_verbose(song, tmp_path, capsys):
    code, so, se = run(["analyze", str(song), "--out", str(tmp_path / "o"), "--stems", "--verbose"], capsys)
    assert code == 0 and "Stems:" in so and "Lyrics" in so
    assert "peak RSS" in se and "MB" in se


def test_analyze_missing_file(tmp_path, capsys):
    code, so, se = run(["analyze", str(tmp_path / "nope.mp3")], capsys)
    assert code == 2 and "error" in se and "not found" in se


def test_model_error_message(song, capsys):
    from music_sense import models

    class Bad(FakeServices):
        def tag_models(self):
            raise models.ModelError("download failed")

    code, _, se = run(["analyze", str(song)], capsys, services=Bad())
    assert code == 2 and "download failed" in se


def test_fit_command(tmp_path, capsys):
    m = write_wav(tmp_path / "bed.wav", chords(C_MAJOR * 2, 5.0, amp=0.1))
    v = write_wav(tmp_path / "talk.wav", speech_like(20.0))
    out = tmp_path / "o"
    code, so, _ = run(["fit", str(m), "--voice", str(v), "--video-length", "30", "--out", str(out)], capsys)
    assert code == 0
    assert "gain" in so and "sidechaincompress" in so and "score" in so.lower()
    stem = "bed__under__talk"
    assert (out / f"{stem}.json").exists() and (out / f"{stem}.png").exists() and (out / f"{stem}.md").exists()
    code, so, _ = run(["fit", str(m), "--voice", str(v), "--json", "--out", str(out)], capsys)
    assert json.loads(so)["ducking"]["ratio"] >= 2


def test_fit_silent_voice(tmp_path, capsys):
    m = write_wav(tmp_path / "bed.wav", chords(C_MAJOR, 5.0))
    v = write_wav(tmp_path / "quiet.wav", np.zeros(SR * 5, np.float32))
    code, so, _ = run(["fit", str(m), "--voice", str(v), "--out", str(tmp_path / "o")], capsys)
    assert code == 0 and "No speech" in so


def test_fit_bad_voice(tmp_path, capsys):
    m = write_wav(tmp_path / "bed.wav", chords(C_MAJOR, 5.0))
    code, _, se = run(["fit", str(m), "--voice", str(tmp_path / "x.wav")], capsys)
    assert code == 2 and "error" in se


def test_compare_command(tmp_path, capsys):
    a = write_wav(tmp_path / "a.wav", chords(A_MINOR * 2, 2.5))
    b = write_wav(tmp_path / "b.wav", chords(C_MAJOR * 2, 2.5))
    out = tmp_path / "o"
    code, so, _ = run(
        ["compare", str(a), str(b), "--for", "calm background under narration", "--out", str(out)], capsys
    )
    assert code == 0 and "1." in so and "2." in so
    for f in ("compare.md", "compare.json", "compare.png"):
        assert (out / f).exists()
    data = json.loads((out / "compare.json").read_text())
    assert data["use"] == "narration" and len(data["ranking"]) == 2
    code, so, _ = run(["compare", str(a), str(b), "--json", "--out", str(out), "--for", "xyz"], capsys)
    assert "did not match" in json.loads(so)["use_note"]


def test_compare_uses_cache(tmp_path, capsys):
    a = write_wav(tmp_path / "a.wav", chords(A_MINOR * 2, 2.5))
    sv = FakeServices()
    run(["compare", str(a), str(a), "--out", str(tmp_path / "o")], capsys, services=sv)
    assert sv.calls.count("tags") == 1


def test_cut_command(tmp_path, capsys):
    src = write_wav(tmp_path / "clicks.wav", click_track(120, 40, sr=SR, accent_every=4))
    out = tmp_path / "cut.wav"
    code, so, _ = run(["cut", str(src), "--to", "15", "--out", str(out)], capsys)
    assert code == 0 and "Start" in so and str(out) in so
    assert sf.info(str(out)).duration == pytest.approx(15.0, abs=0.05)
    code, so, _ = run(["cut", str(src), "--to", "15", "--out", str(out), "--json"], capsys)
    assert json.loads(so)["mode"] == "trim"


def test_cut_loop_short_song(tmp_path, capsys):
    src = write_wav(tmp_path / "c.wav", click_track(120, 20, sr=SR, accent_every=4))
    code, so, _ = run(["cut", str(src), "--to", "50", "--loop", "--out", str(tmp_path / "l.wav")], capsys)
    assert code == 0 and "loop" in so.lower()


def test_no_command_prints_help(capsys):
    with pytest.raises(SystemExit):
        cli.main([])
    assert "usage" in capsys.readouterr().err.lower()


def test_peak_rss_positive():
    assert cli.peak_rss_mb() > 10


def test_entry_point_exists():
    assert callable(cli.entry)
