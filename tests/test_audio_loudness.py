import numpy as np
import pytest

from music_sense import audio, loudness
from synth import SR, noise, tone, write_wav


def test_decode_resamples_to_mono(tmp_path):
    p = write_wav(tmp_path / "a.wav", tone([69], 2.0, 44100), 44100)
    y = audio.decode(p, sr=22050)
    assert y.ndim == 1 and abs(len(y) - 2 * 22050) < 50
    assert y.dtype == np.float32


def test_decode_stereo(tmp_path):
    p = write_wav(tmp_path / "a.wav", tone([69], 1.0, 44100), 44100)
    y = audio.decode(p, sr=44100, channels=2)
    assert y.shape[0] == 2 and abs(y.shape[1] - 44100) < 50


def test_decode_missing_file(tmp_path):
    with pytest.raises(audio.DecodeError):
        audio.decode(tmp_path / "nope.mp3")


def test_decode_garbage(tmp_path):
    p = tmp_path / "bad.mp3"
    p.write_bytes(b"not audio at all")
    with pytest.raises(audio.DecodeError):
        audio.decode(p)


def test_encode_roundtrip(tmp_path):
    y = np.stack([tone([69], 1.0, 44100), tone([71], 1.0, 44100)])
    out = tmp_path / "o.wav"
    audio.encode(out, y, 44100)
    back = audio.decode(out, sr=44100, channels=2)
    assert back.shape[0] == 2 and abs(back.shape[1] - 44100) < 50


def test_encode_failure(tmp_path):
    with pytest.raises(audio.DecodeError):
        audio.encode(tmp_path / "no_dir" / "x.nope", np.zeros((2, 100), np.float32), 44100)


def test_file_hash_stable(tmp_path):
    p = write_wav(tmp_path / "a.wav", noise(0.5))
    assert audio.file_hash(p) == audio.file_hash(p)
    q = write_wav(tmp_path / "b.wav", noise(0.5, seed=3))
    assert audio.file_hash(p) != audio.file_hash(q)


def test_loudness_scales_with_gain(tmp_path):
    y = tone([69, 76], 6.0, 44100, amp=0.1)
    a = loudness.measure(write_wav(tmp_path / "a.wav", y, 44100))
    b = loudness.measure(write_wav(tmp_path / "b.wav", y * 2, 44100))
    assert b["integrated_lufs"] - a["integrated_lufs"] == pytest.approx(6.0, abs=0.3)
    assert b["true_peak_db"] - a["true_peak_db"] == pytest.approx(6.0, abs=0.5)
    assert a["loudness_range_lu"] >= 0


def test_loudness_failure(tmp_path):
    with pytest.raises(audio.DecodeError):
        loudness.measure(tmp_path / "missing.wav")


def test_loudness_silence(tmp_path):
    r = loudness.measure(write_wav(tmp_path / "s.wav", np.zeros(44100, np.float32), 44100))
    assert r["integrated_lufs"] <= -70


def test_energy_curve_calibrated():
    y = tone([69], 4.0, SR, amp=0.2)
    curve = loudness.energy_curve(y, SR, integrated_lufs=-20.0)
    assert len(curve) == 4
    assert np.mean(curve) == pytest.approx(-20.0, abs=1.5)


def test_energy_curve_silence_floor():
    curve = loudness.energy_curve(np.zeros(SR * 2, np.float32), SR, integrated_lufs=-70.0)
    assert all(c <= -70 for c in curve)


def test_energy_curve_partial_last_second():
    y = tone([69], 2.5, SR)
    assert len(loudness.energy_curve(y, SR, -20.0)) == 3


def test_file_hash_missing(tmp_path):
    with pytest.raises(audio.DecodeError):
        audio.file_hash(tmp_path / "x")


def test_probe_missing(tmp_path):
    with pytest.raises(audio.DecodeError):
        audio.probe(tmp_path / "x.mp3")


def test_loudness_garbage_file(tmp_path):
    p = tmp_path / "x.wav"
    p.write_bytes(b"garbage")
    with pytest.raises(audio.DecodeError):
        loudness.measure(p)
