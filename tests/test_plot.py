import matplotlib.image as mpimg

from fakes import FakeServices
from music_sense import core, plot
from synth import A_MINOR, SR, chords


def test_render_analysis_png(tmp_path):
    y = chords(A_MINOR * 4, 2.5)
    from synth import write_wav

    p = write_wav(tmp_path / "song.wav", y)
    a = core.analyze_file(p, services=FakeServices(), stems=True)
    out = tmp_path / "song.png"
    plot.render_analysis(a, y, SR, out)
    img = mpimg.imread(out)
    assert img.shape[1] == 2000 and img.shape[0] >= 1400


def test_render_without_stems_is_1400_tall(tmp_path):
    from synth import write_wav

    y = chords(A_MINOR * 4, 2.5)
    p = write_wav(tmp_path / "song.wav", y)
    a = core.analyze_file(p, services=FakeServices(), tags=False)
    out = tmp_path / "s.png"
    plot.render_analysis(a, y, SR, out)
    assert mpimg.imread(out).shape[:2] == (1400, 2000)


def test_render_fit_png(tmp_path):
    import numpy as np

    from music_sense import fit
    from synth import speech_like, tone

    r = fit.analyze(tone([60, 64], 20.0, SR, amp=0.3), speech_like(20.0), SR)
    out = tmp_path / "fit.png"
    plot.render_fit(r, "music.mp3", "voice.wav", out)
    assert mpimg.imread(out).shape[:2] == (1400, 2000)
    r2 = fit.analyze(tone([60], 5.0, SR), np.zeros(SR * 5, np.float32), SR)
    plot.render_fit(r2, "m", "v", tmp_path / "fit2.png")
    assert (tmp_path / "fit2.png").exists()


def test_render_compare_png(tmp_path):
    from fakes import FakeServices
    from music_sense import compare
    from synth import write_wav

    analyses = {}
    for i in range(3):
        p = write_wav(tmp_path / f"s{i}.wav", chords(A_MINOR * 2, 2.5))
        analyses[p.name] = core.analyze_file(p, services=FakeServices())
    ranking = compare.rank(analyses, "narration")
    out = tmp_path / "cmp.png"
    plot.render_compare(ranking, analyses, out)
    img = mpimg.imread(out)
    assert img.shape[1] == 2000 and img.shape[0] >= 1400


def test_render_analysis_with_events_and_fit_with_swells(tmp_path):
    import numpy as np

    from test_describe_report import A

    a = {
        **A,
        "stems": None,
        "beat_times": [1.0, 2.0],
        "downbeat_times": [1.0],
        "energy_curve_db": [-20.0] * 187,
        "voice_band": {**A["voice_band"], "share_curve": [0.4] * 187},
    }
    plot.render_analysis(a, np.zeros(SR * 187, np.float32) + 0.01, SR, tmp_path / "e.png")
    assert (tmp_path / "e.png").exists()
    r = {
        "time_step_s": 0.2,
        "music_band_db": [10.0] * 50,
        "voice_band_db": [20.0] * 50,
        "voice_active": [1] * 50,
        "score": 80,
        "recommended_music_gain_db": -5.0,
        "voice_active_s": 10,
        "verdict": "ok",
        "ratio_db": 18.0,
        "ducking": None,
        "swells": [{"time": 4.0, "rise_db": 6.0}],
    }
    plot.render_fit(r, "m", "v", tmp_path / "f.png")
    assert (tmp_path / "f.png").exists()
