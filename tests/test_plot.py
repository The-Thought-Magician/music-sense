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
