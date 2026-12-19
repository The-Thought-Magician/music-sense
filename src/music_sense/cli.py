"""Command line: analyze, fit, compare, cut."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from . import audio, compare, core, cut, fit, models, plot, report
from .util import fmt_ranges, fmt_time


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _default_services():  # pragma: no cover - real models
    from .runtime import RealServices

    return RealServices()


def _write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)


def _emit_json(obj):
    print(json.dumps(obj, indent=2))


def cmd_analyze(args, services):
    path = Path(args.file)
    a = core.get_analysis(path, services=services, stems=args.stems, use_cache=not args.no_cache)
    out = Path(args.out)
    stem = path.stem
    _write(out / f"{stem}.json", json.dumps(a, indent=2))
    _write(out / f"{stem}.md", report.markdown(a))
    y = audio.decode(path, sr=core.ASR)
    plot.render_analysis(a, y, core.ASR, out / f"{stem}.png")
    if args.json:
        _emit_json(a)
        return 0
    t, k, ls = a["tempo"], a["key"], a["loudness"]
    print(
        f"{a['file']}: {fmt_time(a['duration_s'])}, {t['bpm']:.0f} BPM ({a['time_signature']['guess']}), {k['name']}, {ls['integrated_lufs']:.1f} LUFS"
    )
    print(
        f"Loudness range {ls['loudness_range_lu']:.1f} LU, true peak {ls['true_peak_db']:.1f} dB, tone {a['brightness']['label']}, level {a['dynamics']['label']}"
    )
    print(
        "Sections: "
        + " | ".join(
            f"{s['label']} {fmt_time(s['start'])}-{fmt_time(s['end'])} {s['role'].replace('-like', '')}"
            for s in a["sections"]
        )
    )
    if a["tags"]:
        tg = a["tags"]
        print(
            f"Tags: {tg['vocal']['label']}; "
            + ", ".join(x["label"] for x in tg["genre"][:2])
            + "; "
            + ", ".join(x["label"] for x in tg["mood"][:2])
        )
    if a["stems"]:
        print("Stems: " + "; ".join(f"{n} {fmt_ranges(s['present'])}" for n, s in a["stems"].items()))
        print(f"Lyrics: {len(a['lyrics']['words'])} words" if a["lyrics"] else "Lyrics: none (no vocals found)")
    print(f"Talks-over-ability: {a['voice_band']['talks_over_score']}/100")
    print(f"Wrote {out / (stem + '.json')}, {out / (stem + '.md')}, {out / (stem + '.png')}")
    return 0


def cmd_fit(args, services):
    mp, vp = Path(args.music), Path(args.voice)
    sr = core.ASR
    r = fit.analyze(
        audio.decode(mp, sr=sr), audio.decode(vp, sr=sr), sr, ratio_db=args.ratio_db, video_length=args.video_length
    )
    r["music"], r["voice"] = mp.name, vp.name
    out = Path(args.out)
    stem = f"{mp.stem}__under__{vp.stem}"
    _write(out / f"{stem}.json", json.dumps(r, indent=2))
    plot.render_fit(r, mp.name, vp.name, out / f"{stem}.png")
    _write(out / f"{stem}.md", _fit_markdown(r))
    if args.json:
        _emit_json(r)
        return 0
    print(f"{mp.name} under {vp.name}: score {r['score']}/100. {r['verdict']}")
    if r["score"] is not None:
        print(
            f"Recommended music gain: {r['recommended_music_gain_db']:+.1f} dB (music {r['ratio_db']:.0f} dB under the voice in the speech band)"
        )
        d = r["ducking"]
        print(
            f"Ducking: sidechaincompress=threshold={d['threshold']}:ratio={d['ratio']}:attack={d['attack_ms']:.0f}:release={d['release_ms']}"
        )
        print(
            f"Swells under words: {len(r['swells'])}"
            + (" at " + ", ".join(fmt_time(s["time"]) for s in r["swells"][:6]) if r["swells"] else "")
        )
    print(r["length"]["advice"])
    print(f"Wrote {out / (stem + '.json')}, {out / (stem + '.md')}, {out / (stem + '.png')}")
    return 0


def _fit_markdown(r):
    L = [f"# {r['music']} under {r['voice']}", "", f"Score: {r['score']}/100. {r['verdict']}", ""]
    if r["score"] is not None:
        d = r["ducking"]
        L += [
            f"- Recommended music gain: {r['recommended_music_gain_db']:+.1f} dB for a {r['ratio_db']:.0f} dB gap in the speech band",
            f"- Clash at unity gain: music louder than the target in {r['clash_fraction_at_unity'] * 100:.0f}% of speaking time",
            f"- Level spread of music against voice: {r['level_spread_db']} dB",
            f"- Swells under words: {len(r['swells'])}",
            f"- Ducking: threshold {d['threshold']}, ratio {d['ratio']}, attack {d['attack_ms']:.0f} ms, release {d['release_ms']} ms",
            "",
            "ffmpeg filter (input 0 is the music, input 1 is the voice):",
            "",
            f"    {d['ffmpeg_filter']}",
            "",
        ]
        L += [f"- Swell at {fmt_time(s['time'])}: +{s['rise_db']} dB" for s in r["swells"]]
    L += ["", r["length"]["advice"], ""]
    return "\n".join(L)


def cmd_compare(args, services):
    analyses = {}
    for f in args.files:
        a = core.get_analysis(f, services=services, use_cache=not args.no_cache)
        analyses[a["file"]] = a
    r = compare.rank(analyses, args.use)
    out = Path(args.out)
    _write(out / "compare.json", json.dumps(r, indent=2))
    _write(out / "compare.md", compare.markdown(r))
    plot.render_compare(r, analyses, out / "compare.png")
    if args.json:
        _emit_json(r)
        return 0
    print(f"Ranked for: {r['use_title']}")
    if r["use_note"]:
        print(r["use_note"])
    for x in r["ranking"]:
        print(f"{x['rank']}. {x['score']:>3}  {x['summary']}")
        print(f"      {x['reason']}")
    print(f"Wrote {out / 'compare.md'}, {out / 'compare.json'}, {out / 'compare.png'}")
    return 0


def cmd_cut(args, services):
    res = cut.cut_file(args.file, args.to, args.out, args.loop, services)
    if args.json:
        _emit_json({k: v for k, v in res.items() if k != "plan_text"})
        return 0
    print(res["plan_text"])
    print(f"Wrote {res['file']}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="music-sense", description="Lets an AI analyze music it cannot hear.")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--json", action="store_true", help="print JSON to stdout instead of a summary")
        sp.add_argument("--verbose", action="store_true", help="print peak memory and time at the end")

    a = sub.add_parser("analyze", help="analyze one file")
    a.add_argument("file")
    a.add_argument("--out", default="music-sense-out", help="output directory")
    a.add_argument("--stems", action="store_true", help="separate stems, analyze each, transcribe vocals")
    a.add_argument("--no-cache", action="store_true")
    common(a)
    a.set_defaults(func=cmd_analyze)

    f = sub.add_parser("fit", help="how well music sits under a narration track")
    f.add_argument("music")
    f.add_argument("--voice", required=True)
    f.add_argument("--video-length", type=float, default=None, help="target length in seconds")
    f.add_argument("--ratio-db", type=float, default=fit.RATIO_DB, help="how far under the voice the music should sit")
    f.add_argument("--out", default="music-sense-out")
    common(f)
    f.set_defaults(func=cmd_fit)

    c = sub.add_parser("compare", help="rank several files for a use")
    c.add_argument("files", nargs="+")
    c.add_argument("--for", dest="use", default="", help='e.g. "calm background under narration"')
    c.add_argument("--out", default="music-sense-out")
    c.add_argument("--no-cache", action="store_true")
    common(c)
    c.set_defaults(func=cmd_compare)

    u = sub.add_parser("cut", help="make a version of a given length")
    u.add_argument("file")
    u.add_argument("--to", type=float, required=True, help="length in seconds")
    u.add_argument("--out", default=None, help="output audio file")
    u.add_argument("--loop", action="store_true", help="loop at beat-aligned boundaries if the song is too short")
    common(u)
    u.set_defaults(func=cmd_cut)
    return p


def main(argv=None, services=None):
    args = build_parser().parse_args(argv)
    t0 = time.time()
    try:
        code = args.func(args, services if services is not None else _default_services())
    except (audio.DecodeError, models.ModelError) as e:
        print(f"music-sense: error: {e}", file=sys.stderr)
        return 2
    if args.verbose:
        print(f"music-sense: peak RSS {peak_rss_mb():.0f} MB, {time.time() - t0:.1f} s", file=sys.stderr)
    return code


def entry():  # pragma: no cover
    sys.exit(main())
