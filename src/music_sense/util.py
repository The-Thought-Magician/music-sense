"""Small formatting helpers."""


def fmt_time(sec):
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_ranges(ranges):
    if not ranges:
        return "never"
    return ", ".join(f"{fmt_time(r['start'])}-{fmt_time(r['end'])}" for r in ranges)
