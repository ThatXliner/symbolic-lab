"""Hybrid probe: frame first, nearest only where frame abstains."""

from reader import Context, Reading
from reader import frame, nearest


def read(text: str, ctx: Context) -> Reading:
    r = frame.read(text, ctx)
    if r.readings:
        return r
    fallback = nearest.read(text, ctx)
    fallback.trace = ["frame abstained; nearest-neighbor fallback"] + fallback.trace
    return fallback
