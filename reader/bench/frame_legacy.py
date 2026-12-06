"""Probe: frame first, today's nl.py only where frame abstains."""

from bench import baseline
from reader import Context, Reading, frame


def read(text: str, ctx: Context) -> Reading:
    r = frame.read(text, ctx)
    return r if r.readings else baseline.read(text, ctx)
