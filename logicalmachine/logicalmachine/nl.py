"""English questions, read by the `reader` package's winning reader.

The reader was chosen by benchmark score (see reader/RESULTS.md). This module
only adapts it to logicalmachine: it hands the reader the world as plain data,
passes question notation through untouched, and returns a `Translation`.
"""

from __future__ import annotations

import re
import sys
import weakref
from dataclasses import dataclass, field
from pathlib import Path

from .parser import ParseError
from .question import Question, looks_like_notation, parse_question
from .worldinfo import world_info

try:
    from reader import Context, WorldInfo
    from reader.frame import read
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reader"))
    from reader import Context, WorldInfo
    from reader.frame import read


@dataclass
class Translation:
    """What the English meant. ``question`` is None when it could not be read."""
    text: str
    pattern: str
    question: Question | None = None
    steps: list[str] = field(default_factory=list)
    problem: str | None = None
    candidates: list[str] = field(default_factory=list)
    as_action: Question | None = None
    ambiguous: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    def notation(self) -> str | None:
        return self.question.notation() if self.question else None

    def trace(self) -> list[str]:
        lines = [f"pattern: {self.pattern}"] + self.steps
        if self.unknown:
            lines.append("unknown words: " + ", ".join(self.unknown))
        if self.problem:
            lines.append(f"problem: {self.problem}")
        return lines

    def __str__(self) -> str:
        head = f"I read that as: {self.notation()}" if self.question else "I could not read that."
        return "\n".join([head] + ["  " + line for line in self.trace()])


_INFO: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _info(world) -> WorldInfo:
    stamp = (len(world.sources), sum(len(v) for v in world.kb.preds.values()))
    cached = _INFO.get(world)
    if cached is None or cached[0] != stamp:
        cached = _INFO[world] = (stamp, WorldInfo.from_dict(world_info(world)))
    return cached[1]


def translate(text: str, world) -> Translation | None:
    """Read an English question about ``world``. None when there is nothing to read."""
    raw = text.strip()
    if not raw:
        return None
    if looks_like_notation(raw) or "|" in raw or re.search(r"\bdo\s*\(", raw):
        try:
            return Translation(raw, "notation", parse_question(raw))
        except ParseError as e:
            if looks_like_notation(raw):
                return Translation(raw, "notation", problem=f"bad notation: {e}")
    info = _info(world)
    if not info.atoms:
        return None
    reading = read(raw, Context(info))
    if not reading.readings:
        problem = "I could not map that to anything in this world"
        if reading.unknown:
            problem += "; I don't know: " + ", ".join(reading.unknown)
        if reading.closest:
            problem += "; closest: " + "; ".join(reading.closest[:3])
        return Translation(raw, "frame", problem=problem, candidates=list(reading.closest),
                           steps=list(reading.trace), unknown=list(reading.unknown))
    questions = [parse_question(_author_names(r, info)) for r in reading.readings]
    observe = next((q for q in questions if not q.do), questions[0])
    act = next((q for q in questions if q is not observe and q.do), None)
    said = [", ".join(_say(a) for a in act.do)] if act else []
    return Translation(raw, "frame", observe, steps=list(reading.trace), as_action=act,
                       ambiguous=said, unknown=list(reading.unknown))


def _say(atom) -> str:
    return re.sub(r"[_(),]+", " ", str(atom)).strip()


def _author_names(notation: str, info: WorldInfo) -> str:
    """Name an open slot the way the world's author did: `take(X)` becomes `take(M)` for describe(take(M), ...)."""
    names = {}
    for pattern, _ in info.describe:
        pred, _, args = pattern.partition("(")
        for i, a in enumerate(x.strip() for x in args.rstrip(")").split(",") if args):
            if a[:1].isupper():
                names.setdefault((pred, i), a)

    def rename(m):
        pred, args = m.group(1), [x.strip() for x in m.group(2).split(",")]
        new = [names.get((pred, i), a) if a == "X" else a for i, a in enumerate(args)]
        return f"{pred}({', '.join(new)})"

    return re.sub(r"\b([a-z_][a-zA-Z0-9_]*)\(([^()]*)\)", rename, notation)
