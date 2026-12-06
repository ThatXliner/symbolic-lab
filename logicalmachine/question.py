"""The question notation.

    P(q)                           probability of q
    P(q | e1, not e2)              conditioned on observations
    P(q | do(x), e)                after intervening to make x true (Pearl's do)
    P(q | do(not x))               after intervening to make x false
    P(q @ not x | e)               counterfactual: had x been false, given that e was observed
    P(infected(X) | ...)           a distribution over the answers X
    why P(q | e)                   explanation: likeliest world, proof, levers
    sample P(q | e)                Monte Carlo instead of exact inference
    ?- goal.                       plain Prolog query (deterministic predicates)

``q`` may be any goal, including conjunctions ``(a, b)``, disjunctions
``(a ; b)`` and negations ``not a``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .parser import ParseError, parse_term
from .terms import Struct, conj_items, fmt, term_vars


@dataclass
class Question:
    kind: Literal["prob", "why", "sample", "solve"]
    target: object
    evidence: list[tuple[object, bool]] = field(default_factory=list)
    do: dict = field(default_factory=dict)
    cf: dict | None = None
    varnames: dict = field(default_factory=dict)
    samples: int | None = None

    def notation(self) -> str:
        if self.kind == "solve":
            return f"?- {fmt(self.target)}."
        q = fmt(self.target, None, 999) if not _is_conj(self.target) else f"({fmt(self.target)})"
        if self.cf:
            q += " @ " + ", ".join(_lit(a, v) for a, v in self.cf.items())
        cond = [f"do({_lit(a, v)})" for a, v in self.do.items()]
        cond += [_lit(g, v) for g, v in self.evidence]
        inner = q + (" | " + ", ".join(cond) if cond else "")
        prefix = {"prob": "", "why": "why ", "sample": "sample "}[self.kind]
        return f"{prefix}P({inner})"


def _is_conj(t) -> bool:
    return isinstance(t, Struct) and t.name in (",", ";") and len(t.args) == 2


def _lit(t, positive: bool) -> str:
    text = fmt(t, None, 899)
    return text if positive else f"not {text}"


def _split_top(text: str, sep: str) -> list[str]:
    parts, depth, cur, quote = [], 0, [], None
    i = 0
    while i < len(text):
        c = text[i]
        if quote:
            cur.append(c)
            if c == "\\" and i + 1 < len(text):
                cur.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
            cur.append(c)
        elif c in "([{":
            depth += 1
            cur.append(c)
        elif c in ")]}":
            depth -= 1
            cur.append(c)
        elif c == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def _literal(t) -> tuple[object, bool]:
    if isinstance(t, Struct) and t.name in ("not", "\\+") and len(t.args) == 1:
        inner, val = _literal(t.args[0])
        return inner, not val
    return t, True


def _parse_items(text: str) -> list:
    text = text.strip()
    if not text:
        return []
    term, _ = parse_term(text)
    return list(conj_items(term))


_PREFIX = re.compile(r"^\s*(why|explain|sample)\b\s*(\d+)?\s*", re.I)


def parse_question(text: str) -> Question:
    raw = text.strip().rstrip(".").strip()
    if raw.startswith("?-"):
        term, names = parse_term(raw[2:])
        return Question("solve", term, varnames=names)
    kind = "prob"
    samples = None
    m = _PREFIX.match(raw)
    if m:
        kind = {"why": "why", "explain": "why", "sample": "sample"}[m.group(1).lower()]
        samples = int(m.group(2)) if m.group(2) else None
        raw = raw[m.end():]
    body = raw
    pm = re.match(r"^\s*(?:P|Pr|prob)\s*\(", body)
    if pm and body.endswith(")"):
        body = body[pm.end():-1]
    elif pm:
        raise ParseError("unbalanced parentheses in P(...)")

    sections = _split_top(body, "|")
    if len(sections) > 2:
        raise ParseError("use one '|' in P(query | conditions)")
    qpart = sections[0]
    cpart = sections[1] if len(sections) == 2 else ""
    qsplit = _split_top(qpart, "@")
    if len(qsplit) > 2:
        raise ParseError("use one '@' in P(query @ counterfactual | conditions)")

    joined = qsplit[0].strip()
    if not joined:
        raise ParseError("empty query")
    target, names = parse_term(joined)
    q = Question(kind, target, varnames=names, samples=samples)

    if len(qsplit) == 2:
        q.cf = {}
        for item in _parse_items(qsplit[1]):
            if isinstance(item, Struct) and item.name == "do" and len(item.args) == 1:
                item = item.args[0]
            a, v = _literal(item)
            q.cf[a] = v

    for item in _parse_items(cpart):
        if isinstance(item, Struct) and item.name == "do" and len(item.args) == 1:
            a, v = _literal(item.args[0])
            q.do[a] = v
        else:
            a, v = _literal(item)
            q.evidence.append((a, v))

    for a in list(q.do) + list(q.cf or {}):
        if term_vars(a):
            raise ParseError(f"interventions must be ground: {fmt(a)}")
    return q


def looks_like_notation(text: str) -> bool:
    t = text.strip()
    return bool(
        t.startswith("?-")
        or re.match(r"^(why|explain|sample)\b", t, re.I) and "(" in t
        or re.match(r"^(P|Pr|prob)\s*\(", t)
    )
