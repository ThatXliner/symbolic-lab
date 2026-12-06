"""Candidate A: today's matcher behind a rewrite that maps synonyms and typos onto the world's own words."""

from logicalmachine.nl import translate
from reader import Context, Reading
from reader import lexical as L


def rewrite(text: str, ctx: Context) -> tuple[str, list[str]]:
    lex = L.world_lexicon(ctx.info)
    vocab = {w for w in lex.vocabulary if w.isalpha()}
    by_stem = {}
    for v in vocab:
        by_stem.setdefault(L.stem(v), v)
    reverse: dict[str, str] = {}
    for s, related in lex.expansions.items():
        for r in related:
            reverse.setdefault(r, by_stem.get(s, s))
    notes = []

    def swap(m):
        w = m.group(0).lower()
        s = L.stem(w)
        if w in vocab or s in by_stem or w in L.FUNCTION or w in L.CHAT or not w.isalpha():
            return m.group(0)
        if s in reverse:
            notes.append(f"{w} -> {reverse[s]} (synonym)")
            return reverse[s]
        fixed = L.repair(w, vocab)
        if fixed != w:
            notes.append(f"{w} -> {fixed} (spelling)")
        return fixed

    import re
    return re.sub(r"[A-Za-z]+", swap, text), notes


def read(text: str, ctx: Context) -> Reading:
    new, notes = rewrite(text, ctx)
    tr = translate(new, ctx.world)
    if tr is None or tr.question is None:
        return Reading(closest=list(getattr(tr, "candidates", []) or []), trace=notes)
    readings = [tr.question.notation()]
    if tr.as_action is not None:
        readings.append(tr.as_action.notation())
    return Reading(readings, trace=notes + tr.trace())
