"""Nearest-neighbour reader: score every question the world can ask against the input.

The world's predicates become phrase variants (predicate names and describe
phrases).  Each variant that the input resembles becomes a mention with
arguments bound from constants in the text.  The questions the mentions can
form (probability, observation, intervention, counterfactual, distribution,
explanation) are then scored as candidates: how well their mentions match the
words, how well each mention's position fits its role, and how well the kind's
cue words fit.  The reader abstains when the best candidate is weak or barely
ahead of the next one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import permutations, product
from math import sqrt

from . import lexical as lx
from .types import Context, Reading, WorldInfo

MIN_MENTION = 0.5
STEM_ONLY = 0.85
RELATED = 0.55
EXACT_BONUS = 0.05
MIN_SCORE = 0.3
MIN_MARGIN = 0.35

NUMWORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
ORDINALS = {w: str(i) for i, w in enumerate(
    "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
MONTHS = {m: str(i + 1) for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
NEG = {"not", "no", "never", "without", "neither", "nor", "none", "nobody", "nothing", "false", "untrue"}
EV_CUE = {"given", "if", "when", "whenever", "knowing", "know", "after", "since", "once", "assuming", "assume",
          "suppose", "supposing", "because", "unless", "say", "imagine", "while", "where", "with", "in case"}
Q_WORDS = {"how", "likely", "probability", "chance", "chances", "odds", "likelihood", "what", "which", "who",
           "will", "would", "does", "do", "did", "is", "are", "was", "were", "can", "could", "should", "whose",
           "where", "why", "whom", "might", "may", "has", "have", "had", "any"}
STRONG_Q = {"likely", "probability", "chance", "chances", "odds", "likelihood", "who", "which", "what", "how",
            "whose", "whom", "where", "why"}
DO_RE = re.compile(
    r"\b(force[sd]?|forcing|make sure|made sure|makes sure|ensure[sd]?|ensuring|intervene|intervention|"
    r"deliberately|on purpose|intentionally|no matter what|guarantee[sd]?|manually|artificially|"
    r"stage[sd]?|staging|trigger(s|ed|ing)?|induce[sd]?|impose[sd]?|disable[sd]?|cause[sd]?|causing|"
    r"made to|make it|makes it|get \w+ to|got \w+ to|getting \w+ to|put \w+ (under|in)|"
    r"we (?:just |really |simply |actually |then |also |were to |could |can |to )?(make|made|stress|set|put|keep|hold|fix|apply|give|ask|tell|block|stop|prevent|cure|vaccinate|"
    r"protect|wreck|ruin|break|kill|deploy|ship|infect|take|take|turn|switch|pick|choose|chose|decide|decided)|"
    r"i (?:just |really |simply |actually |then |also |were to |could |can |to )?(make|made|stress|set|put|keep|hold|fix|apply|give|ask|tell|block|stop|prevent|cure|vaccinate|"
    r"protect|wreck|ruin|break|kill|deploy|ship|infect|decide|decided|choose|chose|pick)|"
    r"should (i|we)|were to (make|force|set)|decide to|decided to|choose to|chose to)\b")
DO_START = {"force", "make", "ensure", "cure", "vaccinate", "protect", "prevent", "stop", "block", "set", "fix",
            "disable", "enable", "infect", "stress", "trigger", "cause", "guarantee", "deploy", "ship", "kill"}
PRONOUNS = {"he", "she", "they", "him", "her", "them", "his", "hers", "their", "it"}
FIRST_PERSON = {"i", "we", "you", "someone", "somebody", "one"}
CF_CUE = {"had", "hadn't", "if only", "without", "were it not", "wish"}


WEEKDAYS = [("monday", "mon"), ("tuesday", "tue", "tues"), ("wednesday", "wed", "weds"), ("thursday", "thu", "thur", "thurs"),
            ("friday", "fri"), ("saturday", "sat"), ("sunday", "sun")]


def num_forms(c: str) -> set[str]:
    out = {c}
    if c.isdigit() and int(c) < 7:
        out |= set(WEEKDAYS[int(c)])
    if c.isdigit():
        n = int(c)
        out |= {w for w, v in NUMWORDS.items() if v == c} | {w for w, v in ORDINALS.items() if v == c}
        out |= {m for m, v in MONTHS.items() if v == c}
        out.add(f"{c}th" if n not in (1, 2, 3) else {1: "1st", 2: "2nd", 3: "3rd"}[n])
    return out


@dataclass
class Variant:
    pred: str
    args: tuple          # per slot: constant string, or None for a slot to bind
    words: tuple         # literal content stems
    wts: tuple
    surf: tuple = ()     # surface forms, parallel to words
    order: tuple = ()    # slot indices in the order the phrase mentions them


@dataclass
class Mention:
    pred: str
    args: tuple          # constants, None where unbound
    pos: frozenset
    score: float
    score_open: float
    bound: int
    clause: int = 0
    flip: bool = False
    cpos: frozenset = frozenset()

    @property
    def lo(self):
        return min(self.pos) if self.pos else 0

    @property
    def hi(self):
        return max(self.pos) if self.pos else 0

    def atom(self, var=None) -> str:
        if not self.args:
            return self.pred
        a = [var if x is None else x for x in self.args]
        return f"{self.pred}({', '.join(a)})"


class WorldModel:
    def __init__(self, info: WorldInfo):
        self.info = info
        self.atoms = set(info.atoms)
        self.arity = {p["name"]: p["arity"] for p in info.predicates}
        self.askable = {a.partition("(")[0] for a in info.atoms}
        self.variants: list[Variant] = []
        self.vocab: set[str] = set()
        self.consts: dict[tuple, list[str]] = {}
        for k, vals in info.domains.items():
            name, arity, idx = k.rsplit("/", 2)
            if name in self.askable:
                self.consts[(name, int(idx))] = vals
                for v in vals:
                    self.vocab.update(cwords(v))
        # constants actually used by askable atoms
        used: dict[tuple, set] = {}
        for a in info.atoms:
            n, _, rest = a.partition("(")
            for i, x in enumerate([y.strip() for y in rest.rstrip(")").split(",")] if rest else []):
                used.setdefault((n, i), set()).add(x)
        self.consts = {k: sorted(v) for k, v in used.items()}
        for k, vals in self.consts.items():
            for v in vals:
                self.vocab.update(cwords(v))
        names = sorted(self.askable)
        for name in names:
            ar = max((len(self._args(a)) for a in info.atoms if a.partition("(")[0] == name), default=0)
            self.arity[name] = ar
            words = lx.name_words(name)
            self._add(name, (None,) * ar, words)
        for pattern, phrase in info.describe:
            name, _, rest = pattern.partition("(")
            if name not in self.askable:
                continue
            args = tuple(x.strip() for x in rest.rstrip(")").split(",")) if rest else ()
            slotted = tuple(None if (a[:1].isupper() or a.startswith("_")) else a for a in args)
            vars_ = {a for a in args if a[:1].isupper() or a.startswith("_")}
            raw = [w for w in re.split(r"\s+", phrase.strip()) if w]
            words = [w for w in raw if w not in vars_]
            order = tuple(args.index(w) for w in raw if w in vars_ and w in args)
            self._add(name, slotted, words, phrase_words=True, order=order)
        for v in self.variants:
            self.vocab.update(v.words)
        self.df: dict[str, int] = {}
        for v in self.variants:
            for w in set(v.words):
                self.df[w] = self.df.get(w, 0) + 1
        self.variants = [Variant(v.pred, v.args, v.words, tuple(1 / sqrt(self.df[w]) for w in v.words), v.surf, v.order)
                         for v in self.variants]
        preds_with: dict[str, set] = {}
        for (name, _), vals in self.consts.items():
            for c in vals:
                preds_with.setdefault(c, set()).add(name)
        self.cwt = {c: 0.25 + 0.75 / sqrt(len(ps)) for c, ps in preds_with.items()}
        self.by_word: dict[str, list[Variant]] = {}
        for v in self.variants:
            for w in set(v.words):
                self.by_word.setdefault(w, []).append(v)
            for i, a in enumerate(v.args):
                if a is None:
                    for c in self.consts.get((v.pred, i), ()):
                        for w in cwords(c):
                            self.by_word.setdefault(lx.stem(w), []).append(v)
        self.vocab_fixed = set(self.vocab) | {w for ws in self.consts.values() for c in ws for w in cwords(c)}

    @staticmethod
    def _args(atom: str) -> list[str]:
        _, _, rest = atom.partition("(")
        return [x.strip() for x in rest.rstrip(")").split(",")] if rest else []

    def _add(self, name, args, words, phrase_words=False, order=()):
        toks = []
        for w in words:
            toks.extend(lx.tokens(w) if phrase_words else [w.lower()])
        pairs = [(lx.stem(w), w) for w in toks if w not in lx.FUNCTION and w not in NEG]
        pairs += [(lx.stem(w), w) for c in args if c for w in cwords(c)]
        seen = {}
        for st, w in pairs:
            seen.setdefault(st, w)
        self.variants.append(Variant(name, tuple(args), tuple(seen), (), tuple(seen.values()),
                                     order or tuple(i for i, a in enumerate(args) if a is None)))


_MODELS: dict[int, tuple[WorldInfo, WorldModel]] = {}


def model(info: WorldInfo) -> WorldModel:
    hit = _MODELS.get(id(info))
    if hit is None or hit[0] is not info:
        hit = (info, WorldModel(info))
        _MODELS[id(info)] = hit
    return hit[1]


# ---------------------------------------------------------------- text analysis

@dataclass
class Tok:
    w: str
    s: str
    rel: frozenset
    clause: int
    sent: int
    fn: bool


@dataclass
class Text:
    toks: list
    clause_q: dict = field(default_factory=dict)
    raw: str = ""
    n_clauses: int = 0


def analyse(text: str, wm: WorldModel) -> Text:
    text = re.sub(r"\b(it|he|she|that|there|who|what|here|how|where|let)['’]s\b", r"\1 is", text, flags=re.I)
    text = re.sub(r"['’]s\b", "", text)
    text = re.sub(r"\b(is|are|was|were|has|have|had|do|does|did|would|could|should|must|need)nt\b", r"\1 not", text, flags=re.I)
    sents = [s for s in re.split(r"(?<=[.?!;])\s+|\n", text.strip()) if s.strip()]
    toks: list[Tok] = []
    clause = 0
    clause_has_q: dict[int, bool] = {}
    for si, sent in enumerate(sents):
        parts = re.split(r"[,:;]|\s[-—–]\s|\s\(|\)", sent)
        for part in parts:
            qmark = "?" in part
            ws = lx.normalize(part).split()
            if not ws:
                continue
            out = []
            for w in ws:
                w = lx.repair(w, wm.vocab_fixed | {x for x in Q_WORDS | EV_CUE})
                out.append(w)
            ws = out
            if toks and ws and ws[0] in ("and", "but", "so", "then") and False:
                clause += 1
            clause_has_q[clause] = qmark or any(w in STRONG_Q for w in ws)
            for w in ws:
                s = lx.stem(w)
                rel = frozenset(lx.stem(r) for r in lx.related(w) | lx.related(s))
                toks.append(Tok(w, s, rel, clause, si, w in lx.FUNCTION or w in NEG))
            clause += 1
    return Text(toks, clause_has_q, text, clause)


def word_match(t: Tok, stem: str, surf: str = "") -> float:
    if t.w == surf and surf:
        return 1.0
    if t.s == stem or t.w == stem:
        return STEM_ONLY
    if stem in t.rel or t.s in lx.related(stem):
        return RELATED
    return 0.0


def cwords(c: str) -> list[str]:
    return [w for p in lx.name_words(c) for w in re.findall(r"[a-z]+|\d+", p)]


def const_matches(text: Text, const: str) -> list[tuple[float, tuple]]:
    """Occurrences of a constant: (score, positions)."""
    words = cwords(const)
    toks = text.toks
    out = []
    n = len(words)
    if n == 0:
        return out
    for i in range(len(toks)):
        pos, tot, ok = [], 0.0, True
        j = i
        for w in words:
            best, bj = 0.0, None
            for k in range(j, min(j + 3, len(toks))):
                t = toks[k]
                if w.isdigit():
                    sc = 1.0 if (t.w in num_forms(w) or t.w == w) else 0.0
                    if not sc:
                        sc = 1.0 if t.w in {x for x in num_forms(w)} else 0.0
                else:
                    sc = word_match(t, lx.stem(w))
                    if not sc and len(w) >= 3 and len(t.w) > len(w) and t.w.startswith(w):
                        sc = 0.8
                if sc > best:
                    best, bj = sc, k
                if sc:
                    break
            if not best or bj is None:
                ok = False
                break
            pos.append(bj)
            tot += best
            j = bj + 1
        if ok:
            out.append((tot / n, tuple(pos)))
    return out


# ---------------------------------------------------------------- mentions

def find_mentions(text: Text, wm: WorldModel) -> list[Mention]:
    toks = text.toks
    cand_variants: dict[int, Variant] = {}
    for t in toks:
        if t.fn:
            continue
        for s in {t.s, *t.rel}:
            for v in wm.by_word.get(s, ()):
                cand_variants[id(v)] = v
        for v in wm.by_word.get(t.w, ()):
            cand_variants[id(v)] = v
    out: dict[tuple, Mention] = {}
    for v in cand_variants.values():
        for m in bind(text, wm, v):
            key = (m.pred, m.args, m.pos, m.flip)
            if key not in out or out[key].score < m.score:
                out[key] = m
    ms = sorted(out.values(), key=lambda m: -m.score)[:40]
    if any(t.w in PRONOUNS for t in toks):
        extra = []
        for m in ms:
            if m.args.count(None) != 1 or m.score_open < 0.6:
                continue
            k = m.args.index(None)
            for o in ms:
                if o is m:
                    continue
                for c in o.args:
                    if c and c in wm.consts.get((m.pred, k), ()):
                        args = tuple(c if i == k else a for i, a in enumerate(m.args))
                        if _atom_ok(wm, m.pred, args):
                            extra.append(Mention(m.pred, args, m.pos, m.score_open * 0.85, m.score_open, m.bound + 1,
                                                 flip=m.flip))
        ms = sorted(ms + extra, key=lambda m: -m.score)
    return ms


def bind(text: Text, wm: WorldModel, v: Variant) -> list[Mention]:
    toks = text.toks
    if not v.words:
        return []
    occ = []
    for w, sf in zip(v.words, v.surf):
        row = []
        for i, t in enumerate(toks):
            if t.fn:
                continue
            sc = word_match(t, w, sf)
            if sc:
                row.append((i, sc, False))
            elif w in lx.antonyms(t.w) or w in lx.antonyms(t.s) or t.s in lx.antonyms(w):
                row.append((i, 0.8, True))
        occ.append(row)
    slots = [i for i, a in enumerate(v.args) if a is None]
    cands = {}
    for i in slots:
        cs = []
        for c in wm.consts.get((v.pred, i), ()):
            for sc, ps in const_matches(text, c):
                cs.append((c, sc, ps))
        cands[i] = cs
    anchors: list[int] = []
    order = sorted(range(len(v.words)), key=lambda k: -v.wts[k])
    for k in order:
        if occ[k]:
            anchors = [p for p, _, _ in occ[k]]
            break
    if not anchors:
        for i in slots:
            if cands[i]:
                anchors = [min(ps) for _, _, ps in cands[i]]
                break
    if not anchors:
        return []
    res = []
    total_lit = sum(v.wts)
    for a in dict.fromkeys(anchors):
        pos: set[int] = set()
        got = 0.0
        gotw = 0.0
        flips = 0
        exact = 0.0
        for k in range(len(v.words)):
            best = None
            for p, sc, fl in occ[k]:
                if p in pos:
                    continue
                d = abs(p - a)
                if d > len(v.words) + 3:
                    continue
                key = (-sc, d)
                if best is None or key < best[0]:
                    best = (key, p, sc, fl)
            if best:
                pos.add(best[1])
                got += best[2] * v.wts[k]
                gotw += v.wts[k]
                flips += best[3]
                if best[2] >= 1.0:
                    exact += v.wts[k]
        center = sum(pos) / len(pos) if pos else a
        opts = []
        for i in slots:
            ch = [(c, sc, ps, abs(sum(ps) / len(ps) - center)) for c, sc, ps in cands[i]]
            ch.sort(key=lambda x: x[3] - x[1])
            opts.append((i, ch[:6]))
        assigns: list[tuple] = [()]
        for i, ch in opts:
            nxt = []
            for base in assigns:
                used = {p for c in base if c for p in c[2]}
                for c in ch:
                    if not used & set(c[2]):
                        nxt.append(base + (c,))
                nxt.append(base + (None,))
            assigns = nxt[:80]
        scored = []
        for asg in assigns:
            args = list(v.args)
            cm, cw, cost = 0.0, 0.0, 0.0
            ppos = set(pos)
            cps: set[int] = set()
            nb = 0
            for (i, _), c in zip(opts, asg):
                if c is None:
                    continue
                cc, sc, ps, d = c
                args[i] = cc
                w = wm.cwt.get(cc, 0.6)
                cm += sc * w
                cw += w
                cost += min(d, 8) * 0.02
                ppos.update(ps)
                cps.update(ps)
                nb += 1
            unbound = len(slots) - nb
            seq = [(i, c) for (i, _), c in zip(opts, asg) if c is not None]
            where = {i: sum(c[2]) / len(c[2]) for i, c in seq}
            ordered = [where[i] for i in v.order if i in where]
            if any(a > b for a, b in zip(ordered, ordered[1:])):
                cost += 0.12
            if unbound:
                single = all(len(wm.consts.get((v.pred, i), ())) == 1 for i in slots if args[i] is None)
                if single:
                    for i in slots:
                        if args[i] is None:
                            args[i] = wm.consts[(v.pred, i)][0]
                    unbound = 0
            lit_unmatched = total_lit - gotw
            matched = got + cm
            full = gotw + cw
            bonus = EXACT_BONUS * exact / max(total_lit, 1e-9)
            closed = matched / (full + 0.5 * lit_unmatched + 0.5 * unbound * 0.6) - cost + bonus if matched else 0.0
            opened = matched / (full + 0.5 * lit_unmatched) - cost + bonus if matched else 0.0
            scored.append((closed, opened, tuple(args), frozenset(ppos), unbound, frozenset(cps)))
        scored.sort(key=lambda x: -(x[0] if x[4] == 0 else x[1] - 0.2))
        seen = set()
        for closed, opened, args, ppos, unbound, cps in scored[:5]:
            if (args, ppos) in seen or not ppos:
                continue
            seen.add((args, ppos))
            if unbound > 1:
                continue
            if unbound == 0:
                if wm.arity.get(v.pred, 0) and not _atom_ok(wm, v.pred, args):
                    continue
                opened = closed
            if max(closed if unbound == 0 else 0, opened) < MIN_MENTION:
                continue
            res.append(Mention(v.pred, args, ppos, closed, opened, len(slots) - unbound, flip=bool(flips % 2), cpos=cps))
    return res


def _atom_ok(wm: WorldModel, pred: str, args) -> bool:
    return f"{pred}({', '.join(args)})" in wm.atoms if args else pred in wm.atoms


# ---------------------------------------------------------------- candidates

def neg_of(text: Text, m: Mention, others: list[Mention]) -> bool:
    toks = text.toks
    for i, t in enumerate(toks):
        if t.w not in NEG:
            continue
        if t.w == "no" and i + 1 < len(toks) and toks[i + 1].w in ("matter", "longer"):
            if toks[i + 1].w == "matter":
                continue
        # attach to the nearest mention
        def dist(mm: Mention):
            if mm.lo <= i <= mm.hi:
                return 0
            if i < mm.lo:
                return mm.lo - i
            return (i - mm.hi) * 2 + 1
        d = dist(m)
        if d > 4:
            continue
        if any(dist(o) < d for o in others if o is not m):
            continue
        # a negation attaches to the right (before the thing it negates) unless nothing follows
        return True
    return False


def clause_of(text, m):
    return text.toks[m.lo].clause


def cue_before(text: Text, m: Mention) -> int:
    """2 for a strong evidence cue ahead of the mention in its clause, 1 for a weak one, else 0."""
    toks = text.toks
    c = toks[m.lo].clause
    first = next(i for i, t in enumerate(toks) if t.clause == c)
    if toks[first].w in EV_CUE:
        return 2
    for i in range(m.lo - 1, max(first - 1, m.lo - 8), -1):
        if toks[i].w in EV_CUE:
            return 2
    return 0


def question_clauses(text: Text) -> list[int]:
    toks = text.toks
    qs = []
    for c in range(text.n_clauses):
        ws = [t.w for t in toks if t.clause == c]
        if not ws or ws[0] in EV_CUE:
            continue
        if text.clause_q.get(c):
            qs.append(c)
    if not qs:
        cl = [t.clause for t in toks]
        qs = [cl[-1]] if cl else []
    return qs


def fits(text: Text, m: Mention, qcl: list[int]) -> tuple[float, float]:
    """(target fit, evidence fit) of a mention in [0, 1]."""
    cue = cue_before(text, m)
    c = clause_of(text, m)
    if cue:
        return 0.0, 1.0
    if c in qcl:
        return 1.0, 0.0
    if c < qcl[-1]:
        return 0.2, 0.8
    return 0.3, 0.3


def cf_flag(text: Text) -> float:
    j = " ".join(t.w for t in text.toks)
    if re.search(r"\bhad (not|never|no|there|it|i|we|he|she|they|the|a|an)\b", j) and \
            re.search(r"\b(would|could|still|have been|have)\b", j):
        return 1.0
    if re.search(r"\bif only\b|\bwere it not\b|\bwould (?:\w+ ){0,2}(still )?have\b|\bwould not have\b", j):
        return 1.0
    if re.search(r"\bwould\b.*\b(if|without|had)\b.*\b(did not|had not|was not|were not|never|no|not)\b", j) or \
            re.search(r"\b(did not|had not|was not|were not|never|without)\b.*\bwould\b", j):
        return 0.8
    if re.search(r"\bhad\b", j) and re.search(r"\bwould\b", j):
        return 0.7
    return 0.0


def kind_cues(text: Text) -> dict[str, float]:
    ws = [t.w for t in text.toks]
    j = " ".join(ws)
    k = {}
    k["why"] = 1.0 if re.search(r"\b(why|explain|explanation|reason|how come|accounts? for|what explains)\b", j) else 0.0
    k["dist"] = 1.0 if re.search(r"\b(who|which|whom|whose|where)\b|\bwhat (kind|sort|type|way|route|mode|means|one|day|month|"
                                  r"colou?r|value)\b|\bhow (will|would|do|did|does|can|might|should|are) (i|we|you|they|people|"
                                  r"the \w+|\w+) (get|go|travel|commute|reach|arrive|come)\b", j) else 0.0
    k["cf"] = cf_flag(text)
    do = 1.0 if DO_RE.search(j) else 0.0
    if ws and ws[0] in DO_START:
        do = 1.0
    if re.search(r"\b(given|knowing|we know|we saw|observed|noticed|saw that|found out|turns out)\b", j):
        do = 0.0
    k["do"] = do
    return k


@dataclass
class Cand:
    notation: str
    score: float
    kind: str


PAST = {"was", "were", "had", "did", "never", "heard", "went", "got", "took", "left", "overslept", "ran", "came",
        "saw", "told", "stayed", "slept", "woke", "lost", "broke", "found", "made", "felt", "knew", "wore", "caught"}


def past(w: str) -> bool:
    return w in PAST or (len(w) > 4 and w.endswith("ed"))


def _first_person_if(text: Text):
    toks = text.toks

    def fp(m: Mention) -> bool:
        for i in range(m.lo - 1, max(m.lo - 6, -1), -1):
            if toks[i].clause != toks[m.lo].clause:
                break
            if toks[i].w in ("if", "when", "whenever") and any(toks[j].w in FIRST_PERSON for j in range(i + 1, m.lo + 1)):
                span = toks[i + 1:max(m.hi, m.lo) + 3]
                if any(past(t.w) for t in span if t.clause == toks[i].clause):
                    return False
                return True
        return False
    return fp


def neg_of(text: Text, m: Mention, others: list[Mention]) -> bool:
    toks = text.toks
    for i, t in enumerate(toks):
        if t.w not in NEG:
            continue
        if t.w == "no" and i + 1 < len(toks) and toks[i + 1].w == "matter":
            continue

        def dist(mm: Mention):
            if mm.lo <= i <= mm.hi:
                return 0
            if i < mm.lo:
                return mm.lo - i
            return (i - mm.hi) * 2 + 1
        d = dist(m)
        if d > 4 or any(dist(o) < d for o in others):
            continue
        return True
    return False


def overlaps(a: Mention, b: Mention) -> bool:
    return not (a.hi < b.lo or b.hi < a.lo) or bool(a.pos & b.pos)


PARAM = {
    "tf": 0.5, "e_gain": 2.1, "e_off": 0.3, "e_miss": 1.2, "c2": 0.0, "ign": 0.3, "dist_pos": -0.7,
    "dist_neg": 0.6, "nodist_pen": 2.4, "tneg": 1.0, "why_pos": 1.8, "why_off": -1.0, "why_pen": 0.6,
    "do_pos": 1.6, "do_off": -0.4, "do_pen": 0.9, "do_pen1": 0.5, "cf_pos": 0.0, "cf_off": -1.5,
    "cf_pen": 1.5, "cf_pen1": 0.9, "fp_pen": 0.5, "amb_gain": 0.3, "cf_cue": 4.7, "cf_nocue": 1.3,
    "cf_tf": 1.4, "e_min": 0.5, "min_score": 1.0, "min_margin": 0.2,
}


def cf_cue(text: Text, m: Mention) -> float:
    toks = text.toks
    c = toks[m.lo].clause
    first = next(i for i, t in enumerate(toks) if t.clause == c)
    for i in range(m.lo - 1, max(first - 1, m.lo - 8), -1):
        if toks[i].w in ("had", "if", "without", "only", "wish", "were", "no", "not", "never", "unless"):
            return 1.0
    return 0.0


def build_candidates(text: Text, wm: WorldModel, ments: list[Mention], P: dict = PARAM) -> list[Cand]:
    qcl = question_clauses(text)
    kc = kind_cues(text)
    for m in ments:
        m.clause = clause_of(text, m)
    top = ments[:12]
    cands: list[Cand] = []
    fp_if = _first_person_if(text)
    fit = {id(m): fits(text, m, qcl) for m in top}

    def ignored(chosen: list[Mention]) -> float:
        pen = 0.0
        for m in top:
            if any(m is c or overlaps(m, c) for c in chosen):
                continue
            if m.score >= 0.7 and fit[id(m)][1] >= 0.79:
                pen += P["ign"] * m.score
        return pen

    def negated(m: Mention, others: list[Mention]) -> bool:
        return neg_of(text, m, others) != m.flip

    for t in top:
        for var in (False, True):
            if var and t.args.count(None) != 1:
                continue
            if not var and t.args.count(None):
                continue
            tf = fit[id(t)][0]
            sc = (t.score_open if var else t.score) + P["tf"] * tf - ignored([t])
            sc += P["dist_pos"] * kc["dist"] if var else -P["nodist_pen"] * kc["dist"]
            if var and not kc["dist"]:
                sc -= P["dist_neg"]
            if t.flip:
                sc -= P["tneg"]
            sc -= 0.4 * kc["why"] + P["cf_pen1"] * kc["cf"] + P["do_pen1"] * kc["do"]
            cands.append(Cand(f"P({t.atom('X' if var else None)})", sc, "dist" if var else "prob"))
    for t in top:
        for e in top:
            if e is t or overlaps(t, e) or e.args.count(None) or (e.pred, e.args) == (t.pred, t.args) \
                    or e.score < P["e_min"]:
                continue
            tf = fit[id(t)][0]
            ef = fit[id(e)][1]
            nega = negated(e, [t])
            ev = f"not {e.atom()}" if nega else e.atom()
            ig = ignored([t, e])
            for var in (False, True):
                if var and t.args.count(None) != 1:
                    continue
                if not var and t.args.count(None):
                    continue
                tt = t.atom("X" if var else None)
                base = (t.score_open if var else t.score) + P["tf"] * tf + ef * P["e_gain"] * (e.score - P["e_off"]) \
                    - (1 - ef) * P["e_miss"] - ig + P["c2"]
                if negated(t, [e]):
                    base -= P["tneg"]
                if var:
                    base += P["dist_pos"] * kc["dist"] if kc["dist"] else -P["dist_neg"]
                    base -= 0.4 * kc["why"] + P["cf_pen"] * kc["cf"] + P["do_pen1"] * kc["do"]
                    cands.append(Cand(f"P({tt} | {ev})", base, "dist"))
                    continue
                base -= P["nodist_pen"] * kc["dist"]
                fp = fp_if(e)
                obs = base - P["do_pen"] * kc["do"] - P["cf_pen"] * kc["cf"] - P["why_pen"] * kc["why"] - (P["fp_pen"] if fp else 0.0)
                cands.append(Cand(f"P({tt} | {ev})", obs, "observe"))
                cands.append(Cand(f"why P({tt} | {ev})", base + P["why_pos"] * kc["why"] + P["why_off"]
                                  - P["cf_pen"] * kc["cf"] - P["do_pen1"] * kc["do"], "why"))
                do_sc = base + P["do_pos"] * kc["do"] + P["do_off"] - P["cf_pen"] * kc["cf"] - P["why_pen"] * kc["why"]
                cands.append(Cand(f"P({tt} | do({ev}))", do_sc, "do"))
                if fp and kc["do"] < 0.5:
                    amb = base + P["amb_gain"] - P["why_pen"] * kc["why"] - P["cf_pen"] * kc["cf"]
                    cands.append(Cand(f"P({tt} | {ev}) || P({tt} | do({ev}))", amb, "both"))
                lit = f"not {e.atom()}" if nega else e.atom()
                evid = e.atom() if nega else f"not {e.atom()}"
                cfb = base + kc["cf"] * (P["cf_cue"] * cf_cue(text, e) - P["cf_nocue"] + P["cf_tf"] * tf)
                cands.append(Cand(f"P({tt} @ {lit} | {tt}, {evid})", cfb + P["cf_pos"] * kc["cf"] + P["cf_off"], "cf"))
    return cands


def prepare(text: str, ctx: Context):
    wm = model(ctx.info)
    tx = analyse(text, wm)
    if not tx.toks:
        return None
    ments = find_mentions(tx, wm)
    return (tx, wm, ments) if ments else None


def rank(text: str, ctx: Context, prep=None, P: dict = PARAM) -> list[Cand]:
    prep = prep or prepare(text, ctx)
    if not prep:
        return []
    tx, wm, ments = prep
    best: dict[str, Cand] = {}
    for c in build_candidates(tx, wm, ments, P):
        if c.notation not in best or best[c.notation].score < c.score:
            best[c.notation] = c
    return sorted(best.values(), key=lambda c: -c.score)


def read(text: str, ctx: Context) -> Reading:
    ranked = rank(text, ctx)
    if not ranked:
        return Reading(trace=["no atom resembles the input"])
    top = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    trace = [f"{c.kind}: {c.notation} ({c.score:.2f})" for c in ranked[:3]]
    if top.score < PARAM["min_score"] or (second and top.score - second.score < PARAM["min_margin"]):
        return Reading(trace=trace, closest=[c.notation.split(" || ")[0] for c in ranked[:3]])
    return Reading(top.notation.split(" || "), trace=trace)
