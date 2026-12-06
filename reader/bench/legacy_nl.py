"""The English reader logicalmachine shipped before reader/ existed, kept verbatim as the benchmark baseline."""

from __future__ import annotations

import itertools
import re
import weakref
from dataclasses import dataclass, field

from logicalmachine.parser import ParseError
from logicalmachine.question import Question, looks_like_notation, parse_question
from logicalmachine.terms import Struct, Var, fmt, resolve, term_vars

MIN_SCORE = 0.55
AMBIGUITY_MARGIN = 0.05
NAME_TEMPLATE_DISCOUNT = 0.9
BARE_ENTITY_DISCOUNT = 0.9


CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not",
    "what's": "what is", "who's": "who is", "it's": "it is", "that's": "that is",
    "there's": "there is", "here's": "here is", "how's": "how is", "where's": "where is",
    "i'm": "i am", "i've": "i have", "i'd": "i would", "i'll": "i will",
    "we're": "we are", "we've": "we have", "we'd": "we would", "we'll": "we will",
    "you're": "you are", "they're": "they are", "let's": "let us",
}

IRREGULAR = {
    "went": "go", "gone": "go", "goes": "go", "going": "go",
    "was": "be", "were": "be", "been": "be", "being": "be", "am": "be", "is": "be", "are": "be",
    "did": "do", "does": "do", "done": "do", "had": "have", "has": "have",
    "rang": "ring", "rung": "ring", "broke": "break", "broken": "break", "ran": "run",
    "left": "leave", "got": "get", "gotten": "get", "took": "take", "taken": "take",
    "overslept": "oversleep", "slept": "sleep", "came": "come", "saw": "see", "seen": "see",
    "fell": "fall", "fallen": "fall", "caught": "catch", "made": "make", "drove": "drive",
    "driven": "drive", "rode": "ride", "ridden": "ride", "began": "begin", "begun": "begin",
    "knew": "know", "known": "know", "heard": "hear", "met": "meet", "lost": "lose",
    "won": "win", "spread": "spread", "children": "child", "people": "person", "men": "man",
    "women": "woman", "mice": "mouse", "teeth": "tooth", "feet": "foot",
}

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
}

ANTONYMS = {"off": "on", "on": "off", "dry": "wet", "wet": "dry", "closed": "open", "open": "closed",
            "absent": "present", "present": "absent", "healthy": "sick", "sick": "healthy",
            "down": "up", "up": "down", "fails": "works", "broken": "working"}

ARTICLES = {"a", "an", "the", "both", "either"}

NEGATIONS = {"not", "no", "never", "without", "false", "none", "nobody", "nothing", "neither", "nor"}

STOPWORDS = set("""
a an the this that these those it its there here
i me my mine we us our you your he him his she her they them their one someone somebody anyone
be have do will would shall should can could may might must
to of in at by for with from about as into onto upon than then so too very
and or but if when whether
what which who whom whose how why where
chance chances probability probabilities likelihood odds risk likely unlikely probable probably possible
happen occur true case still also really actually just ever again some any on until
""".split())

INTERVENE_ON = ("make sure that", "make sure", "ensure that", "ensure", "force", "make", "cause",
                "set", "turn on", "switch on", "turn", "switch", "intervene to make", "intervene on",
                "intervene", "get")
INTERVENE_OFF = ("prevent", "stop", "block", "disable", "turn off", "switch off", "forbid", "avoid",
                 "rule out", "remove")
AGENTS = ("i", "we", "you", "someone", "they", "somebody")

_AGENT_RE = "|".join(AGENTS)
_INTERVENTION_RE = re.compile(
    rf"^(?:(?:{_AGENT_RE})\s+)?(?:(?:were|was|are|am|will|would|could|can|did|do|to)\s+)?"
    rf"(?P<verb>{'|'.join(re.escape(v) for v in sorted(INTERVENE_ON + INTERVENE_OFF, key=len, reverse=True))})\b\s*(?P<rest>.*)$")
_AGENT_START = re.compile(rf"^(?:{_AGENT_RE})\b")
_OBSERVED = re.compile(r"^(?:given|knowing|we know|we see|we saw|we observe|we observed|we heard|"
                       r"it is known|it turns out)\b")


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"[a-z]+'[a-z]+", lambda m: CONTRACTIONS.get(m.group(0), m.group(0)), t)
    t = re.sub(r"([a-z]+)n't\b", r"\1 not", t)
    t = re.sub(r"'s\b", "", t)
    t = re.sub(r"[\"'`()\[\]{}]", " ", t)
    t = re.sub(r"\s*([,;])\s*", r" \1 ", t)
    return re.sub(r"\s+", " ", t).strip()


def stem(word: str) -> str:
    w = word.lower()
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w.isdigit() or len(w) <= 3:
        return w
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("es") and len(w) > 4 and (w[-3] in "sxz" or w[-4:-2] in ("ch", "sh")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]
    elif w.endswith("ion") and len(w) > 6:
        w = w[:-3]
    if w.endswith("y") and len(w) > 4:
        w = w[:-1]
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?|[A-Z][A-Za-z0-9_]*|[a-z][a-z0-9_]*", text)


def tokenize(tokens: list[str]) -> list[tuple[str, bool]]:
    out = []
    for i, tok in enumerate(tokens):
        if tok in NEGATIONS:
            continue
        if tok in NUMBER_WORDS:
            out.append((str(NUMBER_WORDS[tok]), False))
            continue
        label = len(tok) == 1 and i == len(tokens) - 1
        out.append((stem(tok), not label and (tok in STOPWORDS or IRREGULAR.get(tok) in STOPWORDS)))
    return out


def content(tokens: list[str]) -> list[str]:
    return [s for s, stop in tokenize(tokens) if not stop]


def _similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a)):
        return 0.75
    return 0.0


def _overlap(xs: list[str], ys: list[str]) -> tuple[float, set[int]]:
    pairs = sorted(((_similarity(x, y), i, j) for i, x in enumerate(xs) for j, y in enumerate(ys)), reverse=True)
    used_x, used_y, total = set(), set(), 0.0
    for sim, i, j in pairs:
        if sim <= 0:
            break
        if i in used_x or j in used_y:
            continue
        used_x.add(i)
        used_y.add(j)
        total += sim
    return total, used_y


def _negations(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t in NEGATIONS)


@dataclass(frozen=True)
class Template:
    atom: object
    phrase: str
    words: tuple[str, ...]
    slots: tuple[Var, ...]
    domains: tuple[frozenset | None, ...]
    negated: bool = False
    discount: float = 1.0


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    value: object


@dataclass
class Candidate:
    score: float
    atom: object
    template: Template
    open_vars: tuple[Var, ...]
    unmatched: tuple[str, ...]

    @property
    def label(self) -> str:
        return f'"{self.template.phrase}" -> {fmt(self.atom)} ({self.score:.2f})'


class Lexicon:
    def __init__(self, world):
        self.domains = _domains(world)
        self.types = _types(self.domains.values())
        self.constants: dict[tuple[str, ...], object] = {}
        for vals in self.domains.values():
            for v in vals:
                key = _constant_words(v)
                if key:
                    self.constants.setdefault(key, v)
        self.templates: list[Template] = []
        described = set()
        descriptions = world.descriptions()
        var_names = _slot_names(descriptions)
        for at, phrase in descriptions:
            if not isinstance(at, Struct):
                continue
            described.add(at.key)
            self.templates.append(self._template(at, phrase))
            self.templates.extend(self._lifted(at, phrase, var_names))
        for key in _user_predicates(world):
            if key not in described:
                self.templates.append(self._name_template(*key))

    def _domain(self, at: Struct, var: Var) -> frozenset | None:
        for i, a in enumerate(at.args):
            if a is var:
                d = self.domains.get((at.name, at.arity, i))
                return self.types.get(next(iter(d))) if d else None
        return None

    def _template(self, at: Struct, phrase: str, discount: float = 1.0) -> Template:
        names = {v.name: v for v in term_vars(at)}
        toks, slots = [], []
        for tok in words(phrase):
            if tok in names:
                slots.append(names[tok])
            else:
                toks.append(tok.lower())
        return Template(at, phrase, tuple(content(toks)), tuple(slots),
                        tuple(self._domain(at, v) for v in slots), _negations(toks) % 2 == 1, discount)

    def _lifted(self, at: Struct, phrase: str, var_names: dict) -> list[Template]:
        out = []
        low = [w.lower() for w in words(phrase)]
        for i, arg in enumerate(at.args):
            key = _constant_words(arg)
            if not key or term_vars(at):
                continue
            stems = [stem(w) for w in low]
            for s in range(len(stems) - len(key) + 1):
                if tuple(stems[s:s + len(key)]) == key:
                    name = var_names.get((at.name, at.arity, i), "X")
                    v = Var(name)
                    lifted_atom = Struct(at.name, at.args[:i] + (v,) + at.args[i + 1:])
                    lifted_phrase = " ".join(low[:s] + [name] + low[s + len(key):])
                    out.append(self._template(lifted_atom, lifted_phrase))
                    break
        return out

    def _name_template(self, name: str, arity: int) -> Template:
        vs = tuple(Var(chr(ord("X") + i) if i < 3 else f"V{i}") for i in range(arity))
        at = Struct(name, vs)
        phrase = " ".join([name.replace("_", " ")] + [v.name for v in vs])
        return self._template(at, phrase, NAME_TEMPLATE_DISCOUNT)

    def mentions(self, toks: list[str]) -> list[Mention]:
        out, taken = [], set()
        for key in sorted(self.constants, key=len, reverse=True):
            n = len(key)
            for s in range(len(toks) - n + 1):
                span = set(range(s, s + n))
                if tuple(toks[s:s + n]) == key and not span & taken:
                    taken |= span
                    out.append(Mention(s, s + n, self.constants[key]))
        for i, tok in enumerate(toks):
            if i in taken:
                continue
            num = _number(tok)
            if num is not None:
                out.append(Mention(i, i + 1, num))
        return sorted(out, key=lambda m: m.start)

    def match(self, clause: str, wh: bool = False) -> list[Candidate]:
        toks = tokenize([w.lower() for w in words(clause)])
        mentions = [m for m in self.mentions([s for s, _ in toks])
                    if not all(stop for _, stop in toks[m.start:m.end])]
        best: dict[object, Candidate] = {}
        order: dict[object, int] = {}
        for i, t in enumerate(self.templates):
            cand = _score(t, toks, mentions, wh)
            if cand is None:
                continue
            key = (fmt(cand.atom), cand.template.negated)
            if key not in best or cand.score > best[key].score:
                best[key] = cand
                order.setdefault(key, i)
        return sorted(best.values(), key=lambda c: (-c.score, order[(fmt(c.atom), c.template.negated)]))


def _score(t: Template, toks: list[tuple[str, bool]], mentions: list[Mention], wh: bool) -> Candidate | None:
    fill = _fill_slots(t, mentions)
    consumed = {i for m in fill.values() for i in range(m.start, m.end)}
    rest = [tok for i, (tok, stop) in enumerate(toks) if i not in consumed and not stop]
    filled = len(fill)
    open_slots = [v for v in t.slots if v not in fill]
    wh_hit = 1 if wh and open_slots else 0
    overlap, used = _overlap(list(t.words), rest)
    matched = overlap + filled + wh_hit
    size = len(t.words) + len(t.slots) + len(rest) + filled + (1 if wh else 0)
    if filled and not rest and not wh:
        return Candidate(2 * filled / (len(t.slots) + filled) * BARE_ENTITY_DISCOUNT * t.discount,
                         resolve(t.atom, {v: m.value for v, m in fill.items()}), t, tuple(open_slots), ())
    if size == 0 or matched == 0:
        return None
    score = 2 * matched / size * t.discount
    at = resolve(t.atom, {v: m.value for v, m in fill.items()})
    return Candidate(score, at, t, tuple(open_slots), tuple(w for i, w in enumerate(rest) if i not in used))


def _fill_slots(t: Template, mentions: list[Mention]) -> dict[Var, Mention]:
    if not t.slots or not mentions:
        return {}
    best, best_key = {}, (0, 0)
    options = [None] + list(range(len(mentions)))
    for combo in itertools.product(options, repeat=len(t.slots)):
        picked = [c for c in combo if c is not None]
        if len(picked) != len(set(picked)):
            continue
        if not all(c is None or _fits(mentions[c].value, d) for c, d in zip(combo, t.domains)):
            continue
        in_order = picked == sorted(picked)
        key = (len(picked), int(in_order))
        if key > best_key:
            best_key = key
            best = {v: mentions[c] for v, c in zip(t.slots, combo) if c is not None}
    return best


def _fits(value, domain: frozenset | None) -> bool:
    if domain is None:
        return True
    if isinstance(value, int):
        return any(isinstance(d, int) for d in domain) or value in domain
    return value in domain


def _number(tok: str):
    if tok.isdigit():
        return int(tok)
    return NUMBER_WORDS.get(tok)


def _constant_words(v) -> tuple[str, ...]:
    if isinstance(v, Struct) and not v.args and v.name not in ("[]", "true", "false"):
        key = tokenize(re.split(r"[_\s]+", v.name.lower()))
        if all(stop for _, stop in key):
            return ()
        return tuple(s for s, _ in key)
    return ()


def _slot_names(descriptions) -> dict:
    out = {}
    for at, _ in descriptions:
        if isinstance(at, Struct):
            for i, a in enumerate(at.args):
                if isinstance(a, Var):
                    out.setdefault((at.name, at.arity, i), a.name)
    return out


_META_PREDS = {("describe", 2), ("query", 1), ("evidence", 1), ("evidence", 2)}


def _user_clauses(world):
    kb = world.kb
    seen_prob = set()
    for key, entries in kb.preds.items():
        if key in kb.library or key in _META_PREDS:
            continue
        for e in entries:
            if e.kind == "rule":
                yield e.rule.head, _literals(e.rule.body)
            elif e.prob.id not in seen_prob:
                seen_prob.add(e.prob.id)
                for _p, h in e.prob.heads:
                    yield h, _literals(e.prob.body)


def _user_predicates(world) -> list[tuple[str, int]]:
    kb = world.kb
    return sorted(k for k in kb.preds if k not in kb.library and k not in _META_PREDS and k[1] <= 2)


def _literals(body) -> list[Struct]:
    out, stack = [], [body]
    while stack:
        t = stack.pop()
        if isinstance(t, Struct) and t.name in (",", ";", "->") and len(t.args) == 2:
            stack.extend(t.args)
        elif isinstance(t, Struct) and t.name in ("\\+", "not") and len(t.args) == 1:
            stack.append(t.args[0])
        elif isinstance(t, Struct):
            out.append(t)
    return out


def _domains(world) -> dict[tuple[str, int, int], set]:
    dom: dict[tuple, set] = {}
    clauses = list(_user_clauses(world))
    for at, _ in world.descriptions():
        if isinstance(at, Struct):
            clauses.append((at, []))
    for head, body in clauses:
        for lit in [head] + body:
            for i, a in enumerate(lit.args):
                if _is_constant(a):
                    dom.setdefault((lit.name, lit.arity, i), set()).add(a)
            if lit.key == ("between", 3) and all(isinstance(x, int) for x in lit.args[:2]):
                lo, hi = lit.args[:2]
                if hi - lo <= 1000:
                    dom.setdefault(("between", 3, 2), set()).update(range(lo, hi + 1))
    for _ in range(8):
        changed = False
        for head, body in clauses:
            for i, a in enumerate(head.args):
                if not isinstance(a, Var):
                    continue
                target = dom.setdefault((head.name, head.arity, i), set())
                before = len(target)
                for lit in body:
                    for j, b in enumerate(lit.args):
                        if b is a:
                            target |= dom.get((lit.name, lit.arity, j), set())
                changed |= len(target) != before
        if not changed:
            break
    return {k: v for k, v in dom.items() if v}


def _types(domains) -> dict[object, frozenset]:
    groups: list[set] = []
    for d in domains:
        merged = set(d)
        for g in [g for g in groups if g & merged]:
            merged |= g
            groups.remove(g)
        groups.append(merged)
    return {v: frozenset(g) for g in groups for v in g}


def _is_constant(a) -> bool:
    return (isinstance(a, Struct) and not a.args and a.name not in ("[]", "true", "false")) or (
        isinstance(a, int) and not isinstance(a, bool))


_LEXICONS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def lexicon(world) -> Lexicon:
    stamp = (len(world.sources), sum(len(v) for v in world.kb.preds.values()))
    cached = _LEXICONS.get(world)
    if cached and cached[0] == stamp:
        return cached[1]
    lex = Lexicon(world)
    _LEXICONS[world] = (stamp, lex)
    return lex


@dataclass
class Match:
    role: str
    text: str
    literal: object
    positive: bool
    phrase: str
    score: float
    note: str = ""

    def __str__(self) -> str:
        lit = fmt(self.literal) if self.positive else f"not {fmt(self.literal)}"
        if self.role == "do":
            lit = f"do({lit})"
        elif self.role == "cf":
            lit = f"had {lit}"
        extra = f"; {self.note}" if self.note else ""
        return f'{self.role:8} "{self.text}" -> {lit}  (phrase "{self.phrase}", score {self.score:.2f}{extra})'


@dataclass
class Translation:
    """What the English meant. ``question`` is None when a clause could not be read."""
    text: str
    pattern: str
    question: Question | None = None
    matches: list[Match] = field(default_factory=list)
    problem: str | None = None
    candidates: list[str] = field(default_factory=list)
    as_action: Question | None = None
    ambiguous: list[str] = field(default_factory=list)

    def notation(self) -> str | None:
        return self.question.notation() if self.question else None

    def trace(self) -> list[str]:
        lines = [f"pattern: {self.pattern}"]
        lines += [str(m) for m in self.matches]
        if self.problem:
            lines.append(f"problem: {self.problem}")
        return lines

    def __str__(self) -> str:
        head = f"I read that as: {self.notation()}" if self.question else "I could not read that."
        return "\n".join([head] + ["  " + line for line in self.trace()])


class _Unreadable(Exception):
    def __init__(self, problem: str, candidates: list[str]):
        super().__init__(problem)
        self.problem = problem
        self.candidates = candidates


@dataclass
class _Literal:
    atom: object
    positive: bool
    open_vars: tuple[Var, ...]
    match: Match
    unmatched: tuple[str, ...] = ()
    agentive: bool = False


def _read_clause(lex: Lexicon, clause: str, role: str, wh: bool = False) -> _Literal:
    toks = words(clause)
    negative = _negations(toks) % 2 == 1
    cands = lex.match(clause, wh)
    for i, tok in enumerate(toks):
        if tok in ANTONYMS:
            flipped = lex.match(" ".join(toks[:i] + [ANTONYMS[tok]] + toks[i + 1:]), wh)
            if flipped and (not cands or flipped[0].score > cands[0].score):
                cands, negative = flipped, not negative
    if not cands or cands[0].score < MIN_SCORE:
        closest = [c.label for c in cands[:3]]
        raise _Unreadable(f'nothing in this world matches "{clause}"'
                          + (f"; closest: {'; '.join(closest)}" if closest else ""), closest)
    top = cands[0]
    rivals = [c for c in cands[1:] if top.score - c.score < AMBIGUITY_MARGIN
              and not _same_reading(c, top) and c.template.phrase.lower() != top.template.phrase.lower()]
    if rivals:
        labels = [c.label for c in [top] + rivals[:3]]
        raise _Unreadable(f'"{clause}" is ambiguous: {"; ".join(labels)}', labels)
    if top.open_vars and not wh and top.unmatched:
        names = ", ".join(v.name for v in top.open_vars)
        unknown = [w for w in words(clause) if stem(w) in top.unmatched] or list(top.unmatched)
        raise _Unreadable(f'in "{clause}" I do not know {", ".join(repr(w) for w in unknown)}; '
                          f'{names} stays unknown in {top.label}', [top.label])
    positive = negative == top.template.negated
    note = ", ".join(f"{v.name} left open" for v in top.open_vars)
    m = Match(role, clause, top.atom, positive, top.template.phrase, top.score, note)
    return _Literal(top.atom, positive, top.open_vars, m, top.unmatched)


def _same_reading(a: Candidate, b: Candidate) -> bool:
    return fmt(a.atom) == fmt(b.atom) and a.template.negated == b.template.negated


def _read_condition(lex: Lexicon, clause: str, agentive_do: bool = False, inherit: str | None = None):
    observed = bool(_OBSERVED.match(clause))
    clause = re.sub(r"^(?:suppose|supposing|assume|assuming|given|if|when|knowing|provided|"
                    r"we know|we see|we saw|we observe|we observed|we heard|it is known|it turns out|"
                    r"in case)\s+(?:that\s+)?", "", clause).strip()
    m = _INTERVENTION_RE.match(clause)
    if m and (_AGENT_START.match(clause) or not inherit):
        verb = m.group("verb")
        off = verb in INTERVENE_OFF
        verb_words = set(content(verb.split()))
        try:
            whole = _read_clause(lex, clause, "evidence")
            phrase_words = set(content(words(whole.match.phrase.lower())))
            if verb_words and verb_words <= phrase_words:
                whole.agentive = not observed and bool(_AGENT_START.match(clause))
                return whole, "evidence"
        except _Unreadable:
            pass
        lit = _read_clause(lex, m.group("rest"), "do")
        lit.match.text = clause
        lit.match.note = (lit.match.note + "; " if lit.match.note else "") + f'intervention "{verb}"'
        if off:
            lit.positive = not lit.positive
            lit.match.positive = lit.positive
        return lit, "do"
    if inherit == "do" and not _AGENT_START.match(clause) and not _has_verb(clause):
        lit = _read_clause(lex, clause, "do")
        return lit, "do"
    if agentive_do and _AGENT_START.match(clause):
        lit = _read_clause(lex, clause, "do")
        lit.match.note = (lit.match.note + "; " if lit.match.note else "") + '"what if" intervention'
        return lit, "do"
    lit = _read_clause(lex, clause, "evidence")
    lit.agentive = not observed and bool(_AGENT_START.match(clause))
    return lit, "evidence"


_VERBISH = {"is", "are", "was", "were", "be", "been", "has", "have", "had", "does", "did", "do", "will"}


def _has_verb(clause: str) -> bool:
    toks = words(clause)
    return bool(set(toks) & _VERBISH) or bool(toks and toks[0] in ("it", "there", "he", "she", "they"))


def _distribute(lex: Lexicon, clauses: list[str]) -> list[str]:
    out = list(clauses)
    for i, clause in enumerate(out):
        if not _bare_entity(lex, clause):
            continue
        for later in out[i + 1:]:
            predicate = _drop_first_mention(lex, later)
            if predicate is not None:
                out[i] = f"{clause} {predicate}"
                break
    return out


def _bare_entity(lex: Lexicon, clause: str) -> bool:
    raw = [w.lower() for w in words(clause) if w.lower() not in NEGATIONS]
    covered = {i for m in lex.mentions([stem(w) for w in raw]) for i in range(m.start, m.end)}
    return bool(covered) and all(i in covered or w in ARTICLES for i, w in enumerate(raw))


def _drop_first_mention(lex: Lexicon, clause: str) -> str | None:
    raw = [w.lower() for w in words(clause)]
    stems = [stem(w) for w in raw]
    found = lex.mentions(stems)
    if not found:
        return None
    m = found[0]
    rest = raw[:m.start] + raw[m.end:]
    return " ".join(rest) if any(len(w) > 1 for w in content(rest)) else None


def _split_clauses(text: str) -> list[str]:
    parts = re.split(r"\s*,\s*(?:and\s+|but\s+)?|\s*;\s*|\s+and\s+|\s+but\s+|\s+as well as\s+", text)
    return [p.strip() for p in parts if p and p.strip(" ,")]


_PROB_PREFIX = re.compile(
    r"^(?:(?:tell me|estimate|give me|compute|calculate)\s+)?"
    r"(?:(?:what|how high|how big)\s+(?:is|are|was|would be|will be)\s+)?(?:the\s+)?"
    r"(?:chances?|probability|likelihood|odds|risk)\s+(?:is\s+)?(?:that|of|for|it)?\s*"
    r"|^how\s+(?:likely|probable)\s+(?:is it that|is it|are|is|was|were|will|would|does|do|did)?\s*"
    r"|^(?:is it|it is)\s+(?:likely|probable|possible|true)\s+that\s+"
    r"|^(?:will|would|does|do|did|is|are|am|was|were|can|could|might|may|has|have|should)\s+")

_COND_WORDS = (r"given that|given|if|when|whenever|assuming that|assuming|provided that|provided|supposing|"
               r"suppose|in case|knowing that|after|unless|without")
_NEGATING_COND = ("unless", "without")
_COND_SPLIT = re.compile(rf"\s+(?:,\s*)?({_COND_WORDS})\s+")
_LEADING_COND = re.compile(
    rf"^(?P<w>what if|{_COND_WORDS})\s+(?P<cond>.+?)(?:\s*,\s*|\s+(?=(?:then\s+)?"
    r"(?:will|would|what|how|who|which|could|can|might|should|is it)\b))(?:then\s+)?(?P<q>.+)$")
_WHY = re.compile(r"^(?:why|explain(?:\s+why)?|how come)\b\s*(?P<body>.*)$")
_WH = re.compile(r"^(?:who|whom|which|what(?!\s+if\b))\b\s*(?P<body>.*)$")
_CF_TAIL = re.compile(
    r"^(?:would|will|could|might)\s+(?P<x>.+?)\s+(?P<w>if|had)\s+(?P<y>.+)$")
_CF_HAD_FIRST = re.compile(r"^had\s+(?P<y>.+?)\s*,?\s+(?:would|will|could|might)\s+(?P<x>.+)$")
_CF_WITHOUT = re.compile(r"^(?:would|could|might)\s+(?P<x>.+?\bhave\b.+?)\s+(?P<y>without\s+.+)$")


@dataclass
class _Reading:
    pattern: str
    target: str
    conditions: list[str]
    kind: str = "prob"
    wh: bool = False
    what_if: bool = False
    cf: str | None = None


def _counterfactual_antecedent(y: str) -> str:
    y = re.sub(r"\b(?:had|been|happened|occurred|have)\b", " ", y)
    return re.sub(r"\s+", " ", y).strip()


def _shape(q: str) -> _Reading:
    q = q.strip(" ?.!")
    m = _CF_HAD_FIRST.match(q)
    if m:
        return _Reading("counterfactual (had Y, would X)", m.group("x"), [], cf=_counterfactual_antecedent(m.group("y")))
    m = _LEADING_COND.match(q)
    if m and re.match(r"^(?:would|could|might)\b", m.group("q")) and re.search(r"\bhad\b", m.group("cond")):
        return _Reading("counterfactual (if Y had, would X)", _strip_prob_prefix(m.group("q")), [],
                        cf=_counterfactual_antecedent(m.group("cond")))
    m = _CF_WITHOUT.match(q)
    if m:
        return _Reading("counterfactual (would X have, without Y)", m.group("x"), [], cf=m.group("y"))
    m = _CF_TAIL.match(q)
    if m and (m.group("w") == "had" or re.search(r"\bhad\b", m.group("y")) or re.search(r"\bhave\b", m.group("x"))):
        return _Reading("counterfactual (would X if Y had)", m.group("x"), [],
                        cf=_counterfactual_antecedent(m.group("y")))
    m = _LEADING_COND.match(q)
    if m:
        inner = _shape(m.group("q"))
        lead = _split_clauses(m.group("cond"))
        if m.group("w") in _NEGATING_COND:
            lead = [f"not {c}" for c in lead]
        elif _OBSERVED.match(m.group("w")):
            lead = [f"{m.group('w')} {c}" for c in lead]
        inner.conditions = lead + inner.conditions
        inner.what_if = m.group("w") == "what if"
        inner.pattern = f"leading condition ({m.group('w')}) + {inner.pattern}"
        return inner
    m = re.match(r"^what if\s+(?P<cond>.+)$", q)
    if m:
        return _Reading("what if (no question)", "", _split_clauses(m.group("cond")), what_if=True)
    m = _WHY.match(q)
    if m:
        target, conds = _split_body(m.group("body"))
        return _Reading("why question", target, conds, kind="why")
    m = _WH.match(q)
    if m and not _PROB_PREFIX.match(q):
        body = m.group("body")
        head = body.split(" ", 1)
        target, conds = _split_body(body)
        if head[0] not in STOPWORDS and head[0] not in NEGATIONS and len(head) == 2:
            t2, c2 = _split_body(head[1])
            if t2.strip():
                target, conds = t2, c2
        return _Reading("who/which question", target, conds, wh=True)
    body = _strip_prob_prefix(q)
    target, conds = _split_body(body)
    name = "probability question" if body != q else "bare statement"
    return _Reading(name, target, conds)


def _strip_prob_prefix(q: str) -> str:
    for _ in range(2):
        q = _PROB_PREFIX.sub("", q, count=1).strip()
    return q


def _split_body(body: str) -> tuple[str, list[str]]:
    m = _COND_SPLIT.search(" " + body)
    if not m:
        return body.strip(), []
    start = m.start() - 1 if m.start() > 0 else 0
    target = body[:max(start, 0)].strip(" ,")
    rest = body[m.end() - 1:].strip()
    conds = []
    pieces = re.split(rf"\s*,?\s*\b(?:and\s+)?({_COND_WORDS})\b\s+", rest)
    words_and_pieces = [m.group(1)] + pieces
    for word, piece in zip(words_and_pieces[::2], words_and_pieces[1::2]):
        for clause in _split_clauses(piece):
            if word in _NEGATING_COND:
                clause = f"not {clause}"
            elif _OBSERVED.match(word):
                clause = f"{word} {clause}"
            conds.append(clause)
    return target, conds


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
    lex = lexicon(world)
    if not lex.templates:
        return None
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+|[?!]+$", normalize(raw)) if s and s.strip(" .?!")]
    if not sentences:
        return None
    statements, question = sentences[:-1], sentences[-1].strip(" .?!")
    reading = _shape(question)
    try:
        return _assemble(raw, lex, statements, reading)
    except _Unreadable as e:
        return Translation(raw, reading.pattern, problem=e.problem, candidates=e.candidates)


def _assemble(raw: str, lex: Lexicon, statements: list[str], r: _Reading) -> Translation:
    matches: list[Match] = []
    evidence: list[tuple[object, bool]] = []
    do: dict = {}
    agentive: list[tuple[object, bool, str]] = []

    def add_condition(clause: str, what_if: bool, inherit: str | None) -> str:
        lit, kind = _read_condition(lex, clause, what_if, inherit)
        lit.match.role = kind
        matches.append(lit.match)
        _require_ground(lit, clause)
        if kind == "do":
            do[lit.atom] = lit.positive
        elif (lit.atom, lit.positive) not in evidence:
            evidence.append((lit.atom, lit.positive))
            if lit.agentive:
                agentive.append((lit.atom, lit.positive, clause))
        return kind

    for s in statements:
        prev = None
        for clause in _distribute(lex, _split_clauses(s.strip(" .!?"))):
            prev = add_condition(clause, False, prev)

    target_text = r.target
    if r.kind == "why" and not target_text and evidence:
        target_text = None
    if target_text == "":
        if r.conditions:
            raise _Unreadable("I see the conditions but not what to estimate; "
                              'add a question, as in "what if we ..., will X happen?"', [])
        raise _Unreadable("I could not find what to estimate", [])
    if target_text is None:
        atom, pos = evidence.pop()
        target_lits = [(atom, pos)]
        next(m for m in reversed(matches) if m.role == "evidence").role = "target"
        open_vars: tuple = ()
    else:
        target_lits, open_vars = _read_target(lex, target_text, r.wh, matches)

    prev = None
    for clause in _distribute(lex, r.conditions):
        prev = add_condition(clause, r.what_if, prev)

    cf = None
    if r.cf is not None:
        lit = _read_clause(lex, r.cf, "cf")
        _require_ground(lit, r.cf)
        matches.append(lit.match)
        cf = {lit.atom: lit.positive}
        observed = {a for a, _ in evidence}
        if len(target_lits) == 1 and not open_vars and target_lits[0][0] not in observed:
            evidence.append(target_lits[0])
        if lit.atom not in observed:
            evidence.append((lit.atom, not lit.positive))

    target = _combine(target_lits)
    names = {v.name: v for v in open_vars}
    q = Question(r.kind, target, evidence=evidence, do=do, cf=cf, varnames=names)
    as_action = None
    switch = [(a, pos) for a, pos, _ in agentive if (a, pos) in evidence]
    if switch and cf is None:
        as_action = Question(r.kind, target, evidence=[e for e in evidence if e not in switch],
                             do={**do, **dict(switch)}, varnames=names)
    return Translation(raw, r.pattern, q, matches, as_action=as_action,
                       ambiguous=[c for a, pos, c in agentive if (a, pos) in switch])


def _read_target(lex: Lexicon, text: str, wh: bool, matches: list[Match]):
    parts = _distribute(lex, _split_clauses(text))
    whole_err = None
    whole = None
    try:
        whole = _read_clause(lex, text, "target", wh)
    except _Unreadable as e:
        whole_err = e
    if len(parts) > 1:
        try:
            lits = [_read_clause(lex, p, "target", wh) for p in parts]
            if whole is None or whole.unmatched or min(lit.match.score for lit in lits) > whole.match.score:
                matches.extend(lit.match for lit in lits)
                return [(lit.atom, lit.positive) for lit in lits], tuple(v for lit in lits for v in lit.open_vars)
        except _Unreadable:
            pass
    if whole is None:
        raise whole_err
    matches.append(whole.match)
    return [(whole.atom, whole.positive)], whole.open_vars


def _combine(lits: list[tuple[object, bool]]):
    terms = [a if pos else Struct("not", (a,)) for a, pos in lits]
    out = terms[-1]
    for t in reversed(terms[:-1]):
        out = Struct(",", (t, out))
    return out


def _require_ground(lit: _Literal, clause: str):
    if lit.open_vars:
        names = ", ".join(v.name for v in lit.open_vars)
        raise _Unreadable(f'"{clause}" leaves {names} unspecified; name who or what', [])
