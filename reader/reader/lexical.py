"""Words: tokens, stems, typos, synonyms, and a lexicon built from a world's own names."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .types import WorldInfo

DATA = Path(__file__).parent / "data"

CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not",
    "n't": " not", "'m": " am", "'re": " are", "'ll": " will", "'ve": " have", "'d": " would",
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "lemme": "let me", "dunno": "do not know",
    "imma": "i am going to", "kinda": "kind of", "sorta": "sort of", "outta": "out of",
}
CHAT = {
    "u": "you", "ur": "your", "r": "are", "y": "why", "wat": "what", "wut": "what", "whats": "what is",
    "hows": "how is", "thats": "that is", "im": "i am", "ive": "i have", "id": "i would",
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "isnt": "is not", "wasnt": "was not",
    "wont": "will not", "cant": "can not", "wouldnt": "would not", "couldnt": "could not", "hadnt": "had not",
    "havent": "have not", "arent": "are not", "werent": "were not", "shouldnt": "should not",
    "prob": "probability", "probs": "probability", "chanc": "chance", "pls": "please", "plz": "please",
    "b4": "before", "2day": "today", "2morrow": "tomorrow", "tmrw": "tomorrow", "tmr": "tomorrow",
    "w/": "with", "w/o": "without", "bc": "because", "cuz": "because", "coz": "because", "tho": "though",
    "abt": "about", "rn": "right now", "smth": "something", "sb": "somebody", "ppl": "people", "teh": "the",
    "lol": "", "lmao": "", "pls": "", "ok": "", "okay": "", "hey": "", "hmm": "", "um": "", "uh": "",
}
FUNCTION = set("""
a an the of to in on at for by with from into onto about as is are was were be been being am do does did
doing done have has had having will would shall should can could may might must not no nor and or but if
then else when whenever while given that this these those it its it's there their they them we us our you
your i me my he him his she her who whom whose what which how why where whether so than too very just
any some all each every both either neither one ones also still even ever again only really actually
chance chances probability probabilities odds likelihood likely unlikely probable probably possible
risk percent happen happens happened happening occur occurs occurred case true false get gets got going go
goes went gone suppose supposing assume assuming assumed imagine say let make makes made making force
forced ensure sure decide decided please tell know knowing known see saw seen observe observed find found
turns turned out had would've have, without unless
""".split())


# "ill" is the adjective after a linking word or before a preposition ("fell ill", "ill with flu"),
# and an apostrophe-less "i'll" otherwise ("ill take the car").
_ILL_ADJECTIVE_BEFORE = set("am is are was were be been being get gets got getting fall falls fell falling feel feels felt "
                            "feeling become becomes became seem seems seemed look looks looked very so too really more "
                            "less critically seriously gravely mentally terminally chronically probably".split())
_ILL_ADJECTIVE_AFTER = set("with from of for and or but in at to today tomorrow now again".split())


def _ill(prev: str | None, nxt: str | None) -> str:
    if nxt is None or prev in _ILL_ADJECTIVE_BEFORE or nxt in _ILL_ADJECTIVE_AFTER:
        return "ill"
    return "i will"


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    for k, v in CONTRACTIONS.items():
        if k.startswith("'") or k == "n't":
            t = t.replace(k, v)
    t = re.sub(r"[^\w'\s/%-]", " ", t)
    raw = [w.strip("'-") for w in t.split()]
    words = []
    for i, w in enumerate(raw):
        if w == "ill":
            w = _ill(raw[i - 1] if i else None, raw[i + 1] if i + 1 < len(raw) else None)
        w = CONTRACTIONS.get(w, CHAT.get(w, w))
        if w:
            words.append(w)
    return " ".join(words)


def tokens(text: str) -> list[str]:
    return normalize(text).split()


@lru_cache(maxsize=1)
def wordnet() -> dict:
    path = DATA / "wordnet.json.gz"
    if not path.exists():
        return {"synsets": [], "index": {}, "links": {}, "antonyms": {}}
    return json.loads(gzip.decompress(path.read_bytes()))


@lru_cache(maxsize=1)
def paraphrases() -> dict[str, frozenset[str]]:
    """Everyday stand-ins WordNet misses (damp/wet, crash/accident), from data/paraphrases.txt."""
    out: dict[str, set[str]] = {}
    for line in (DATA / "paraphrases.txt").read_text().splitlines():
        group = line.split("#")[0].split()
        for w in group:
            out.setdefault(w, set()).update(group)
    return {w: frozenset(g - {w}) for w, g in out.items()}


def known_word(w: str) -> bool:
    return w in FUNCTION or w in wordnet()["index"] or w in wordnet()["links"]


_IRREGULAR = """wear wore worn|take took taken|give gave given|get got gotten|ring rang rung|go went gone|run ran|
sleep slept|oversleep overslept|catch caught|break broke broken|fall fell fallen|lose lost|leave left|make made|
meet met|drive drove driven|ride rode ridden|come came|see saw seen|be was were been|have had|do did done|
know knew known|grow grew grown|throw threw thrown|blow blew blown|fly flew flown|steal stole stolen|
wake woke woken|forget forgot forgotten|choose chose chosen|freeze froze frozen|speak spoke spoken|
write wrote written|send sent|spend spent|build built|hold held|keep kept|feel felt|stand stood|sit sat|pay paid|
say said|tell told|think thought|bring brought|buy bought|fight fought|teach taught|sell sold|shake shook shaken|
lead led|feed fed|bleed bled|light lit|shoot shot|stick stuck|strike struck|sweep swept|deal dealt|mean meant|
hear heard|win won|sink sank sunk|sing sang sung|begin began begun|drink drank drunk|swim swam swum|rise rose risen|
bite bit bitten|hide hid hidden|tear tore torn|swear swore sworn|bear bore born|find found|eat ate eaten|
show showed shown|draw drew drawn|withdraw withdrew withdrawn|shrink shrank shrunk|spread spread|dry dried|
die died|lie lay lain|lay laid|rain rained|slip slipped|skip skipped|stop stopped|trip tripped|ship shipped|
child children|person people|man men|woman women|foot feet|tooth teeth|mouse mice|goose geese"""
IRREGULAR = {form: forms.split()[0] for forms in _IRREGULAR.replace("\n", "").split("|") for form in forms.split()[1:]}

_SUFFIXES = (("ies", "y"), ("ied", "y"), ("ying", "ie"), ("ves", "f"), ("sses", "ss"), ("ses", "s"), ("es", "e"),
             ("es", ""), ("s", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", ""), ("er", ""), ("est", ""),
             ("ly", ""), ("ness", ""), ("iness", "y"))
# A word the dictionary lists is its own entry, not a comparative: trigger, corner, summer.
_COMPARATIVE = {"er", "est"}


@lru_cache(maxsize=100_000)
def stem(w: str) -> str:
    """The dictionary form of w when an irregular form or a suffix rule finds one, else w."""
    if w in IRREGULAR:
        return IRREGULAR[w]
    if len(w) <= 3:
        return w
    index = wordnet()["index"]
    for suf, rep in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            if suf in _COMPARATIVE and w in index:
                break
            base = w[: len(w) - len(suf)] + rep
            if base in index or base in FUNCTION:
                return base
            if len(base) > 2 and base[-1] == base[-2] and base[:-1] in index:
                return base[:-1]
    return w


@lru_cache(maxsize=100_000)
def related(w: str) -> frozenset[str]:
    """Synonyms and derivational relatives of w from WordNet (single words only)."""
    wn = wordnet()
    out: set[str] = set()
    for i in wn["index"].get(w, []):
        out.update(wn["synsets"][i])
    for other in wn["links"].get(w, []):
        out.add(other)
        for i in wn["index"].get(other, [])[:2]:
            out.update(wn["synsets"][i])
    out |= paraphrases().get(w, frozenset())
    out.discard(w)
    return frozenset(x for x in out if " " not in x)


@lru_cache(maxsize=1)
def _opposites() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for line in (DATA / "opposites.txt").read_text().splitlines():
        if "|" not in line or line.startswith("#"):
            continue
        left, right = (side.split() for side in line.split("|"))
        for a in left:
            for b in right:
                out.setdefault(a, set()).add(b)
                out.setdefault(b, set()).add(a)
    return out


def antonyms(w: str) -> frozenset[str]:
    return frozenset(wordnet()["antonyms"].get(w, [])) | frozenset(_opposites().get(w, ()))


def edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Damerau-Levenshtein distance, giving up above cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
        if min(prev) > cap:
            return cap + 1
    return prev[-1]


def repair(w: str, vocabulary: set[str]) -> str:
    """Fix a misspelling, but only toward a word this world or the question grammar uses."""
    if w in vocabulary or known_word(w) or not w.isalpha() or len(w) < 4:
        return w
    cap = 1 if len(w) < 7 else 2
    best = min(vocabulary, key=lambda v: (edit_distance(w, v, cap), abs(len(v) - len(w))), default=None)
    if best is not None and edit_distance(w, best, cap) <= cap:
        return best
    return w


@dataclass
class Entry:
    atom: str
    phrase: str
    words: tuple[str, ...]
    source: str


@dataclass
class WorldLexicon:
    entries: list[Entry] = field(default_factory=list)
    vocabulary: set[str] = field(default_factory=set)
    expansions: dict[str, dict[str, float]] = field(default_factory=dict)

    def content(self, words) -> list[str]:
        return [stem(w) for w in words if w not in FUNCTION]


def name_words(name: str) -> list[str]:
    parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ").lower().split()
    return [p for p in parts if p]


def atom_words(atom: str) -> list[str]:
    return name_words(re.sub(r"[(),]", " ", atom))


@lru_cache(maxsize=64)
def world_lexicon(info: WorldInfo) -> WorldLexicon:
    lex = WorldLexicon()
    for atom in info.atoms:
        lex.entries.append(Entry(atom, " ".join(atom_words(atom)), tuple(atom_words(atom)), "name"))
    for pattern, phrase in info.describe:
        words = tokens(phrase)
        for atom in info.atoms:
            if _instance(pattern, atom):
                filled = _fill(pattern, atom, phrase)
                lex.entries.append(Entry(atom, filled, tuple(tokens(filled)), "describe"))
        del words
    for e in lex.entries:
        lex.vocabulary.update(w for w in e.words if w.isalpha())
    for w in list(lex.vocabulary):
        s = stem(w)
        lex.expansions.setdefault(s, {})[s] = 1.0
        for r in related(s) | related(w):
            lex.expansions[s].setdefault(stem(r), 0.7)
    return lex


def _instance(pattern: str, atom: str) -> bool:
    pn, _, pargs = pattern.partition("(")
    an, _, aargs = atom.partition("(")
    if pn != an:
        return False
    ps = [a.strip() for a in pargs.rstrip(")").split(",")] if pargs else []
    as_ = [a.strip() for a in aargs.rstrip(")").split(",")] if aargs else []
    return len(ps) == len(as_) and all(p == a or p[:1].isupper() or p.startswith("_") for p, a in zip(ps, as_))


def _fill(pattern: str, atom: str, phrase: str) -> str:
    _, _, pargs = pattern.partition("(")
    _, _, aargs = atom.partition("(")
    ps = [a.strip() for a in pargs.rstrip(")").split(",")] if pargs else []
    as_ = [a.strip() for a in aargs.rstrip(")").split(",")] if aargs else []
    for p, a in zip(ps, as_):
        if p[:1].isupper():
            phrase = re.sub(rf"\b{re.escape(p)}\b", a.replace("_", " "), phrase)
    return phrase
