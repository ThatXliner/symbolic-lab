"""Candidate `frame`: parse the sentence with a small chart grammar, then ground each clause to an atom.

The grammar knows only English question structure: which stretch of words is the
thing asked about, which stretches are conditions, and how each condition was
introduced (if, given, suppose, had ..., a bare statement). It never looks at
the world. Grounding then maps each stretch to one of the world's atoms through
the predicate names, the argument constants, and any `describe` phrases.
A sentence usually has several parses; the one whose clauses ground best wins,
and a sentence with no parse that grounds is not read at all.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from . import lexical as L
from .types import Context, Reading, WorldInfo

# ---------------------------------------------------------------- words

NEGATORS = {"not", "no", "never", "none", "neither", "nor", "nobody", "nothing"}
PREPOSITIONS = {"by", "on", "in", "at", "from", "into", "for", "with", "until", "before", "after", "during"}
NAME_GLUE = {"to", "of", "in", "on", "is", "a", "an", "by", "the", "as", "at", "be", "this"}
STOP = (L.FUNCTION | NEGATORS | {
    "me", "mine", "myself", "ourselves", "someone", "somebody", "something", "anything", "anyone", "everyone",
    "today", "tonight", "tomorrow", "yesterday", "now", "currently", "morning's", "there", "here",
    "anyway", "anyways", "anyhow", "regardless", "nonetheless", "though", "although", "however", "yet", "already",
    "more", "less", "most", "least", "much", "many", "such", "like", "than", "rather", "quite", "pretty",
    "maybe", "perhaps", "basically", "exactly", "certainly", "definitely", "simply", "somehow", "always",
    "usually", "often", "sometimes", "typically", "normally", "generally", "necessarily",
    "think", "guess", "wonder", "wondering", "curious", "mean", "means", "meant", "expect", "expected",
    "seem", "seems", "appear", "appears", "look", "looks", "become", "becomes", "became", "end", "ends", "ended",
    "come", "comes", "came", "stay", "stays", "stayed", "keep", "keeps", "kept", "remain", "remains", "remained",
    "thing", "things", "kind", "sort", "bit", "lot", "time", "point", "fact", "matter", "information",
    "other", "another", "else", "same", "own", "per", "via", "because", "since", "until", "before", "after",
    "during", "about", "around", "over", "out", "off", "up", "down", "back", "away", "through", "under",
    "s", "t", "d", "ll", "re", "ve", "m", "etc", "eh", "hm", "yeah", "well", "right", "sure", "kinda",
    "deliberately", "intentionally", "purposely", "purpose", "intervention", "intervene", "intervening",
    "artificially", "manually", "forcibly", "forces", "forcing", "ensures", "ensured", "ensuring", "guarantee",
    "guaranteed", "guarantees", "cause", "causes", "caused", "causing", "trigger", "triggers", "triggered",
    "stage", "stages", "staged", "arrange", "arranged", "arranges", "induce", "induced", "induces",
    "question", "answer", "explain", "explanation", "reason", "reasons", "change", "changes", "affect",
    "affects", "odds", "likelihood", "distribution", "probable", "probably", "situation", "scenario", "world",
    "whichever", "whatever", "ones", "each", "what's", "would've", "event", "result", "outcome", "actually",
    "wanna", "start", "starts", "started", "begin", "begins", "whole", "entire", "also", "too", "either",
}) - {"case", "true", "false"}
STOP |= {"case"}

MY_CHAT = {
    "wouldve": "would have", "couldve": "could have", "shouldve": "should have", "mightve": "might have",
    "theres": "there is", "theyre": "they are", "hes": "he is", "shes": "she is", "whos": "who is",
    "whys": "why is", "youre": "you are", "weve": "we have", "theyve": "they have", "theyd": "they would",
    "wed": "we would", "hed": "he would", "thered": "there had", "n": "and", "thru": "through",
    "aint": "is not", "lets": "let us", "gon": "going", "tryna": "trying to", "bday": "birthday",
    "fri": "friday", "mon": "monday", "sat": "saturday", "sun": "sunday", "wk": "week", "wknd": "weekend",
    "hasnt": "has not", "wasnt": "was not", "werent": "were not", "neednt": "need not", "whatre": "what are",
    "hows": "how is", "bout": "about", "rlly": "really", "def": "", "tbh": "", "btw": "", "idk": "", "fyi": "",
    "w": "with", "vs": "versus", "ya": "you", "yall": "you", "em": "them", "da": "the", "dat": "that",
}
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
ORDINALS = {w: str(i + 1) for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
MONTHS = {m: str(i + 1) for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
MONTH_ABBR = {"jan": "1", "feb": "2", "mar": "3", "apr": "4", "jun": "6", "jul": "7", "aug": "8",
              "sep": "9", "sept": "9", "oct": "10", "nov": "11", "dec": "12"}
ONE_BLOCKERS = {"at", "least", "the", "which", "no", "any", "some", "every", "each", "this", "that", "only"}

def able_bases(w: str) -> set[str]:
    """`reachable` is what can be reached: its verb, when the dictionary knows it."""
    if len(w) < 7 or not w.endswith(("able", "ible")):
        return set()
    base = w[:-4]
    return {b for b in (base, base + "e", base[:-1] if base[-1:] == base[-2:-1] else "") if b and L.known_word(b)}


# Opposites that are two sides of one event or two kinds of one thing, not a thing and its absence.
CONVERSES = set("""give take buy sell lend borrow send receive come go push pull teach learn boy girl son
daughter man woman male female brother sister husband wife mother father parent child day night first last
question answer start end begin""".split())
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
WEEKDAY_ABBR = {"mon": 0, "tue": 1, "tues": 1, "wed": 2, "weds": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4,
                "sat": 5, "sun": 6}
IRREGULAR_PAST = set("""given taken gone done seen shown known broken fallen eaten worn born
was were had did got went took left lost broke fell gave made came saw caught slept
overslept rang woke ran felt kept held said told thought knew found became began stood sat met paid sent
spent built heard wore drove rode ate drank forgot chose rose flew grew threw blew hit let shut""".split())
STATIVE = set("""am are is was were have has had do does did will would can could should might may must
never not got get""".split())
DO_WORDS = set("""make makes made making force forces forced forcing ensure ensures ensured ensuring sure
deliberately intentionally purposely purpose intervention intervene intervening somehow artificially manually
forcibly decide decides decided guarantee guaranteed guarantees cause causes caused trigger triggers triggered
stage stages staged arrange arranged induce induced set sets setting rig rigged impose imposes imposed
tamper tampers tampered""".split())
FACT_DO_WORDS = DO_WORDS - {"decide", "decides", "decided", "set", "sets", "setting", "sure"}
DO_VERBS_POS = set("""force make ensure cause trigger stage induce guarantee give put let get keep create
start set arrange switch turn activate enable""".split())
DO_VERBS_NEG = set("""prevent stop block remove disable eliminate avoid cure cancel""".split())
AGENT_PRONOUNS = {"i", "we", "you", "they", "someone", "somebody"}
AGENT_DO_VERBS = DO_VERBS_NEG | {"force", "make", "ensure"}
DETERMINERS = set("the a an my our your his her their them him it this that these those out with".split())

OFF_VERBS = set("""go goes went gone going set sets setting kick kicks kicked rub rubs rubbed wear wears wore
worn slip slips take takes took pay pays paid call calls called head heads headed cut cuts drop drops dropped
get gets got start starts started fall falls fell""".split())
SUBJECT_STARTS = set("i we you he she it they there the a an my our his her their that this".split())
HAD_BLOCKERS = SUBJECT_STARTS | {"have", "has", "had", "not", "never", "who", "which", "and"}
PASSIVE_BEFORE = {"is", "was", "are", "were", "be", "been", "being", "gets", "got", "get", "deliberately"}
IMPERATIVE_OBJECT = set("the a an my our your his her their them him out".split())
AUX = set("will is are am was were do does did has have can could should might may shall must".split())
WH = {"which", "who", "whom", "what", "how", "where", "whose"}
GOOD_STATE = set("ok okay fine good normal working healthy clean solid intact reliable punctual safe".split())
MOTION_VERBS = set("get go travel commute come head journey getting going traveling travelling".split())
MEANS_NOUNS = set("way route mode means transport transportation option vehicle".split())
CHOICE_WORDS = set("take use ride choose pick select mode route means transport".split())
SEPS = {",", ".", "?"}

PHRASES = [  # (words, category), longest first after sorting
    ("what happens if", "WHATIF"), ("what would happen if", "WHATIF"), ("what if", "WHATIF"),
    ("how about if", "WHATIF"), ("suppose that", "SUPPOSE"), ("suppose", "SUPPOSE"), ("supposing", "SUPPOSE"),
    ("imagine that", "SUPPOSE"), ("imagine", "SUPPOSE"), ("pretend", "SUPPOSE"), ("let us say", "SUPPOSE"),
    ("say", "SUPPOSE"), ("assume that", "SUPPOSE"), ("assume", "SUPPOSE"),
    ("if only", "IFONLY"), ("even if", "IF"), ("if", "IF"), ("in case", "IF"), ("provided that", "IF"),
    ("given that", "GIVEN"), ("given", "GIVEN"), ("knowing that", "GIVEN"), ("knowing", "GIVEN"),
    ("we know that", "GIVEN"), ("we know", "GIVEN"), ("i know that", "GIVEN"), ("i know", "GIVEN"),
    ("we saw that", "GIVEN"), ("we see that", "GIVEN"), ("we observe that", "GIVEN"),
    ("we observed that", "GIVEN"), ("it is known that", "GIVEN"), ("now that", "GIVEN"),
    ("seeing that", "GIVEN"), ("seeing as", "GIVEN"), ("considering that", "GIVEN"), ("considering", "GIVEN"),
    ("assuming that", "GIVEN"), ("assuming", "GIVEN"), ("conditional on", "GIVEN"), ("conditioned on", "GIVEN"),
    ("it turns out that", "GIVEN"), ("it turns out", "GIVEN"), ("turns out", "GIVEN"), ("in light of", "GIVEN"),
    ("on days when", "WHEN"), ("on a day when", "WHEN"), ("on a day with", "WHEN"), ("on days with", "WHEN"),
    ("on a day where", "WHEN"), ("in the event that", "WHEN"), ("in the event of", "WHEN"),
    ("as soon as", "WHEN"), ("when", "WHEN"), ("whenever", "WHEN"), ("once", "WHEN"), ("after", "WHEN"),
    ("while", "WHEN"), ("with", "WITH"), ("during", "WITH"), ("amid", "WITH"),
    ("without", "WITHOUT"), ("absent", "WITHOUT"),
    ("would", "WOULD"), ("why", "WHY"), ("how come", "WHY"), ("explain", "EXPLAIN"),
    ("tell me why", "EXPLAIN"), ("and", "AND"), ("plus", "AND"), ("but", "AND"), ("while also", "AND"),
    ("lead to", "CAUSE"), ("leads to", "CAUSE"), ("led to", "CAUSE"), ("result in", "CAUSE"),
    ("results in", "CAUSE"), ("mean", "CAUSE"), ("means", "CAUSE"), ("imply", "CAUSE"), ("implies", "CAUSE"),
    ("suggest", "CAUSE"), ("suggests", "CAUSE"), ("make", "CAUSE"), ("makes", "CAUSE"), ("change", "CAUSE"),
    ("changes", "CAUSE"), ("affect", "CAUSE"), ("affects", "CAUSE"), ("raise", "CAUSE"), ("raises", "CAUSE"),
    ("increase", "CAUSE"), ("increases", "CAUSE"), ("tell us about", "CAUSE"), ("say about", "CAUSE"),
    ("tell me about", "CAUSE"), ("explains", "CAUSE"), ("point to", "CAUSE"), ("points to", "CAUSE"),
    ("indicate", "CAUSE"), ("indicates", "CAUSE"),
    ("follow from", "GIVEN"), ("follows from", "GIVEN"), ("result from", "GIVEN"), ("results from", "GIVEN"),
    ("make sure that", "DOV"), ("make sure", "DOV"), ("make it so", "DOV"), ("see to it that", "DOV"),
    ("rule out", "DOVN"), ("rules out", "DOVN"), ("ruled out", "DOVN"), ("switch off", "DOVN"),
    ("switched off", "DOVN"), ("turn off", "DOVN"), ("turned off", "DOVN"), ("shut off", "DOVN"),
    ("take away", "DOVN"), ("took away", "DOVN"), ("get rid of", "DOVN"), ("got rid of", "DOVN"),
]
PHRASES.sort(key=lambda p: -len(p[0].split()))
PHRASE_INDEX: dict[str, list[tuple[tuple[str, ...], str]]] = {}
for _p, _c in PHRASES:
    PHRASE_INDEX.setdefault(_p.split()[0], []).append((tuple(_p.split()), _c))

FILLER_RE = re.compile(
    r"\b(it is false that|it is not true that|it is not the case that|anything other than|anything but|"
    r"anything except|other than|rather than|instead of|free of|free from|clear of|from getting|from being|"
    r"from happening|absence of|lack of|fails to|failed to|fail to|unable to)\b|\b(no matter what|all the same|in that case|at some point|by any chance|in general|at all|for sure|"
    r"with no other information|with nothing else known|knowing nothing else|all else equal|"
    r"on any given day|just|really|please|exactly|so to speak|i wonder|tell me|do you think|"
    r"quick question|out of curiosity|in this one|this time|after all|in the end)\b")
QP_RE = re.compile(
    r"\b(?:give me the (?:probability|odds|chance|chances)"
    r"|(?:(?:what|how much) (?:is|are|was|were|would be) )?(?:the |my |our )?"
    r"(?:probability|probabilities|chance|chances|odds|likelihood|risk)(?: (?:is|are) (?:it|there))?(?: of| that)?"
    r"|how (?:likely|probable|probability|plausible|possible|often|sure|certain|confident)"
    r"(?: (?:is|are|am|was|were|will|would)(?: it| there)?(?: be)?)?(?: that)?"
    r"|is it (?:likely|probable|possible) that"
    r"|(?:more |most |less |very |also )*(?:likely|probable|probably)(?: or less likely)?(?: that)?)\b")

PARTICLE = 0.5   # weight of `up`, `off`, `out` in a predicate's name or phrase
HARD = 9.0   # reading this marker as a plain word is not allowed
DEMOTE = {"IF": HARD, "IFONLY": HARD, "GIVEN": HARD, "WHEN": HARD, "SUPPOSE": HARD, "WHATIF": HARD,
          "WITHOUT": HARD, "CAUSE": 0.0, "WITH": 0.05, "HAD": 0.2, "AND": 0.15, "QP": 0.4, "WH": 0.3,
          "WHY": 1.0, "EXPLAIN": 1.0, "WOULD": 0.3, "AUX": 0.0, "DOV": 0.0, "DOVN": 0.0}
WORLD_WORD_DEMOTE = 0.3
ASPECT = 0.06   # outweighs the bonus for the author's own spelling
STATE_WORDS = {"by", "already"}
EVENT_WORDS = {"on", "during"}
INACTIVE = {"silent", "quiet", "inactive", "dormant"}   # `the alarm stays silent`: the thing is not happening
KEEP_LOSE = {"keep", "retain"}
LOSE = {"lose", "loses", "losing", "lost"}
PERFECT_AUX = {"has", "have", "had", "having", "hasnt", "havent", "hadnt"}
QSTART = {"QP", "AUX", "WH", "WOULD", "WHY", "EXPLAIN"}
COND_MARKS = {"IF": "if", "IFONLY": "cf", "GIVEN": "obs", "WHEN": "obs", "WITH": "obs", "SUPPOSE": "sup",
              "WHATIF": "sup", "HAD": "cf", "WITHOUT": "without", "DOV": "do", "DOVN": "don"}


@dataclass(frozen=True)
class Tok:
    w: str
    cat: str = ""          # strongest marker category, "" for a plain word
    forms: tuple[str, ...] = ()


# ---------------------------------------------------------------- the world's words

@dataclass
class Template:
    """One way to say a predicate: its name, or one of its describe phrases."""
    pred: str
    args: tuple          # constant, or None for a slot the sentence must fill
    words: tuple[str, ...]
    order: tuple[int, ...]   # open slots in the order the phrase mentions them
    source: str
    weights: tuple[float, ...] = ()
    preps: tuple[str, ...] = ()     # `by` in "recovered by day T": weak evidence, but the author chose it


def split_const(c: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z]+|\d+", c.lower()))


def parse_atom(atom: str) -> tuple[str, tuple[str, ...]]:
    name, _, rest = atom.partition("(")
    return name, tuple(a.strip() for a in rest.rstrip(")").split(",")) if rest else ()


def fmt_atom(pred: str, args) -> str:
    return f"{pred}({', '.join(args)})" if args else pred


class World:
    def __init__(self, info: WorldInfo):
        self.info = info
        self.atoms = set(info.atoms)
        self.by_pred: dict[str, list[tuple[str, ...]]] = {}
        for a in info.atoms:
            p, args = parse_atom(a)
            self.by_pred.setdefault(p, []).append(args)
        self.slot_domain = {(p, i): {args[i] for args in rows}
                            for p, rows in self.by_pred.items() for i in range(len(rows[0]))}
        self.consts = sorted({c for d in self.slot_domain.values() for c in d})
        self.const_words = {c: split_const(c) for c in self.consts}
        self.const_by_word: dict[str, list[str]] = {}
        for c, ws in self.const_words.items():
            for w in set(ws):
                self.const_by_word.setdefault(w, []).append(c)
        n_atoms = max(len(info.atoms), 1)
        const_df = {c: sum(c in args for rows in self.by_pred.values() for args in rows) for c in self.consts}
        self.const_idf = {c: math.log(1 + n_atoms / max(df, 1)) for c, df in const_df.items()}
        self.preds_of_const: dict[str, set[str]] = {}
        for (p, _), dom in self.slot_domain.items():
            for c in dom:
                self.preds_of_const.setdefault(c, set()).add(p)
        self.domain_names: dict[str, set[str]] = {}
        for key, values in info.domains.items():
            name = key.split("/")[0]
            if name.isidentifier():
                self.domain_names.setdefault(name, set()).update(values)

        self.templates: list[Template] = []
        for p, rows in self.by_pred.items():
            words = [w for w in L.name_words(p) if w not in NAME_GLUE and w not in L.FUNCTION] \
                or [w for w in L.name_words(p) if w not in NAME_GLUE] or L.name_words(p)
            self.templates.append(Template(p, (None,) * len(rows[0]), tuple(words), tuple(range(len(rows[0]))), "name"))
        for pattern, phrase in info.describe:
            t = self._describe_template(pattern, phrase)
            if t is not None:
                self.templates.append(t)
        self.pred_words = {w for t in self.templates for w in t.words}
        self.vocab = self.pred_words | set(self.const_by_word)
        atoms_of_word: dict[str, set] = {}
        for t in self.templates:
            covered = {(t.pred, args) for args in self.by_pred[t.pred]
                       if all(f is None or f == a for f, a in zip(t.args, args))}
            for w in set(t.words):
                atoms_of_word.setdefault(w, set()).update(covered)
        word_df = {w: len(atoms) for w, atoms in atoms_of_word.items()}
        for t in self.templates:
            t.weights = tuple(math.log(1 + 2 * n_atoms / word_df[w]) * (PARTICLE if w in STOP else 1.0) for w in t.words)
        self.reverse: dict[str, list[tuple[str, float, bool]]] = {}
        for w in self.pred_words | {w for w in self.const_by_word if w.isalpha() and len(w) >= 3}:
            self._expand(w)
        self.by_word: dict[str, list[tuple[int, int]]] = {}
        for ti, t in enumerate(self.templates):
            for wi, w in enumerate(t.words):
                self.by_word.setdefault(w, []).append((ti, wi))
        self.preds_of_word: dict[str, set[str]] = {}
        for t in self.templates:
            for w in t.words:
                self.preds_of_word.setdefault(w, set()).add(t.pred)
        self.name_preds_of_word: dict[str, set[str]] = {}
        for t in self.templates:
            if t.source == "name":
                for w in t.words:
                    self.name_preds_of_word.setdefault(w, set()).add(t.pred)
        self.weekday_base = None
        if not any(d in self.const_words for d in WEEKDAYS):
            if all(str(i) in self.const_words for i in range(7)):
                self.weekday_base = 0
            elif all(str(i) in self.const_words for i in range(1, 8)):
                self.weekday_base = 1
        self.aspect = self._aspects()
        self.says_lose = bool(LOSE & self.vocab)
        letters = {w for w in self.const_by_word if len(w) == 1 and w.isalpha()}
        self.letters = letters if len(letters) >= 2 else set()
        self.by_pred_templates: dict[str, list[int]] = {}
        for ti, t in enumerate(self.templates):
            self.by_pred_templates.setdefault(t.pred, []).append(ti)
        self._match_cache: dict[str, tuple] = {}
        self._repair_cache: dict[str, str] = {}
        self.repair_vocab = sorted({w for w in self.vocab if w.isalpha() and len(w) >= 4})

    def _aspects(self) -> dict[str, tuple[str, str]]:
        """Predicates named by two forms of one verb, `recovers` and `recovered`: which is the event, which the state."""
        names = {p: L.name_words(p) for p in self.by_pred}
        out: dict[str, tuple[str, str]] = {}
        for p, pw in names.items():
            for q, qw in names.items():
                if p >= q or len(pw) != len(qw) or len(self.by_pred[p][0]) != len(self.by_pred[q][0]):
                    continue
                diff = [i for i in range(len(pw)) if pw[i] != qw[i]]
                if len(diff) != 1 or L.stem(pw[diff[0]]) != L.stem(qw[diff[0]]):
                    continue
                kinds = {r: ("state" if w.endswith("ed") or (w in IRREGULAR_PAST and w in LEMMA) else "event", w)
                         for r, w in ((p, pw[diff[0]]), (q, qw[diff[0]]))}
                if len({k for k, _ in kinds.values()}) == 2:
                    out.update(kinds)
        return out

    def _describe_template(self, pattern: str, phrase: str):
        pred, pargs = parse_atom(pattern)
        if pred not in self.by_pred or len(pargs) != len(self.by_pred[pred][0]):
            return None
        variables = {a: i for i, a in enumerate(pargs) if a[:1].isupper() or a.startswith("_")}
        words, order, preps = [], [], []
        for raw in phrase.split():
            if raw in variables:
                order.append(variables[raw])
                continue
            for w in L.tokens(raw):
                if w in PREPOSITIONS:
                    preps.append(w)
                elif (w not in L.FUNCTION and w not in NEGATORS) or w in self.by_pred:
                    words.append(w)
        fixed = tuple(None if a in variables else a for a in pargs)
        order += [i for i in variables.values() if i not in order]
        if not words and not any(f is not None for f in fixed):
            return None
        return Template(pred, fixed, tuple(words), tuple(order), "describe", preps=tuple(preps))

    def _expand(self, w: str):
        s = L.stem(w)
        self.reverse.setdefault(w, []).append((w, 1.0, False))
        for form in {s, *able_bases(w)} - {w}:
            self.reverse.setdefault(form, []).append((w, 0.92, False))
        for r in L.related(w) | L.related(s):
            for form in {r, L.stem(r)}:
                self.reverse.setdefault(form, []).append((w, 0.7, False))
        for r in (L.antonyms(w) | L.antonyms(s)) - CONVERSES if w not in CONVERSES and s not in CONVERSES else ():
            for form in {r, L.stem(r)}:
                self.reverse.setdefault(form, []).append((w, 0.7, True))

    def match(self, w: str) -> tuple:
        """World words this sentence word could mean: (world word, strength, flips polarity)."""
        hit = self._match_cache.get(w)
        if hit is not None:
            return hit
        best: dict[str, tuple[float, bool]] = {}

        def add(word, strength, flip):
            if word not in best or best[word][0] < strength:
                best[word] = (strength, flip)

        s = base = L.stem(w)
        for form in dict.fromkeys((w, s)):
            for word, strength, flip in self.reverse.get(form, ()):
                if word == w:
                    add(word, 1.0, flip)
                elif strength >= 0.92:      # same stem: the closer spelling is the likelier word
                    add(word, 0.93 - 0.01 * min(L.edit_distance(w, word, 3), 3), flip)
                else:
                    add(word, strength, flip)
        for r in L.related(w) | L.related(s) | L.related(base):
            for form in (r, L.stem(r)):
                for word, strength, flip in self.reverse.get(form, ()):
                    if strength == 1.0 or (strength == 0.92):
                        add(word, 0.7, flip)
        for r in (L.antonyms(w) | L.antonyms(s) | L.antonyms(base)) - CONVERSES if base not in CONVERSES else ():
            for form in (r, L.stem(r)):
                for word, strength, flip in self.reverse.get(form, ()):
                    if strength >= 0.92:
                        add(word, 0.7, not flip)
        for prefix in ("un", "non", "in", "dis"):
            if w.startswith(prefix) and len(w) - len(prefix) >= 4:
                rest = w[len(prefix):].lstrip("-")
                for form in (rest, L.stem(rest)):
                    for word, strength, flip in self.reverse.get(form, ()):
                        if strength >= 0.92 and word not in best:
                            add(word, 0.85, not flip)
        if not best and len(w) >= 3 and w.isalpha():
            known = L.known_word(w)
            for word in self.reverse:
                if word == w or not word.isalpha():
                    continue
                short, long_ = (w, word) if len(w) < len(word) else (word, w)
                if len(short) >= 3 and long_.startswith(short) and len(long_) - len(short) >= 2 \
                        and not L.known_word(short):
                    for target, strength, flip in self.reverse[word]:
                        if strength >= 0.92:
                            add(target, 0.8, flip)
            if not best and not known and len(w) >= 5:
                fixed = self.repair(w)
                if fixed != w:
                    for word, strength, flip in self.match(fixed):
                        add(word, strength * 0.9, flip)
        out = tuple((word, strength, flip) for word, (strength, flip) in best.items())
        self._match_cache[w] = out
        return out

    def repair(self, w: str) -> str:
        hit = self._repair_cache.get(w)
        if hit is not None:
            return hit
        cap = 1 if len(w) < 7 else 2
        best, best_d = w, cap + 1
        for v in self.repair_vocab:
            if abs(len(v) - len(w)) > cap or (v[0] != w[0] and v[-1] != w[-1]):
                continue
            d = L.edit_distance(w, v, cap)
            if d < best_d:
                best, best_d = v, d
        self._repair_cache[w] = best
        return best


_WORLDS: dict[int, tuple[WorldInfo, World]] = {}


def world_of(info: WorldInfo) -> World:
    hit = _WORLDS.get(id(info))
    if hit is None or hit[0] is not info:
        hit = (info, World(info))
        _WORLDS[id(info)] = hit
    return hit[1]


# ---------------------------------------------------------------- tokens

_GRAMMAR_WORDS = sorted({w for p, _ in PHRASES for w in p.split() if len(w) >= 4} | {
    "likely", "probability", "chance", "chances", "happen", "happened", "would", "could", "should", "which",
    "what", "there", "have", "been", "still", "does", "going", "taking", "about", "that", "with", "without"})
_GRAMMAR_REPAIR: dict[str, str] = {}


def repair_grammar_word(w: str) -> str:
    hit = _GRAMMAR_REPAIR.get(w)
    if hit is None:
        hit = w
        for v in _GRAMMAR_WORDS:
            if abs(len(v) - len(w)) <= 1 and v[0] == w[0] and L.edit_distance(w, v, 1) <= 1:
                hit = v
                break
        _GRAMMAR_REPAIR[w] = hit
    return hit


def words_of(text: str, world: World) -> list[str]:
    t = text.lower()
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("w/o", " without "), ("w/", " with ")):
        t = t.replace(a, b)
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"\s[-–—]+\s|[–—]|\.\.+|[:;!]", " , ", t)
    t = re.sub(r"[+&=]", " and ", t)
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)
    t = re.sub(r"\bd(\d+)\b", r"day \1", t)
    t = t.replace("can't", "can not").replace("won't", "will not").replace("n't", " not")
    t = re.sub(r"'d (been|better|had)\b", r" had \1", t)
    for suffix, full in (("'m", " am"), ("'re", " are"), ("'ll", " will"), ("'ve", " have"), ("'d", " would")):
        t = t.replace(suffix, full)
    t = re.sub(r"\b(it|that|there|what|who|how|why|where|he|she|here)'s\b", r"\1 is", t)
    t = re.sub(r"\blet's\b", "let us", t)
    t = re.sub(r"'s\b", " ", t)
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9_'-]+|[.,?]", t):
        if raw in SEPS:
            out.append(raw)
            continue
        raw = raw.strip("'-_")
        pieces = [raw]
        if raw not in world.vocab:
            if "_" in raw or ("-" in raw and not L.known_word(raw)):
                pieces = [p for p in re.split(r"[_-]", raw) if p]
        for w in pieces:
            m = re.fullmatch(r"([a-z]{3,})(\d+)", w)
            if m and w not in world.vocab:
                out += [m.group(1), m.group(2)]
                continue
            if w in world.vocab and w not in ("n", "w"):
                out.append(w)
                continue
            w = MY_CHAT.get(w, L.CONTRACTIONS.get(w, L.CHAT.get(w, w)))
            for x in w.split():
                if x.isalpha() and len(x) >= 4 and x not in world.vocab and not L.known_word(x) \
                        and not world.match(x):
                    x = repair_grammar_word(x)
                out.append(x)
    return out


def tokenize(text: str, world: World) -> list[Tok]:
    words = words_of(text, world)
    joined = " ".join(words)
    joined = FILLER_RE.sub(lambda m: " not " if m.group(1) else " ", joined)
    joined = QP_RE.sub(" <qp> ", joined)
    words = joined.split()
    toks: list[Tok] = []
    i, n = 0, len(words)
    while i < n:
        w = words[i]
        start = not toks or toks[-1].cat == "SEP"
        if w in SEPS:
            if toks and toks[-1].cat != "SEP":
                toks.append(Tok(w, "SEP"))
            i += 1
            continue
        if w == "<qp>":
            if not (toks and toks[-1].cat == "QP"):
                toks.append(Tok(w, "QP"))
            i += 1
            continue
        if w in ("so", "then") :
            if toks and toks[-1].cat != "SEP" and i + 1 < n and words[i + 1] not in SEPS:
                toks.append(Tok(",", "SEP"))
            i += 1
            continue
        merged = False
        after_agent = bool(toks) and toks[-1].w in AGENT_PRONOUNS and (len(toks) == 1 or toks[-2].cat != "")
        do_start = w not in world.vocab and (
            (start and (w in DO_VERBS_POS or w in DO_VERBS_NEG)) or (after_agent and w in AGENT_DO_VERBS))
        for phrase, cat in PHRASE_INDEX.get(w, ()):
            if do_start and len(phrase) == 1:
                continue
            if tuple(words[i:i + len(phrase)]) == phrase:
                if cat == "SUPPOSE" and phrase == ("say",) and not start:
                    continue
                if phrase == ("given",) and i and words[i - 1] in PASSIVE_BEFORE:
                    continue
                if cat in ("DOV", "DOVN") and len(phrase) == 1:
                    continue
                if cat == "CAUSE" and (i + len(phrase) >= n or words[i + len(phrase)] in SEPS):
                    continue
                if len(phrase) == 1 and w in world.vocab and cat not in ("IF", "AND", "WOULD", "WHY"):
                    # a world word that doubles as a marker keeps both jobs; the parser decides
                    toks.append(Tok(w, cat, (w,)))
                else:
                    toks.append(Tok(" ".join(phrase), cat))
                i += len(phrase)
                merged = True
                break
        if merged:
            continue
        cat = ""
        prev_w = words[i - 1] if i else ""
        next_w = words[i + 1] if i + 1 < n else ""
        if w == "had" and (start or (
                prev_w not in HAD_BLOCKERS and (next_w in SUBJECT_STARTS or next_w in world.const_by_word
                                                or next_w in world.pred_words)
                and any(t.cat == "WOULD" for t in toks))):
            cat = "HAD"
        elif w in AUX:
            cat = "AUX"
        elif w in WH:
            cat = "WH"
        elif do_start:
            cat = "DOVN" if w in DO_VERBS_NEG else "DOV"
        forms = [w]
        prev = words[i - 1] if i else ""
        nxt = words[i + 1] if i + 1 < n else ""
        if w in NUMBER_WORDS and not (w == "one" and (prev in ONE_BLOCKERS or nxt == "of")):
            forms.append(NUMBER_WORDS[w])
        elif w in ORDINALS:
            forms.append(ORDINALS[w])
            letter = chr(ord("a") + int(ORDINALS[w]) - 1)
            if letter in world.letters:     # `the second loop` is loop b
                forms.append(letter)
        elif w in MONTHS and w not in world.vocab:
            forms.append(MONTHS[w])
        elif w in MONTH_ABBR and w not in world.vocab:
            forms.append(MONTH_ABBR[w])
        elif world.weekday_base is not None and (w in WEEKDAYS or w in WEEKDAY_ABBR):
            forms.append(str(world.weekday_base + (WEEKDAYS.index(w) if w in WEEKDAYS else WEEKDAY_ABBR[w])))
        toks.append(Tok(w, cat, tuple(forms)))
        i += 1
    while toks and toks[-1].cat == "SEP":
        toks.pop()
    return toks


# ---------------------------------------------------------------- the grammar

GRAMMAR = {
    "utt": ["lead* question trail*", "lead* cond &QSTART question trail*"],
    "lead": ["cond SEP", "facts SEP", "GIVEN SEP", "filler SEP", "qlead* clause/cause CAUSE", "pre cond SEP"],
    "qlead": ["WHY", "EXPLAIN", "AUX", "WOULD", "QP"],
    "cond": ["CMARK clause/cond more*"],
    "more": ["AND clause/more", "WITH clause/more", "WHEN clause/more"],
    "facts": ["clause/fact more*"],
    "trail": ["SEP cond", "cond", "SEP QP", "SEP filler", "AND WHY", "SEP AND QP filler", "SEP AND filler"],
}


@dataclass(frozen=True)
class Item:
    role: str      # target | cond | more | fact
    start: int
    end: int
    mark: str = ""


class Parser:
    """A memoised top-down chart parser. Every (symbol, position) is worked out once."""

    def __init__(self, toks: list[Tok], content: list[bool], world_vocab=frozenset()):
        self.toks = toks
        self.world_vocab = world_vocab
        self.n = len(toks)
        self.content = content
        self.chart: dict[tuple[str, int], list] = {}

    def demote(self, k: int) -> float:
        t = self.toks[k]
        cost = DEMOTE.get(t.cat, 0.0)
        return WORLD_WORD_DEMOTE if cost == HARD and t.forms else cost

    def parses(self) -> list[tuple[float, tuple[Item, ...]]]:
        out = [(cost, items) for end, cost, items in self.parse("utt", 0) if end == self.n and cost < HARD]
        out.sort(key=lambda p: p[0])
        return out[:60]

    def parse(self, symbol: str, i: int) -> list:
        key = (symbol, i)
        if key in self.chart:
            return self.chart[key]
        self.chart[key] = []
        results: dict[tuple[int, tuple], float] = {}
        for end, cost, items in self._parse(symbol, i):
            k = (end, items)
            if k not in results or cost < results[k]:
                results[k] = cost
        out = sorted(((e, c, it) for (e, it), c in results.items()), key=lambda r: r[1])[:40]
        self.chart[key] = out
        return out

    def _parse(self, symbol: str, i: int):
        toks, n = self.toks, self.n
        if symbol.startswith("&"):
            if i < n and toks[i].cat in QSTART:
                yield i, 0.0, ()
            return
        if symbol.endswith("*"):
            base = symbol[:-1]
            frontier = [(i, 0.0, ())]
            seen = set()
            while frontier:
                nxt = []
                for end, cost, items in frontier:
                    if (end, items) in seen:
                        continue
                    seen.add((end, items))
                    yield end, cost, items
                    for e2, c2, it2 in self.parse(base, end):
                        if e2 > end:
                            nxt.append((e2, cost + c2, items + it2))
                frontier = nxt[:60]
            return
        if symbol == "CMARK":
            if i < n and toks[i].cat in COND_MARKS:
                yield i + 1, 0.0, (Item("mark", i, i + 1, toks[i].cat),)
            return
        if symbol.isupper():
            if i < n and toks[i].cat == symbol:
                yield i + 1, 0.0, ()
            return
        if symbol.startswith("clause/"):
            role = symbol.split("/")[1]
            cost = 0.0
            for j in range(i + 1, n + 1):
                prev = toks[j - 1]
                if prev.cat == "SEP":
                    return
                if j - 1 > i or prev.cat not in ("AUX", "WH", "QP", "HAD", "WOULD"):
                    cost += self.demote(j - 1)
                if j == n or toks[j].cat:
                    yield j, cost, (Item(role, i, j),)
            return
        if symbol == "pre":      # `for someone` before `without covid`
            j = i
            while j < n and not toks[j].cat and not self.content[j]:
                j += 1
            if j > i and j < n and toks[j].cat in COND_MARKS:
                yield j, 0.0, ()
            return
        if symbol == "filler":
            j = i
            while j < n and toks[j].cat not in ("SEP", "WH") and not self.content[j]:
                j += 1
            if j > i and (j == n or toks[j].cat == "SEP"):
                yield j, 0.0, ()
            return
        if symbol == "question":
            cost = 0.0
            for j in range(i + 1, n + 1):
                cat = toks[j - 1].cat
                if cat == "SEP":
                    return
                if cat == "CAUSE":
                    cost += WORLD_WORD_DEMOTE if toks[j - 1].w in self.world_vocab else HARD
                elif cat not in QSTART:
                    cost += self.demote(j - 1)
                if j == n or toks[j].cat in COND_MARKS or toks[j].cat in ("SEP", "AND"):
                    yield j, cost, (Item("target", i, j),)
            return
        for alternative in GRAMMAR[symbol]:
            states = [(i, 0.0, ())]
            for part in alternative.split():
                nxt = []
                for end, cost, items in states:
                    for e2, c2, it2 in self.parse(part, end):
                        nxt.append((e2, cost + c2, items + it2))
                states = nxt
                if not states:
                    break
            yield from states


# ---------------------------------------------------------------- grounding a clause

@dataclass
class Ground:
    atom: str
    neg: bool
    score: float
    pred: str
    args: tuple
    word_pos: frozenset = frozenset()     # tokens that named the predicate or its arguments


class Grounder:
    def __init__(self, world: World, toks: list[Tok]):
        self.world = world
        self.toks = toks
        self.n = len(toks)
        self.content = [self._is_content(k) for k in range(self.n)]
        self.matches = [world.match(t.w) if c else () for t, c in zip(toks, self.content)]
        self.mentions = self._find_mentions()
        self.cache: dict = {}

    def _is_content(self, k: int) -> bool:
        t = self.toks[k]
        if t.cat in ("SEP", "QP"):
            return False
        if not t.forms:      # a merged multi-word marker
            return False
        w = t.w
        if w in self.world.vocab or any(f in self.world.vocab for f in t.forms):
            if w == "a" or w == "i":
                return self._letter_is_constant(k)
            return w not in NEGATORS
        if w in STOP:   # `kept` is filler, unless the world has a `lost` for it to deny
            return L.stem(w) in KEEP_LOSE and any(flip for _, _, flip in self.world.match(w))
        return True

    def _letter_is_constant(self, k: int) -> bool:
        """`a` names a constant rather than acting as an article when no noun follows it."""
        if self.toks[k].w != "a":
            return False
        if k + 1 >= self.n:
            return True
        nxt = self.toks[k + 1]
        if nxt.cat != "" or nxt.w in STOP or nxt.w in ("and", "or"):
            return True
        prev = self.toks[k - 1] if k else None
        return prev is not None and prev.cat == "" and prev.w not in STOP and prev.w not in DO_VERBS_POS

    def _find_mentions(self) -> list[tuple[str, frozenset, float]]:
        """Constants the sentence names: (constant, token positions, how much of its name was said)."""
        world, toks = self.world, self.toks
        hits: dict[str, dict[str, list[int]]] = {}
        quality: dict[tuple[str, int], float] = {}
        for k, t in enumerate(toks):
            if t.cat == "SEP" or not t.forms:
                continue
            forms = set(t.forms) | {L.stem(t.w)}
            if t.w == "a" and not self._letter_is_constant(k):
                continue
            found: dict[str, float] = {}
            for f in forms:
                if f in world.const_by_word:
                    found[f] = 1.0
            if not found and t.w.isalpha() and len(t.w) >= 3:
                for cw in world.const_by_word:
                    if not cw.isalpha() or cw == t.w:
                        continue
                    short, long_ = (t.w, cw) if len(t.w) < len(cw) else (cw, t.w)
                    if len(short) >= 3 and long_.startswith(short) and not L.known_word(short):
                        found[cw] = 0.9
                if not found and len(t.w) >= 5 and not L.known_word(t.w):
                    fixed = world.repair(t.w)
                    if fixed in world.const_by_word:
                        found[fixed] = 0.9
                if not found and len(t.w) >= 4 and t.w not in STOP:
                    for word, strength, flip in world.match(t.w):
                        if word in world.const_by_word and len(word) >= 3 and not flip and word not in world.pred_words:
                            found[word] = 0.7
            for cw, q in found.items():
                for c in world.const_by_word[cw]:
                    hits.setdefault(c, {}).setdefault(cw, []).append(k)
                    quality[(c, k)] = q
        out = []
        for c, by_word in hits.items():
            cws = world.const_words[c]
            if len(cws) == 1:
                for k in by_word[cws[0]]:
                    out.append((c, frozenset([k]), quality[(c, k)], frozenset(cws)))
                continue
            anchor = min(by_word, key=lambda w: len(world.const_by_word[w]))
            for k in by_word[anchor]:
                pos = {k}
                said = {anchor}
                for w, ks in by_word.items():
                    near = [x for x in ks if abs(x - k) <= 3]
                    if w != anchor and near:
                        pos.add(min(near, key=lambda x: abs(x - k)))
                        said.add(w)
                out.append((c, frozenset(pos), len(said) / len(set(cws)), frozenset(said)))
        return out

    def _aspect(self, span: list[int], k: int) -> str:
        """Whether a clause tells of the event (`recovers on day 3`) or the state after it (`has recovered by day 3`)."""
        ws = {self.toks[j].w for j in span}
        cues = set()
        if ws & STATE_WORDS:
            cues.add("state")
        if ws & EVENT_WORDS:
            cues.add("event")
        j = k - 1
        while j >= 0 and self.toks[j].w in NEGATORS | {"already", "still", "just", "fully"}:
            j -= 1
        if j >= 0 and self.toks[j].w in PERFECT_AUX and self.toks[j].cat != "HAD":
            cues.add("state")
        w = self.toks[k].w
        if w.endswith("ing") or (w.endswith("s") and not w.endswith("ss")) or L.stem(w) == w:
            cues.add("event")
        return cues.pop() if len(cues) == 1 else ""

    def ground(self, start: int, end: int, open_slot: bool = False, context: tuple = (),
               skip: frozenset = frozenset()) -> list[Ground]:
        key = (start, end, open_slot, context, skip)
        if key not in self.cache:
            self.cache[key] = self._ground(start, end, open_slot, context, skip)
        return self.cache[key]

    def _ground(self, start, end, open_slot, context, skip) -> list[Ground]:
        world, toks = self.world, self.toks
        span = [k for k in range(start, end) if k not in skip and toks[k].cat not in ("SEP", "QP")]
        content = [k for k in span if self.content[k]]
        negations = sum(1 for k in span if toks[k].w in NEGATORS or toks[k].cat in ("WITHOUT", "DOVN")
                        or (toks[k].w == "off" and "off" not in world.vocab and k > start
                            and toks[k - 1].w not in OFF_VERBS)
                        or (toks[k].w in DO_VERBS_NEG and toks[k].cat == "" and toks[k].w not in world.vocab)
                        or (toks[k].w in LOSE and not world.says_lose))
        mentions = [m for m in self.mentions if all(start <= k < end and k not in skip for k in m[1])]
        exact_const = {next(iter(m[1])) for m in mentions if len(m[1]) == 1 and m[2] >= 1.0
                       and toks[next(iter(m[1]))].w in world.const_words}
        word_hits: dict[int, dict[int, tuple[float, bool, int]]] = {}
        for k in content:
            for word, strength, flip in self.matches[k]:
                for ti, wi in world.by_word.get(word, ()):
                    slot = word_hits.setdefault(ti, {})
                    if wi not in slot or slot[wi][0] < strength:
                        slot[wi] = (strength, flip, k)
        for ti, slot in word_hits.items():
            for wi, (strength, flip, k) in list(slot.items()):
                if strength < 1.0 and k in exact_const:
                    slot[wi] = (strength * 0.6, flip, k)
        candidates = set(word_hits)
        for c, _, _, _ in mentions:
            for (p, i), dom in world.slot_domain.items():
                if c in dom:
                    candidates.update(world.by_pred_templates[p])
        context_consts = [c for a in context for c in parse_atom(a)[1]]
        units = {}
        for m in mentions:
            if len(m[1]) == 1 and m[0].isdigit() and toks[min(m[1])].w not in world.pred_words:
                k = min(m[1])
                if k - 1 in content and not toks[k - 1].w.isdigit():
                    units[k - 1] = m[1]
                elif toks[k].w in ORDINALS and k + 1 in content:
                    units[k + 1] = m[1]
        best: dict[str, Ground] = {}
        for ti in candidates:
            t = world.templates[ti]
            hits = word_hits.get(ti, {})
            evidence = bool(hits)
            if units:       # `day 4`: the unit word belongs to the number; it carries no weight of its own
                evidence = any(h[2] not in units or len(world.preds_of_word[t.words[wi]]) == 1
                               for wi, h in hits.items())
                hits = {wi: h for wi, h in hits.items() if h[2] not in units}
            used = {k for _, _, k in hits.values()}
            args = list(t.args)
            arg_weight = arg_total = 0.0
            taken: set = set()
            said_consts: list[str] = []
            from_context = False
            open_used = False
            ok = True
            for slot, fixed in enumerate(t.args):
                if fixed is not None:
                    said_it = [m for m in mentions if m[0] == fixed and m[2] >= 1.0 and not (m[1] & taken)]
                    if said_it:
                        said_consts.append(fixed)
                        taken |= said_it[0][1]
                        arg_weight += world.const_idf[fixed]
                        arg_total += world.const_idf[fixed]
            for slot in t.order:
                if args[slot] is not None:
                    continue
                dom = world.slot_domain[(t.pred, slot)]
                options = [m for m in mentions if m[0] in dom and not (m[1] & taken)]
                options = [m for m in options if m[3] == set(world.const_words[m[0]]) or m[0] in context_consts
                           or not any(c != m[0] and m[3] <= set(world.const_words[c]) for c in dom)]
                if options:
                    top = max(m[2] for m in options)
                    options = [m for m in options if m[2] >= top - 1e-9]
                    if len({m[0] for m in options}) > 1 and top < 1.0:
                        narrowed = [m for m in options if m[0] in context_consts]
                        options = narrowed or options
                    if len({m[0] for m in options}) > 1 and top < 1.0:
                        ok = False
                        break
                    m = min(options, key=lambda m: min(m[1]))
                    if m[2] < 0.34:
                        ok = False
                        break
                    args[slot] = m[0]
                    said_consts.append(m[0])
                    taken |= m[1]
                    arg_weight += world.const_idf[m[0]] * (0.6 + 0.4 * m[2])
                    arg_total += world.const_idf[m[0]]
                    continue
                if open_slot and not open_used:
                    args[slot] = "X"
                    open_used = True
                    continue
                same = [parse_atom(a)[1] for a in context if parse_atom(a)[0] == t.pred]
                same = [a for a in same if all(x is None or x == y for x, y in zip(args, a))]
                pool = {a[slot] for a in same} or {c for c in context_consts if c in dom}
                if len(pool) == 1:
                    args[slot] = next(iter(pool))
                    from_context = True
                    arg_total += world.const_idf[args[slot]]
                    arg_weight += world.const_idf[args[slot]] * 0.5
                    continue
                ok = False
                break
            if not ok:
                continue
            if open_slot and t.args and not open_used:
                continue
            atom = fmt_atom(t.pred, args)
            if not open_used and atom not in world.atoms:
                continue
            word_weight = sum(t.weights[wi] * s for wi, (s, _, _) in hits.items())
            unit_words = {wi for wi, w in enumerate(t.words) if wi not in hits and any(
                units[k] <= taken and any(word == w for word, _, _ in self.matches[k]) for k in units)}
            total = sum(w for wi, w in enumerate(t.weights) if wi not in unit_words) + arg_total
            if total <= 0:
                continue
            recall = (word_weight + arg_weight) / total
            if not hits and arg_total:
                # nothing names the predicate, but the constant belongs to no other: `covid?` is ill(covid)
                recall = max(recall, 0.85 * arg_weight / arg_total)
            explained = used | taken
            loose = [k for k in content if k not in explained and not (k in units and units[k] <= taken)]
            penalty = 0.0
            rivals = 0
            own_word = t.source == "name" and len(hits) == len(t.words) and all(
                strength >= 1.0 for strength, _, _ in hits.values())
            for k in loose:
                other = max((strength for word, strength, _ in self.matches[k]
                             if t.pred not in world.name_preds_of_word.get(word, (t.pred,))), default=0.0)
                rival = any(k in m[1] for m in mentions) or (toks[k].w not in STOP and other >= 1.0)
                rivals += rival
                penalty += (0.22 if rival else 0.12 if other >= 0.9 and toks[k].w not in STOP
                            else 0.02 if own_word else 0.08 if self.matches[k] else 0.05)
            if rivals and rivals >= len(explained) + open_used:
                continue
            if not evidence and not any(len(world.preds_of_const[c]) == 1 for c in said_consts):
                continue
            if not evidence and any(f is not None and f not in said_consts for f in t.args):
                continue
            score = recall * (1.0 - min(penalty, 0.6))
            if t.source == "name" and len(hits) == len(t.words):
                ks = [hits[wi][2] for wi in sorted(hits)] + sorted(taken)
                if len(ks) > 1 and ks == sorted(ks):
                    score += 0.02     # said in the order the name is written
                if all(strength >= 1.0 for strength, _, _ in hits.values()):
                    score += 0.04     # the author's own word for it
            if not evidence and not taken:
                continue
            if t.preps:
                said = {toks[k].w for k in span} & PREPOSITIONS
                if said & set(t.preps):
                    score += 0.03 * len(said & set(t.preps)) / len(t.preps)
                elif said:
                    score -= 0.02
            if t.pred in world.aspect:
                kind, verb = world.aspect[t.pred]
                said = [k for wi, (_, _, k) in hits.items() if L.stem(t.words[wi]) == L.stem(verb)]
                heard = self._aspect(span, said[0]) if said else ""
                if heard:
                    score += ASPECT if heard == kind else -ASPECT
            flips = sum(1 for _, flip, _ in hits.values() if flip)
            flips += sum(1 for k in span if toks[k].w in INACTIVE and k not in used)
            neg = (negations + flips) % 2 == 1
            g = Ground(atom, neg, score, t.pred, tuple(args), frozenset(used | taken))
            if atom not in best or best[atom].score < g.score:
                best[atom] = g
        return sorted(best.values(), key=lambda g: -g.score)


# ---------------------------------------------------------------- from a parse to a reading

THRESHOLD = 0.5
MARGIN = 0.002


@dataclass
class Frame:
    kind: str = "prob"
    target: str = ""
    evidence: list = field(default_factory=list)
    do: list = field(default_factory=list)
    cf: list = field(default_factory=list)
    both: bool = False
    score: float = 0.0
    weakest: float = 0.0
    trace: list = field(default_factory=list)

    def notation(self, as_observe: bool = False) -> str:
        lit = lambda a, neg: f"not {a}" if neg else a
        given = [lit(a, n) for a, n in dict.fromkeys(self.evidence)]
        if as_observe:
            given += [lit(a, n) for a, n in self.do]
        else:
            given += [f"do({lit(a, n)})" for a, n in self.do]
        head = self.target
        if self.cf:
            head += " @ " + ", ".join(lit(a, n) for a, n in self.cf)
        body = f"P({head} | {', '.join(given)})" if given else f"P({head})"
        return ("why " if self.kind == "why" else "") + body


def pick(cands: list[Ground]):
    """The best grounding, if it is good enough and clearly ahead of the next different atom."""
    if not cands or cands[0].score < THRESHOLD:
        return None
    if len(cands) > 1 and cands[1].score > cands[0].score - MARGIN:
        return None
    return cands[0]


class Builder:
    def __init__(self, world: World, toks: list[Tok], grounder: Grounder):
        self.world, self.toks, self.g = world, toks, grounder
        words = [t.w for t in toks]
        self.words = words
        self.why = any(t.cat in ("WHY", "EXPLAIN") for t in toks)
        self.would_have = any(t.cat == "WOULD" and self._perfect_after(k) for k, t in enumerate(toks))

    def _perfect_after(self, k: int) -> bool:
        """`would ... have rung`, not `would ... have a cold`."""
        toks = self.toks
        for j in range(k + 1, min(k + 7, len(toks))):
            if toks[j].cat == "SEP":
                return False
            if toks[j].w == "have":
                nxt = toks[j + 1] if j + 1 < len(toks) else None
                if nxt is None or nxt.cat == "SEP":
                    return True
                return nxt.w not in DETERMINERS and not any(j + 1 in m[1] for m in self.g.mentions)
        return False

    def span_words(self, a: int, b: int) -> list[str]:
        return [t.w for t in self.toks[a:b]]

    def is_action(self, a: int, b: int) -> str:
        """How an `if` clause reads: 'do', 'both', or 'obs'."""
        ws = self.span_words(a, b)
        if any(w in DO_WORDS and w not in self.world.vocab for w in ws) or "were to" in " ".join(ws):
            return "do"
        if any(t.cat in ("DOV", "DOVN") for t in self.toks[a:b]):
            return "do"
        if ws and ws[0] in ("i", "we") and len(ws) > 1:
            v = ws[1]
            if v in STATIVE or v in IRREGULAR_PAST or v in NEGATORS or (v.endswith("ed") and len(v) > 4):
                return "obs"
            return "both"
        return "obs"

    def imperative(self, a: int, b: int, got: Ground) -> bool:
        ws = self.span_words(a, b)
        k = 0
        while k < len(ws) and ws[k] in ("do", "not", "never", "please", "let", "us"):
            k += 1
        if k + 1 >= len(ws) or not (a == 0 or self.toks[a - 1].cat == "SEP"):
            return False
        v, nxt = ws[k], ws[k + 1]
        if v in STOP and v not in self.world.vocab:
            return False
        if v in IRREGULAR_PAST or v.endswith(("ed", "ing")) or v.isdigit() or nxt.isdigit():
            return False
        if v.endswith("s") and not v.endswith("ss"):
            return False
        if any(a + k in m[1] for m in self.g.mentions):
            return False
        is_const = any(a + k + 1 in m[1] for m in self.g.mentions)
        if nxt == "out":
            is_const = any(a + k + 2 in m[1] for m in self.g.mentions)
        return ((nxt in IMPERATIVE_OBJECT and nxt != "out") or is_const) and a + k in got.word_pos

    def build(self, cost: float, items: tuple[Item, ...]):
        g = self.g
        frame = Frame()
        scores: list[float] = []
        literals: list[tuple[str, Ground, Item]] = []   # (mode, ground, item)
        mode = ""
        context: tuple = ()
        target_item = None
        deferred = None
        hollow = None
        unknown_facts = 0
        pending = []
        for it in items:
            if it.role == "mark":
                mode = COND_MARKS[it.mark]
                continue
            if it.role == "target":
                target_item = it
                continue
            if it.role == "fact":
                mode = "fact"
            if it.role == "cause":
                mode = "obs"
            pending.append((mode, it))
        for mode, it in pending:
            if not any(g.content[k] for k in range(it.start, it.end)):
                if mode == "fact" or it.role == "cause":
                    continue
                return None
            cands = g.ground(it.start, it.end, context=context)
            got = pick(cands)
            if literals and cands:      # prefer the atom an earlier clause already talked about
                said = {x.atom: x.neg for _, x, _ in literals}
                again = [c for c in cands[:4] if c.atom in said and c.score >= THRESHOLD
                         and (c.score >= cands[0].score - 0.1 or said[c.atom] != c.neg)]
                if again:
                    got = again[0]
            restored = self.restored_fact(it, literals, context)
            if restored is not None:
                got = restored
            if got is None and literals:
                got = self.elliptical(it.start, it.end, literals)
                if got is not None:
                    got.neg = any(t.w in NEGATORS for t in self.toks[it.start:it.end])
            if got is None:
                if len(pending) == 1 and mode in ("obs", "if", "fact"):
                    deferred = (mode, it)
                    continue
                if mode in ("cf", "if", "without", "sup") and hollow is None and not any(
                        g.content[k] and not any(k in m[1] for m in g.mentions) for k in range(it.start, it.end)):
                    hollow = (mode, it)     # `if he hadn't`: stands for a fact already stated
                    continue
                if mode in ("fact", "more", "obs"):
                    unknown_facts += 1
                    continue
                return None
            if mode in ("don", "without") and it.role == "cond":
                got = replace(got, neg=not got.neg)
            literals.append((mode, got, it))
            context = context + (got.atom,)
            scores.append(got.score)
        if target_item is None:
            return None

        # which condition, if any, is contrary to fact
        antecedent = None
        for idx, (mode, got, it) in enumerate(literals):
            if mode == "cf":
                antecedent = idx
        if antecedent is None:
            for idx, (mode, got, it) in enumerate(literals):
                for m2, g2, _ in literals[:idx]:
                    if g2.atom == got.atom and g2.neg != got.neg:
                        antecedent = idx
        if antecedent is None and self.would_have:
            for idx, (mode, got, it) in enumerate(literals):
                if mode in ("if", "sup", "without") and it.start > target_item.start - 99:
                    antecedent = idx
        explicit_cf = antecedent is not None and (
            literals[antecedent][0] == "cf" or (self.would_have and literals[antecedent][0] in ("if", "sup", "without")))
        if unknown_facts and not explicit_cf and not (hollow and self.would_have):
            return None
        t_start, t_end = target_item.start, target_item.end
        has_wh = any(t.cat == "WH" for t in self.toks[t_start:t_start + 2])
        fact_atoms = tuple(got.atom for idx, (m, got, _) in enumerate(literals) if idx != antecedent)

        target = None
        kind = "why" if self.why else "prob"
        closed = g.ground(t_start, t_end, context=context)
        closed_pick = pick(closed)
        if has_wh:
            target = self.wh_target(t_start, t_end, context)
            if target is None:
                target = self.only_predicate_over(t_start, t_end)
            if target is None:
                target = self.means_target(t_start, t_end)
            if target is None:
                return None
        elif "or" in self.words[t_start:t_end]:
            target = self.alternatives(t_start, t_end, context)
        if target is None:
            target = closed_pick
        if antecedent is not None:
            others = [got for idx, (m, got, _) in enumerate(literals) if idx != antecedent
                      and got.atom != literals[antecedent][1].atom]
            if (target is None or (target.score < 0.75 and target.atom not in fact_atoms)) and len(others) == 1:
                target = Ground(others[0].atom, False, 0.6, others[0].pred, others[0].args)
        if target is None:
            target = self.elliptical(t_start, t_end, literals)
        if target is None or target.neg:
            return None
        if hollow is not None:
            others = [got for idx, (m, got, _) in enumerate(literals) if got.atom != target.atom]
            if antecedent is not None or len(others) != 1 or not (self.would_have or hollow[0] == "cf"):
                return None
            o = others[0]
            literals.append((hollow[0], Ground(o.atom, not o.neg, 0.6, o.pred, o.args), hollow[1]))
            antecedent = len(literals) - 1
            scores.append(0.6)
        if deferred is not None:
            mode, it = deferred
            negated = any(t.w in NEGATORS for t in self.toks[it.start:it.end])
            got = self.elliptical(it.start, it.end, [("", target, target_item)])
            if got is None:
                return None
            got.neg = negated
            literals.append((mode, got, it))
            scores.append(got.score)
        scores.append(target.score)
        frame.kind = kind
        frame.target = target.atom

        if antecedent is not None:
            mode, got, it = literals[antecedent]
            if got.atom == target.atom:
                return None
            frame.cf = [(got.atom, got.neg)]
            evidence = {target.atom: False, got.atom: not got.neg}
            if any(other.atom not in evidence for _, other, _ in literals):
                # a third stated fact is nearly always the outcome or the premise said again in other
                # words and grounded to another atom; keeping or dropping it would be a guess
                return None
            frame.evidence = [(a, n) for a, n in evidence.items()]
        else:
            for mode, got, it in literals:
                if got.atom == target.atom:
                    return None
                how = "obs"
                if mode in ("sup", "do", "don"):
                    how = "do"
                elif mode == "if":
                    how = self.is_action(it.start, it.end)
                elif mode == "fact":
                    ws = self.span_words(it.start, it.end)
                    if self.imperative(it.start, it.end, got) or ws[:2] in (["should", "i"], ["should", "we"]) or (
                            ws[0] in ("i", "we") and any(w in FACT_DO_WORDS and w not in self.world.vocab for w in ws)):
                        how = "do"
                elif mode == "more":
                    how = "obs"
                if how == "obs":
                    frame.evidence.append((got.atom, got.neg))
                else:
                    frame.do.append((got.atom, got.neg))
                    frame.both = frame.both or how == "both"
        if kind == "why" and not frame.evidence and not frame.do:
            return None     # `why` asks about a link; with no condition found, the link was not read
        frame.score = sum(scores) / len(scores) - 0.15 * cost - 0.05 * unknown_facts
        frame.weakest = min(scores)

        frame.trace = [f"{m or 'target'}: {' '.join(self.span_words(it.start, it.end))!r} -> "
                       f"{'not ' if got.neg else ''}{got.atom} ({got.score:.2f})" for m, got, it in literals]
        frame.trace.append(f"asked: {' '.join(self.span_words(t_start, t_end))!r} -> {target.atom} "
                           f"({target.score:.2f})")
        return frame

    def restored_fact(self, it: Item, literals, context) -> Ground | None:
        """`core worn out ... core fine - still lose power?`: in a `still` question, a fact already
        stated, said again in its good state, is the premise undone."""
        if not literals or "still" not in self.words:
            return None
        ws = self.span_words(it.start, it.end)
        good = frozenset(k for k in range(it.start, it.end) if self.toks[k].w in GOOD_STATE)
        if not good and "on time" not in " ".join(ws):
            return None
        said = {x.atom: x.neg for _, x, _ in literals}
        cands = [c for c in self.g.ground(it.start, it.end, context=context, skip=good) if c.atom in said]
        if not cands or cands[0].score < 0.4:
            return None
        return replace(cands[0], neg=not said[cands[0].atom])

    def alternatives(self, start: int, end: int, context) -> Ground | None:
        """`are the stones large or small?` asks which value, when both values fit one argument."""
        g, world = self.g, self.world
        inside = [m for m in g.mentions if all(start <= k < end for k in m[1]) and m[2] >= 1.0]
        for (pred, slot), dom in world.slot_domain.items():
            named = [m for m in inside if m[0] in dom]
            if len({m[0] for m in named}) >= 2:
                skip = frozenset(k for m in named for k in m[1])
                got = pick([c for c in g.ground(start, end, open_slot=True, context=context, skip=skip)
                            if c.pred == pred])
                if got is not None:
                    return got
        return None

    def wh_target(self, start: int, end: int, context) -> Ground | None:
        """`which days of the week will it rain`: the noun phrase after the wh-word names the kind of
        answer, so it is set aside before the rest is matched to a predicate."""
        g, toks = self.g, self.toks
        k = next(j for j in range(start, end) if toks[j].cat == "WH")
        skips = [frozenset()]
        if toks[k].w in ("which", "what"):
            stop = next((j for j in range(k + 1, end) if toks[j].cat in ("AUX", "QP", "WOULD")), end)
            phrase = [j for j in range(k + 1, stop) if g.content[j]]
            head = [j for j in range(k + 1, end) if g.content[j]][:1]
            skips = [frozenset(phrase), frozenset(head), frozenset()]
        value_asked = toks[k].w in ("which", "who", "whom", "whose")
        for skip in dict.fromkeys(skips):
            if skip and not any(g.content[j] for j in range(start, end) if j not in skip):
                continue
            cands = g.ground(start, end, open_slot=True, context=context, skip=skip)
            if value_asked:     # `which neighbour calls about the alarm` asks for a value, not about the alarm
                cands = [c for c in cands if "X" in c.args]
            got = pick(self.rank_open(cands, start, end))
            if got is not None:
                return got
        return None

    def wh_domain(self, start: int, end: int):
        world, toks = self.world, self.toks
        for k in range(start, end):
            if toks[k].cat == "WH":
                for t in toks[k + 1:min(k + 5, end)]:
                    if t.cat or t.w in STOP and t.w not in world.domain_names:
                        continue
                    forms = {t.w, L.stem(t.w)} | {L.stem(r) for r in L.related(L.stem(t.w))}
                    names = [n for n in world.domain_names if n in forms or L.stem(n) in forms]
                    if names:
                        return set().union(*(world.domain_names[n] for n in names))
                    break
                break
        return None

    def only_predicate_over(self, start: int, end: int) -> Ground | None:
        """`which test ...`: if only one predicate ranges over tests, that is the one asked about."""
        values = self.wh_domain(start, end)
        if not values:
            return None
        world = self.world
        preds = [p for (p, slot), dom in world.slot_domain.items() if len(world.by_pred[p][0]) == 1 and dom <= values]
        if len(preds) != 1:
            return None
        return Ground(f"{preds[0]}(X)", False, 0.6, preds[0], ("X",))

    def means_target(self, start: int, end: int) -> Ground | None:
        """`how do I get to work` asks what I take: the one predicate over several choices named by a
        verb of choosing."""
        ws = [L.stem(w) for w in self.words[start:end]]
        k = next(j for j, t in enumerate(self.toks[start:end]) if t.cat == "WH")
        after = set(ws[k + 1:k + 5])
        if not (ws[k] == "how" and after & MOTION_VERBS or ws[k] in ("which", "what") and after & MEANS_NOUNS):
            return None
        world = self.world
        preds = [p for p, rows in world.by_pred.items() if len(rows[0]) == 1 and len(rows) >= 2
                 and CHOICE_WORDS & {L.stem(w) for w in L.name_words(p)}]
        if len(preds) != 1:
            return None
        return Ground(f"{preds[0]}(X)", False, 0.6, preds[0], ("X",))

    def rank_open(self, cands: list[Ground], start: int, end: int) -> list[Ground]:
        """`which door ...` asks about a predicate whose open argument ranges over doors."""
        world, toks = self.world, self.toks
        values = self.wh_domain(start, end)
        if values is None:
            return cands
        out = []
        for c in cands:
            slot = c.args.index("X") if "X" in c.args else None
            if slot is None:
                out.append(c)
                continue
            dom = world.slot_domain[(c.pred, slot)]
            delta = 0.15 if dom <= values else -0.3 if not (dom & values) else 0.0
            out.append(replace(c, score=c.score + delta))
        return sorted(out, key=lambda c: -c.score)

    def elliptical(self, start: int, end: int, literals) -> Ground | None:
        """`erin too?` after `bob has the trait`: the same predicate about someone else."""
        g, world = self.g, self.world
        mentions = [m for m in g.mentions if all(start <= k < end for k in m[1]) and m[2] >= 1.0]
        named = {k for m in mentions for k in m[1]}
        if not mentions or any(g.content[k] and k not in named for k in range(start, end)):
            return None
        said = {m[0] for m in mentions}
        same = [got for _, got, _ in literals if said <= set(got.args)]
        if len({x.atom for x in same}) == 1:
            return Ground(same[0].atom, False, 0.6, same[0].pred, same[0].args)
        for mode, got, it in reversed(literals):
            for slot, old in enumerate(got.args):
                dom = world.slot_domain[(got.pred, slot)]
                fits = [m[0] for m in mentions if m[0] in dom and m[0] != old]
                if len(set(fits)) == 1 and len({m[0] for m in mentions}) == 1:
                    args = list(got.args)
                    args[slot] = fits[0]
                    atom = fmt_atom(got.pred, args)
                    if atom in world.atoms:
                        return Ground(atom, False, 0.6, got.pred, tuple(args))
        return None


def read(text: str, ctx: Context) -> Reading:
    world = world_of(ctx.info)
    toks = tokenize(text, world)
    if not toks:
        return Reading()
    grounder = Grounder(world, toks)
    parser = Parser(toks, grounder.content, world.vocab)
    builder = Builder(world, toks, grounder)
    frames = []
    for cost, items in parser.parses():
        frame = builder.build(cost, items)
        if frame is not None:
            frames.append(frame)
    if not frames:
        unknown = [t.w for t, c, m in zip(toks, grounder.content, grounder.matches) if c and not m
                   and not any(k in mm[1] for k in [toks.index(t)] for mm in grounder.mentions)]
        return Reading(unknown=unknown, trace=["no parse grounded"])
    frames.sort(key=lambda f: -f.score)
    best = frames[0]
    readings = [best.notation()]
    if best.both:
        readings.append(best.notation(as_observe=True))
    closest = []
    for f in frames[1:]:
        n = f.notation()
        if n not in readings and n not in closest:
            closest.append(n)
    return Reading(readings, trace=best.trace, closest=closest[:3])
