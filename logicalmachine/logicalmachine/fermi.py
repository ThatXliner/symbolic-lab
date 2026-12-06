"""Fermi estimation: explicit uncertain quantities, Monte Carlo, shown work.

The continuous-quantity half of logicalmachine.  An estimate file is a list of
lines.  Every distribution is sampled explicitly, so every number in the output
traces back to an input you can read.

Language
--------
    # comment                      anything after '#' is ignored
    name = expr                    define a quantity (names are write-once)
    expr                           a bare expression is reported under its text
    P(condition)                   probability of a condition, with MC std error

Numbers: ``2.7M``, ``3k``, ``1.5B``, ``2T``, ``15%``, ``1e-3``.
Operators: ``+ - * / ^`` (^ is right-associative), comparisons
``< <= > >= == !=``, and ``not`` / ``and`` / ``or`` on conditions.

``a to b`` is a 90% interval: 5% of the mass below ``a`` and 5% above ``b``.
It is lognormal when both ends are positive and normal otherwise.  ``to`` binds
looser than ``+ -``, so ``1/30 to 1/10`` works and ``x * 2 to 3`` means
``(x * 2) to 3``.

Distributions: ``normal(mean, sd)``, ``lognormal(p5, p95)``,
``uniform(a, b)``, ``beta(alpha, beta)``, ``poisson(lambda)``,
``bernoulli(p)``, ``triangular(low, mode, high)``.

Functions: ``min max`` (any number of args), ``log log10 exp sqrt abs``, and the
summaries ``mean(x) median(x) sd(x) quantile(x, q) P(cond)``, which turn a
sampled quantity into a single number.

Semantics: each distribution occurrence draws fresh independent samples, and a
named quantity is drawn once and shared by every reference.  So ``x - x`` is
exactly 0 while ``(2 to 3) - (2 to 3)`` is not.  Arithmetic that is undefined
for a sample (``sqrt`` of a negative, division by zero) yields NaN for that
sample.  NaNs are excluded from statistics and counted in ``Quantity.invalid``.

Entry points: ``evaluate(text, samples, seed) -> Report`` and
``render(report, color=None, ascii=False) -> str``.
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Union

ESTIMATES_DIR = Path(__file__).parent / "estimates"

Z95 = 1.6448536269514722
NAN = math.nan
HIST_BINS = 24

Value = Union[float, list]


class FermiError(Exception):
    def __init__(self, message: str, line: int | None = None, col: int | None = None):
        self.message = message
        self.line = line
        self.col = col
        super().__init__(str(self))

    def __str__(self) -> str:
        where = ""
        if self.line is not None:
            where = f"line {self.line}"
            if self.col is not None:
                where += f", col {self.col}"
            where += ": "
        return where + self.message


class ParseError(FermiError):
    pass


class EvalError(FermiError):
    pass


_SUFFIX = {"k": 1e3, "M": 1e6, "B": 1e9, "T": 1e12, "%": 0.01}
_KEYWORDS = {"to", "and", "or", "not"}
_TOKEN = re.compile(
    r"""(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?P<suf>%|[A-Za-z_]\w*)?
        |(?P<name>[A-Za-z_]\w*)
        |(?P<op><=|>=|==|!=|[-+*/^(),<>=]))""",
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    col: int
    value: float = 0.0


def _tokenize(src: str, line: int) -> list[Token]:
    toks: list[Token] = []
    pos = 0
    while True:
        while pos < len(src) and src[pos].isspace():
            pos += 1
        if pos >= len(src):
            break
        m = _TOKEN.match(src, pos)
        if not m:
            raise ParseError(f"unexpected character {src[pos]!r}", line, pos + 1)
        col = pos + 1
        if m.group("num") is not None:
            value = float(m.group("num"))
            suf = m.group("suf")
            if suf is not None:
                if suf not in _SUFFIX:
                    raise ParseError(
                        f"unknown number suffix {suf!r} (use k, M, B, T or %)", line, col
                    )
                value *= _SUFFIX[suf]
            toks.append(Token("num", m.group(0), col, value))
        elif m.group("name") is not None:
            toks.append(Token("name", m.group("name"), col))
        else:
            toks.append(Token("op", m.group("op"), col))
        pos = m.end()
    toks.append(Token("end", "", len(src) + 1))
    return toks


@dataclass(frozen=True)
class Num:
    value: float
    col: int


@dataclass(frozen=True)
class Name:
    name: str
    col: int


@dataclass(frozen=True)
class Unary:
    op: str
    arg: "Node"
    col: int


@dataclass(frozen=True)
class Binary:
    op: str
    left: "Node"
    right: "Node"
    col: int


@dataclass(frozen=True)
class Interval:
    lo: "Node"
    hi: "Node"
    col: int


@dataclass(frozen=True)
class Call:
    fn: str
    args: tuple
    col: int


Node = Union[Num, Name, Unary, Binary, Interval, Call]


@dataclass(frozen=True)
class Stmt:
    line: int
    target: str | None
    expr: Node
    src: str


def _children(node: Node) -> tuple:
    if isinstance(node, Unary):
        return (node.arg,)
    if isinstance(node, Binary):
        return (node.left, node.right)
    if isinstance(node, Interval):
        return (node.lo, node.hi)
    if isinstance(node, Call):
        return node.args
    return ()


def _draws_directly(node: Node) -> bool:
    if isinstance(node, Interval) or (isinstance(node, Call) and node.fn in DISTS):
        return True
    return any(_draws_directly(c) for c in _children(node))


_CMP = {"<", "<=", ">", ">=", "==", "!="}


class _Parser:
    def __init__(self, toks: list[Token], line: int):
        self.toks = toks
        self.i = 0
        self.line = line

    def err(self, msg: str, tok: Token) -> ParseError:
        return ParseError(msg, self.line, tok.col)

    @property
    def cur(self) -> Token:
        return self.toks[self.i]

    def at(self, kind: str, text: str | None = None) -> bool:
        t = self.cur
        return t.kind == kind and (text is None or t.text == text)

    def take(self) -> Token:
        t = self.cur
        self.i += 1
        return t

    def expect_op(self, text: str) -> Token:
        if not self.at("op", text):
            raise self.err(f"expected {text!r}, found {self._describe(self.cur)}", self.cur)
        return self.take()

    @staticmethod
    def _describe(t: Token) -> str:
        return "end of line" if t.kind == "end" else repr(t.text)

    def statement(self, src: str) -> Stmt:
        target = None
        if self.cur.kind == "name" and self.toks[1].kind == "op" and self.toks[1].text == "=":
            name = self.cur
            if name.text in _KEYWORDS or name.text in FUNCS or name.text in DISTS:
                raise self.err(f"{name.text!r} is reserved and cannot be a name", name)
            target = name.text
            self.i = 2
        expr = self.expr()
        if not self.at("end"):
            t = self.cur
            hint = " (use == to compare)" if t.text == "=" else ""
            raise self.err(f"unexpected {self._describe(t)}{hint}", t)
        return Stmt(self.line, target, expr, src)

    def expr(self) -> Node:
        node = self.and_()
        while self.at("name", "or"):
            t = self.take()
            node = Binary("or", node, self.and_(), t.col)
        return node

    def and_(self) -> Node:
        node = self.not_()
        while self.at("name", "and"):
            t = self.take()
            node = Binary("and", node, self.not_(), t.col)
        return node

    def not_(self) -> Node:
        if self.at("name", "not"):
            t = self.take()
            return Unary("not", self.not_(), t.col)
        return self.cmp()

    def cmp(self) -> Node:
        node = self.rng()
        if self.cur.kind == "op" and self.cur.text in _CMP:
            t = self.take()
            node = Binary(t.text, node, self.rng(), t.col)
            if self.cur.kind == "op" and self.cur.text in _CMP:
                raise self.err("chained comparison; join conditions with 'and'", self.cur)
        return node

    def rng(self) -> Node:
        node = self.sum()
        if self.at("name", "to"):
            t = self.take()
            node = Interval(node, self.sum(), t.col)
        return node

    def sum(self) -> Node:
        node = self.term()
        while self.cur.kind == "op" and self.cur.text in ("+", "-"):
            t = self.take()
            node = Binary(t.text, node, self.term(), t.col)
        return node

    def term(self) -> Node:
        node = self.unary()
        while self.cur.kind == "op" and self.cur.text in ("*", "/"):
            t = self.take()
            node = Binary(t.text, node, self.unary(), t.col)
        return node

    def unary(self) -> Node:
        if self.at("op", "-"):
            t = self.take()
            return Unary("-", self.unary(), t.col)
        if self.at("op", "+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> Node:
        base = self.atom()
        if self.at("op", "^"):
            t = self.take()
            return Binary("^", base, self.unary(), t.col)
        return base

    def atom(self) -> Node:
        t = self.cur
        if t.kind == "num":
            self.take()
            return Num(t.value, t.col)
        if t.kind == "name":
            if t.text in _KEYWORDS:
                raise self.err(f"unexpected keyword {t.text!r}", t)
            self.take()
            if self.at("op", "("):
                return self.call(t)
            return Name(t.text, t.col)
        if self.at("op", "("):
            self.take()
            node = self.expr()
            self.expect_op(")")
            return node
        raise self.err(f"expected a value, found {self._describe(t)}", t)

    def call(self, name_tok: Token) -> Node:
        fn = name_tok.text
        arity = DISTS[fn].arity if fn in DISTS else FUNCS[fn].arity if fn in FUNCS else None
        if arity is None:
            raise self.err(f"unknown function {fn!r}", name_tok)
        self.expect_op("(")
        args = []
        if not self.at("op", ")"):
            args.append(self.expr())
            while self.at("op", ","):
                self.take()
                args.append(self.expr())
        self.expect_op(")")
        lo, hi = arity
        if not lo <= len(args) <= (hi if hi is not None else len(args)):
            want = str(lo) if lo == hi else f"{lo}+" if hi is None else f"{lo} to {hi}"
            raise self.err(f"{fn}() takes {want} argument(s), got {len(args)}", name_tok)
        return Call(fn, tuple(args), name_tok.col)


def parse(text: str) -> list[Stmt]:
    stmts: list[Stmt] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        code = raw.split("#", 1)[0]
        if not code.strip():
            continue
        toks = _tokenize(code, lineno)
        stmts.append(_Parser(toks, lineno).statement(code.strip()))
    return stmts


class _Bad(Exception):
    pass


Drawer = Callable[[random.Random], float]


@dataclass(frozen=True)
class Dist:
    arity: tuple
    prep: Callable[..., Drawer]


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise _Bad(msg)


def _normal(mean, sd):
    _need(sd >= 0, f"sd must be >= 0, got {sd:g}")
    return lambda r: r.gauss(mean, sd)


def _lognormal_from_ci(lo, hi):
    _need(0 < lo < hi, f"needs 0 < p5 < p95, got {lo:g}, {hi:g}")
    mu = (math.log(lo) + math.log(hi)) / 2
    sigma = (math.log(hi) - math.log(lo)) / (2 * Z95)
    return lambda r: math.exp(r.gauss(mu, sigma))


def _interval(lo, hi):
    _need(lo < hi, f"'a to b' needs a < b, got {lo:g} to {hi:g}")
    if lo > 0:
        return _lognormal_from_ci(lo, hi)
    return _normal((lo + hi) / 2, (hi - lo) / (2 * Z95))


def _uniform(a, b):
    _need(a < b, f"needs a < b, got {a:g}, {b:g}")
    return lambda r: r.uniform(a, b)


def _beta(a, b):
    _need(a > 0 and b > 0, f"shape parameters must be > 0, got {a:g}, {b:g}")
    return lambda r: r.betavariate(a, b)


def _poisson(lam):
    _need(lam >= 0, f"lambda must be >= 0, got {lam:g}")
    if lam >= 30:
        return lambda r: max(0.0, float(round(r.gauss(lam, math.sqrt(lam)))))
    limit = math.exp(-lam)

    def draw(r: random.Random) -> float:
        k, p = 0, r.random()
        while p > limit:
            k += 1
            p *= r.random()
        return float(k)

    return draw


def _bernoulli(p):
    _need(0 <= p <= 1, f"p must be in [0, 1], got {p:g}")
    return lambda r: 1.0 if r.random() < p else 0.0


def _triangular(low, mode, high):
    _need(low <= mode <= high and low < high, f"needs low <= mode <= high, got {low:g}, {mode:g}, {high:g}")
    return lambda r: r.triangular(low, high, mode)


DISTS: dict[str, Dist] = {
    "normal": Dist((2, 2), _normal),
    "lognormal": Dist((2, 2), _lognormal_from_ci),
    "uniform": Dist((2, 2), _uniform),
    "beta": Dist((2, 2), _beta),
    "poisson": Dist((1, 1), _poisson),
    "bernoulli": Dist((1, 1), _bernoulli),
    "triangular": Dist((3, 3), _triangular),
}
_INTERVAL = Dist((2, 2), _interval)


class _Domain(Exception):
    pass


def _div(a, b):
    if b == 0:
        raise _Domain("division by zero")
    return a / b


def _pow(a, b):
    try:
        return math.pow(a, b)
    except OverflowError:
        return math.inf
    except ValueError:
        raise _Domain(f"{a:g} ^ {b:g} is undefined") from None


def _log(a):
    if not a > 0:
        raise _Domain(f"log of {a:g}")
    return math.log(a)


def _log10(a):
    if not a > 0:
        raise _Domain(f"log10 of {a:g}")
    return math.log10(a)


def _exp(a):
    try:
        return math.exp(a)
    except OverflowError:
        return math.inf


def _sqrt(a):
    if a < 0:
        raise _Domain(f"sqrt of {a:g}")
    return math.sqrt(a)


def _bool(x) -> float:
    return 1.0 if x else 0.0


_BINARY: dict[str, Callable[[float, float], float]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _div,
    "^": _pow,
    "<": lambda a, b: _bool(a < b),
    "<=": lambda a, b: _bool(a <= b),
    ">": lambda a, b: _bool(a > b),
    ">=": lambda a, b: _bool(a >= b),
    "==": lambda a, b: _bool(a == b),
    "!=": lambda a, b: _bool(a != b),
    "and": lambda a, b: _bool(a != 0 and b != 0),
    "or": lambda a, b: _bool(a != 0 or b != 0),
}


@dataclass(frozen=True)
class Func:
    arity: tuple
    elementwise: Callable | None = None
    summary: Callable | None = None


def _finite(xs: list) -> list:
    return [x for x in xs if x == x]


def _quantile_sorted(xs: list, q: float) -> float:
    if not xs:
        return NAN
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mean(xs: list) -> float:
    return math.fsum(xs) / len(xs) if xs else NAN


def _sd(xs: list) -> float:
    if len(xs) < 2:
        return 0.0 if xs else NAN
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


FUNCS: dict[str, Func] = {
    "min": Func((1, None), elementwise=min),
    "max": Func((1, None), elementwise=max),
    "log": Func((1, 1), elementwise=_log),
    "log10": Func((1, 1), elementwise=_log10),
    "exp": Func((1, 1), elementwise=_exp),
    "sqrt": Func((1, 1), elementwise=_sqrt),
    "abs": Func((1, 1), elementwise=abs),
    "mean": Func((1, 1), summary=lambda xs: _mean(xs)),
    "median": Func((1, 1), summary=lambda xs: _quantile_sorted(sorted(xs), 0.5)),
    "sd": Func((1, 1), summary=lambda xs: _sd(xs)),
    "quantile": Func((2, 2), summary=None),
    "P": Func((1, 1), summary=None),
}


@dataclass(frozen=True)
class Stats:
    n: int
    median: float
    mean: float
    sd: float
    p5: float
    p95: float
    hist: tuple
    log_scale: bool

    @property
    def is_point(self) -> bool:
        return self.p5 == self.p95


def _histogram(xs: list) -> tuple[tuple, bool]:
    lo, hi = _quantile_sorted(xs, 0.01), _quantile_sorted(xs, 0.99)
    if not lo < hi:
        return (len(xs),), False
    log_scale = lo > 0 and hi / lo >= 30
    f = math.log if log_scale else (lambda v: v)
    a, b = f(lo), f(hi)
    counts = [0] * HIST_BINS
    for x in xs:
        if lo <= x <= hi:
            counts[min(HIST_BINS - 1, int((f(x) - a) / (b - a) * HIST_BINS))] += 1
    return tuple(counts), log_scale


def compute_stats(values: list) -> tuple[Stats, int]:
    xs = sorted(_finite(values))
    invalid = len(values) - len(xs)
    if not xs:
        return Stats(0, NAN, NAN, NAN, NAN, NAN, (), False), invalid
    hist, log_scale = _histogram(xs)
    return (
        Stats(len(xs), _quantile_sorted(xs, 0.5), _mean(xs), _sd(xs),
              _quantile_sorted(xs, 0.05), _quantile_sorted(xs, 0.95), hist, log_scale),
        invalid,
    )


def _ranks(xs: list) -> list:
    order = sorted(range(len(xs)), key=xs.__getitem__)
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(xs: list, ys: list) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if x == x and y == y]
    if len(pairs) < 3:
        return 0.0
    rx, ry = _ranks([p[0] for p in pairs]), _ranks([p[1] for p in pairs])
    mx, my = _mean(rx), _mean(ry)
    sxx = math.fsum((a - mx) ** 2 for a in rx)
    syy = math.fsum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return 0.0
    return math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


@dataclass
class Quantity:
    name: str
    line: int
    src: str
    stats: Stats
    samples: list = field(repr=False)
    invalid: int = 0
    is_input: bool = False


@dataclass
class Probability:
    name: str
    line: int
    src: str
    p: float
    se: float
    hits: int
    n: int
    samples: list = field(repr=False)


@dataclass(frozen=True)
class Sensitivity:
    name: str
    rank_corr: float
    share: float


@dataclass
class Report:
    items: list
    samples: int
    seed: int | None
    target: str | None = None
    sensitivity: list = field(default_factory=list)

    def __getitem__(self, name: str):
        for item in self.items:
            if item.name == name:
                return item
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        return any(item.name == name for item in self.items)

    @property
    def quantities(self) -> list:
        return [i for i in self.items if isinstance(i, Quantity)]

    @property
    def probabilities(self) -> list:
        return [i for i in self.items if isinstance(i, Probability)]


class _Evaluator:
    def __init__(self, n: int, rng: random.Random):
        self.n = n
        self.rng = rng
        self.env: dict[str, Value] = {}

    def lift(self, fn: Callable, args: list, col: int) -> Value:
        if not any(isinstance(a, list) for a in args):
            try:
                return fn(*args)
            except _Domain as e:
                raise EvalError(f"{e}", col=col) from None
        cols = [a if isinstance(a, list) else [a] * self.n for a in args]
        out = []
        for row in zip(*cols):
            try:
                out.append(fn(*row))
            except _Domain:
                out.append(NAN)
        return out

    def draw(self, dist: Dist, args: list, col: int, label: str) -> list:
        try:
            if not any(isinstance(a, list) for a in args):
                one = dist.prep(*args)
                return [one(self.rng) for _ in range(self.n)]
            cols = [a if isinstance(a, list) else [a] * self.n for a in args]
            return [dist.prep(*row)(self.rng) for row in zip(*cols)]
        except _Bad as e:
            raise EvalError(f"{label}: {e}", col=col) from None

    def indicator(self, node: Node, col: int) -> list:
        v = self.eval(node)
        xs = v if isinstance(v, list) else [v] * self.n
        if any(x == x and x not in (0.0, 1.0) for x in xs):
            raise EvalError("P() needs a condition such as 'x > 3', not a continuous quantity", col=col)
        return xs

    def eval(self, node: Node) -> Value:
        if isinstance(node, Num):
            return node.value
        if isinstance(node, Name):
            if node.name not in self.env:
                raise EvalError(f"undefined name {node.name!r}", col=node.col)
            return self.env[node.name]
        if isinstance(node, Unary):
            v = self.eval(node.arg)
            op = (lambda a: -a) if node.op == "-" else (lambda a: _bool(a == 0))
            return self.lift(op, [v], node.col)
        if isinstance(node, Binary):
            left, right = self.eval(node.left), self.eval(node.right)
            return self.lift(_BINARY[node.op], [left, right], node.col)
        if isinstance(node, Interval):
            args = [self.eval(node.lo), self.eval(node.hi)]
            return self.draw(_INTERVAL, args, node.col, "interval")
        return self.call(node)

    def call(self, node: Call) -> Value:
        if node.fn in DISTS:
            args = [self.eval(a) for a in node.args]
            return self.draw(DISTS[node.fn], args, node.col, node.fn)
        if node.fn == "P":
            ind = self.indicator(node.args[0], node.col)
            return _mean(_finite(ind))
        func = FUNCS[node.fn]
        args = [self.eval(a) for a in node.args]
        if func.elementwise:
            return self.lift(func.elementwise, args, node.col)
        if node.fn == "quantile":
            q = args[1]
            if isinstance(q, list) or not 0 <= q <= 1:
                raise EvalError("quantile(x, q) needs a point value q in [0, 1]", col=node.col)
            xs = args[0] if isinstance(args[0], list) else [args[0]]
            return _quantile_sorted(sorted(_finite(xs)), q)
        xs = args[0] if isinstance(args[0], list) else [args[0]]
        return func.summary(_finite(xs))

    def as_samples(self, v: Value) -> list:
        return v if isinstance(v, list) else [v] * self.n


def _is_p_call(node: Node) -> bool:
    return isinstance(node, Call) and node.fn == "P"


def _sensitivity(report: Report) -> None:
    candidates = [i for i in report.items if _varies(i)]
    if not candidates:
        return
    derived = [i for i in candidates if isinstance(i, Quantity) and not i.is_input]
    target = derived[-1] if derived else candidates[-1]
    report.target = target.name
    corrs = []
    for item in report.items:
        if item is target or not isinstance(item, Quantity) or not item.is_input:
            continue
        if item.stats.is_point:
            continue
        corrs.append((item.name, spearman(item.samples, target.samples)))
    total = math.fsum(c * c for _, c in corrs)
    report.sensitivity = sorted(
        (Sensitivity(n, c, (c * c / total) if total else 0.0) for n, c in corrs),
        key=lambda s: -abs(s.rank_corr),
    )


def _varies(item) -> bool:
    xs = _finite(item.samples)
    return len(set(xs)) > 1


def evaluate(text: str, samples: int = 10000, seed: int | None = 0) -> Report:
    """Run every line of ``text`` and return a structured Report.

    ``seed`` makes the run deterministic; ``None`` seeds from the OS.
    Raises ParseError or EvalError, both carrying a line number.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")
    stmts = parse(text)
    ev = _Evaluator(samples, random.Random(seed))
    items: list = []
    for st in stmts:
        try:
            if st.target is not None and st.target in ev.env:
                raise EvalError(f"{st.target!r} is already defined", col=1)
            items.append(_run(ev, st))
        except FermiError as e:
            if e.line is None:
                raise EvalError(e.message, st.line, e.col) from None
            raise
    report = Report(items, samples, seed)
    _sensitivity(report)
    return report


def _run(ev: _Evaluator, st: Stmt):
    name = st.target or st.src
    if _is_p_call(st.expr):
        ind = ev.indicator(st.expr.args[0], st.expr.col)
        valid = _finite(ind)
        hits = int(sum(valid))
        n = len(valid)
        p = hits / n if n else NAN
        padj = (hits + 1) / (n + 2) if n else NAN
        se = math.sqrt(padj * (1 - padj) / n) if n else NAN
        if st.target:
            ev.env[st.target] = p
        return Probability(name, st.line, st.src, p, se, hits, n, ind)
    value = ev.eval(st.expr)
    if st.target:
        ev.env[st.target] = value
    samples = ev.as_samples(value)
    stats, invalid = compute_stats(samples)
    if invalid == len(samples):
        raise EvalError("every sample is undefined (NaN)", col=1)
    return Quantity(name, st.line, st.src, stats, samples, invalid,
                    is_input=st.target is not None and _draws_directly(st.expr))


def evaluate_file(path: str | os.PathLike, samples: int = 10000, seed: int | None = 0) -> Report:
    return evaluate(Path(path).read_text(encoding="utf-8"), samples, seed)


def list_estimates() -> list[Path]:
    return sorted(ESTIMATES_DIR.glob("*.fermi"))


_BLOCKS = "▁▂▃▄▅▆▇█"
_ASCII_BLOCKS = ".:-=+*#@"


def fmt_num(x: float) -> str:
    if x != x:
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"
    rounded = abs(float(f"{x:.3g}"))
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if rounded >= limit:
            return f"{float(f'{x / limit:.3g}'):g}{suffix}" if rounded < 1e15 else f"{x:.3g}"
    return f"{x:.3g}"


def sparkline(stats: Stats, ascii: bool = False) -> str:
    if stats.n == 0:
        return ""
    blocks = _ASCII_BLOCKS if ascii else _BLOCKS
    if len(stats.hist) <= 1:
        return "(point value)"
    top = max(stats.hist)
    cells = []
    for c in stats.hist:
        cells.append(" " if c == 0 else blocks[min(7, math.ceil(c / top * 8) - 1)])
    return "".join(cells) + (" log x" if stats.log_scale else "")


def _paint(enabled: bool, code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


def render(report: Report, color: bool | None = None, ascii: bool = False) -> str:
    """Terminal display.  ``color=None`` colors only when stdout is a tty."""
    if color is None:
        color = sys.stdout.isatty()

    def paint(code, text):
        return _paint(color, code, text)

    seed = "random" if report.seed is None else report.seed
    lines = [paint("2", f"{report.samples:,} samples, seed {seed}")]
    quantities = [i for i in report.items if isinstance(i, Quantity)]
    width = max([len(i.name) for i in report.items] + [4])
    if quantities:
        head = f"{'':<{width}}  {'median':>8}  {'mean':>8}  {'90% interval':^19}  distribution"
        lines.append(paint("2", head))
    for item in report.items:
        label = item.name.ljust(width)
        if isinstance(item, Probability):
            pct = f"{item.p * 100:.1f}%" if item.n else "n/a"
            lines.append(
                f"{paint('1', label)}  = {paint('1;33', pct)}"
                + paint("2", f"  +/- {item.se * 100:.2f}% MC std error ({item.hits:,}/{item.n:,} draws)")
            )
            continue
        s = item.stats
        interval = f"[{fmt_num(s.p5)}, {fmt_num(s.p95)}]"
        row = (f"{paint('1', label)}  {fmt_num(s.median):>8}  {fmt_num(s.mean):>8}  "
               f"{interval:^19}  {paint('36', sparkline(s, ascii))}")
        lines.append(row)
        if item.invalid:
            lines.append(paint("31", f"{'':<{width}}  warning: {item.invalid:,} samples undefined, excluded"))
    if report.sensitivity:
        lines += ["", paint("1", f"What drives {report.target}") + paint("2", "  (Spearman rank correlation, share of squared correlation)")]
        w = max(len(s.name) for s in report.sensitivity)
        for s in report.sensitivity:
            bar = ("#" if ascii else "█") * round(s.share * 20)
            lines.append(f"  {s.name:<{w}}  {s.rank_corr:+.2f}  {s.share * 100:4.0f}%  {paint('36', bar)}")
    return "\n".join(lines)
