"""Find laws in tables by searching formulas, smallest first.

A law here is an invariant: a formula built from the columns whose value is the
same in every row, within what the measurement precision allows. That is
BACON's notion of a law (Langley and Simon, 1977-1987), searched exhaustively
instead of by BACON's hand-written ratio heuristics.

The grammar has no physics in it. Leaves are the table's columns and any
concepts in the library. Operators are generic arithmetic: `*`, `/`, `+`, `-`,
square, cube, and square root. Three classical filters keep the search honest:

- Units. `+` and `-` only combine quantities of the same dimension.
- Tautology. Each formula also runs on random inputs. A formula that is
  constant there too, such as `a/a`, says nothing about the world.
- Minimum description length. A candidate costs the bits to write the formula,
  plus 0.5·log2(1 + z²) bits per row for a deviation of z measurement errors
  (near zero inside the error bars, growing like log2|z| outside), plus
  Rissanen's 0.5·log2(n) bits for each fitted constant. The shortest total wins.
"""

from __future__ import annotations

import math
from fractions import Fraction
import random
from dataclasses import dataclass
from typing import Callable

import sympy

from .data import Dataset
from .units import Dim

UNARY: dict[str, tuple[Callable[[float], float], Callable[[Dim], Dim]]] = {
    "sq": (lambda x: x * x, lambda d: d ** 2),
    "cube": (lambda x: x * x * x, lambda d: d ** 3),
    "sqrt": (lambda x: math.sqrt(x) if x >= 0 else math.nan, lambda d: d ** Fraction(1, 2)),
}
BINARY: dict[str, Callable[[float, float], float]] = {
    "*": lambda x, y: x * y,
    "/": lambda x, y: x / y if y != 0 else math.nan,
    "+": lambda x, y: x + y,
    "-": lambda x, y: x - y,
}
RANDOM_SAMPLES = 8


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()
    name: str = ""

    @property
    def size(self) -> int:
        return 1 + sum(a.size for a in self.args)

    def leaves(self) -> set[str]:
        if self.op == "var":
            return {self.name}
        return set().union(*(a.leaves() for a in self.args))

    def evaluate(self, env: dict[str, float]) -> float:
        if self.op == "var":
            return env[self.name]
        if self.op in UNARY:
            return UNARY[self.op][0](self.args[0].evaluate(env))
        return BINARY[self.op](self.args[0].evaluate(env), self.args[1].evaluate(env))

    def to_sympy(self, symbols: dict[str, sympy.Symbol]):
        if self.op == "var":
            return symbols[self.name]
        a = [x.to_sympy(symbols) for x in self.args]
        return {
            "sq": lambda: a[0] ** 2, "cube": lambda: a[0] ** 3, "sqrt": lambda: sympy.sqrt(a[0]),
            "*": lambda: a[0] * a[1], "/": lambda: a[0] / a[1], "+": lambda: a[0] + a[1], "-": lambda: a[0] - a[1],
        }[self.op]()

    def __str__(self) -> str:
        if self.op == "var":
            return self.name
        if self.op in UNARY:
            return f"{self.op}({self.args[0]})"
        return f"({self.args[0]} {self.op} {self.args[1]})"


def var(name: str) -> Expr:
    return Expr("var", name=name)


@dataclass
class Concept:
    """A named formula kept for reuse, as in DreamCoder's library."""
    name: str
    expr: Expr
    dim: Dim
    note: str = ""


@dataclass
class Law:
    expr: Expr
    dim: Dim
    value_by_group: dict[str, float]
    max_z: float
    formula_bits: float
    data_bits: float

    @property
    def bits(self) -> float:
        return self.formula_bits + self.data_bits

    def pretty(self, symbols: dict[str, sympy.Symbol] | None = None) -> str:
        return str(sympy.simplify(self.expr.to_sympy(symbols or _symbols(self.expr.leaves()))))


@dataclass
class SearchStats:
    formulas_built: int = 0
    rejected_units: int = 0
    rejected_tautology: int = 0
    distinct: int = 0


def _symbols(names) -> dict[str, sympy.Symbol]:
    return {n: sympy.Symbol(n, positive=True) for n in names}


def _sig(values: tuple[float, ...]) -> tuple:
    return tuple(float(f"{v:.10g}") for v in values)


def find_laws(
    ds: Dataset,
    max_size: int = 7,
    library: list[Concept] | None = None,
    columns: list[str] | None = None,
    per_group: bool = False,
    max_z: float = 3.0,
    top: int = 5,
    seed: int = 0,
    stats: SearchStats | None = None,
) -> list[Law]:
    """Every formula up to `max_size` nodes that is invariant across the rows.

    With `per_group`, a formula only has to be invariant within each group of
    rows (for example, each central body), and may take a different value in
    each group.
    """
    stats = stats if stats is not None else SearchStats()
    rng = random.Random(seed)
    names = columns or list(ds.columns)
    library = library or []
    rows = range(len(ds))
    env_rows = [{n: ds.columns[n].values[i] for n in names} for i in rows]
    rand_envs = [{n: rng.uniform(0.5, 2.0) for n in names} for _ in range(RANDOM_SAMPLES)]
    for c in library:
        for env in env_rows + rand_envs:
            env[c.name] = c.expr.evaluate(env)

    leaves = [(var(n), ds.columns[n].dim) for n in names] + [(var(c.name), c.dim) for c in library]
    by_size: dict[int, list[tuple[Expr, Dim, tuple, tuple]]] = {}
    seen: set = set()
    found: list[Law] = []

    def admit(e: Expr, d: Dim, size: int):
        stats.formulas_built += 1
        try:
            v = tuple(e.evaluate(env) for env in env_rows)
            r = tuple(e.evaluate(env) for env in rand_envs)
        except (OverflowError, ZeroDivisionError, ValueError):
            return
        if not all(map(math.isfinite, v + r)):
            return
        key = (d, _sig(v), _sig(r))
        if key in seen:
            return
        seen.add(key)
        if _spread(r) < 1e-9:
            stats.rejected_tautology += 1
            return
        stats.distinct += 1
        by_size.setdefault(size, []).append((e, d, v, r))
        law = _score(e, d, v, ds, names, library, env_rows, per_group, len(leaves))
        if law is not None and law.max_z <= max_z:
            found.append(law)

    for e, d in leaves:
        admit(e, d, 1)
    for size in range(2, max_size + 1):
        for e, d, _, _ in by_size.get(size - 1, []):
            for op, (_, dim_fn) in UNARY.items():
                admit(Expr(op, (e,)), dim_fn(d), size)
        for left in range(1, size - 1):
            right = size - 1 - left
            for e1, d1, _, _ in by_size.get(left, []):
                for e2, d2, _, _ in by_size.get(right, []):
                    for op in BINARY:
                        if op in "+-" and d1 != d2:
                            stats.rejected_units += 1
                            continue
                        dim = d1 * d2 if op == "*" else d1 / d2 if op == "/" else d1
                        admit(Expr(op, (e1, e2)), dim, size)
    found.sort(key=lambda law: (law.bits, law.expr.size))
    distinct: list[Law] = []
    symbols = _symbols(names + [c.name for c in library])
    for law in found:
        if not any(same_law(law.expr, kept.expr, symbols) for kept in distinct):
            distinct.append(law)
            if len(distinct) == top:
                break
    return distinct


def _spread(values) -> float:
    scale = max(abs(x) for x in values)
    if scale == 0:
        return math.inf
    values = [x / scale for x in values]
    mean = sum(values) / len(values)
    if mean == 0:
        return math.inf
    return math.sqrt(sum((x - mean) ** 2 for x in values) / len(values)) / abs(mean)


def _row_sigma(e: Expr, env: dict[str, float], ds: Dataset, i: int, names: list[str], library: list[Concept]) -> float:
    """Measurement error of e in row i, propagated from each column's precision."""
    base = e.evaluate(env)
    total = 0.0
    for n in names:
        delta = ds.columns[n].precision[i]
        bumped = dict(env)
        bumped[n] = env[n] + delta
        for c in library:
            bumped[c.name] = c.expr.evaluate(bumped)
        total += (e.evaluate(bumped) - base) ** 2
    return math.sqrt(total)


def _score(e, d, v, ds, names, library, env_rows, per_group, n_leaves) -> Law | None:
    groups = ds.groups if per_group and ds.groups else ["all"] * len(ds)
    order = list(dict.fromkeys(groups))
    if len(order) == 1 and _spread(v) > 0.5:
        return None
    try:
        sigmas = [_row_sigma(e, env_rows[i], ds, i, names, library) for i in range(len(ds))]
    except (OverflowError, ZeroDivisionError, ValueError):
        return None
    if not all(s > 0 and math.isfinite(s) for s in sigmas):
        return None
    values, worst, data_bits = {}, 0.0, 0.0
    for g in order:
        idx = [i for i, gi in enumerate(groups) if gi == g]
        if len(idx) < 3:
            return None
        scale = max(abs(v[i]) for i in idx)
        if scale == 0:
            return None
        vs = {i: v[i] / scale for i in idx}
        ss = {i: sigmas[i] / scale for i in idx}
        w = [1 / ss[i] ** 2 for i in idx]
        mean = sum(wi * vs[i] for wi, i in zip(w, idx)) / sum(w)
        for i in idx:
            z = (vs[i] - mean) / ss[i]
            worst = max(worst, abs(z))
            data_bits += 0.5 * math.log2(1 + z * z)
        data_bits += 0.5 * math.log2(len(idx))
        values[g] = mean * scale
    if len(order) > 1:
        spread_between = _spread(list(values.values()))
        if spread_between < 1e-3:
            return None
    token_kinds = n_leaves + len(UNARY) + len(BINARY)
    return Law(e, d, values, worst, e.size * math.log2(token_kinds), data_bits)


def same_law(a: Expr, b: Expr, symbols: dict[str, sympy.Symbol]) -> bool:
    return equivalent_invariant(a, b.to_sympy(symbols), symbols)


def equivalent_invariant(found: Expr, target, symbols: dict[str, sympy.Symbol]) -> bool:
    """True when `found` is a power of `target` times a constant, so both state the same law.

    Both must be products of powers of positive quantities. Then log(found) and
    log(target) are linear in the log of each variable, and the two laws agree
    exactly when the coefficient vectors are proportional.
    """
    def coefficients(expr):
        logged = sympy.expand_log(sympy.log(sympy.powsimp(expr, force=True)), force=True)
        coeffs = {}
        for s in symbols.values():
            coeffs[s] = logged.coeff(sympy.log(s))
        rest = sympy.simplify(logged - sum(c * sympy.log(s) for s, c in coeffs.items()))
        return coeffs, rest.free_symbols

    symbols = {**{n: sympy.Symbol(n, positive=True) for n in found.leaves()}, **symbols}
    f, f_free = coefficients(found.to_sympy(symbols))
    t, t_free = coefficients(target)
    if f_free or t_free:
        return False
    pivot = next((s for s in symbols.values() if t[s] != 0), None)
    if pivot is None or f[pivot] == 0:
        return False
    k = f[pivot] / t[pivot]
    return all(sympy.simplify(f[s] - k * t[s]) == 0 for s in symbols.values())
