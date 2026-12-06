"""Fields over space and time, their units, and reduction modulo a set of equations."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy

from .units import ONE, LENGTH, TIME, Dim

x, y, z, t = sympy.symbols("x y z t", real=True)
SPACE = (x, y, z)
COORDS = (x, y, z, t)


@dataclass(frozen=True)
class Quantity:
    name: str
    dim: Dim
    vector: bool = False
    constant: bool = False

    @property
    def value(self):
        if self.constant:
            return sympy.Symbol(self.name, positive=True)
        if self.vector:
            return sympy.Matrix([sympy.Function(f"{self.name}_{c}")(*COORDS) for c in "xyz"])
        return sympy.Function(self.name)(*COORDS)


def dt(f):
    return f.diff(t)


def div(v):
    return sum(v[i].diff(SPACE[i]) for i in range(3))


def grad(s):
    return sympy.Matrix([s.diff(c) for c in SPACE])


def curl(v):
    return sympy.Matrix([
        v[2].diff(y) - v[1].diff(z),
        v[0].diff(z) - v[2].diff(x),
        v[1].diff(x) - v[0].diff(y),
    ])


def dim_of(expr, quantities: dict[str, Quantity]) -> Dim:
    """The dimension of a scalar expression, or an error if it adds unlike units."""
    if isinstance(expr, sympy.MatrixBase):
        dims = {dim_of(c, quantities) for c in expr if c != 0}
        if len(dims) > 1:
            raise ValueError(f"components of {expr} have different units")
        return dims.pop() if dims else ONE
    if expr.is_Number:
        return ONE
    if isinstance(expr, sympy.Symbol):
        return quantities[expr.name].dim
    if isinstance(expr, sympy.Derivative):
        d = dim_of(expr.expr, quantities)
        for var, n in expr.variable_count:
            d = d / (TIME if var == t else LENGTH) ** n
        return d
    if isinstance(expr, sympy.core.function.AppliedUndef):
        return quantities[expr.func.__name__.split("_")[0]].dim
    if isinstance(expr, sympy.Add):
        dims = {dim_of(a, quantities) for a in expr.args}
        if len(dims) > 1:
            raise ValueError(f"{expr} adds quantities with units {', '.join(map(str, dims))}")
        return dims.pop()
    if isinstance(expr, sympy.Mul):
        d = ONE
        for a in expr.args:
            d = d * dim_of(a, quantities)
        return d
    if isinstance(expr, sympy.Pow) and expr.exp.is_Rational:
        return dim_of(expr.base, quantities) ** Fraction(int(expr.exp.p), int(expr.exp.q))
    raise ValueError(f"cannot find the units of {expr}")


def _pivot_rank(atom) -> tuple:
    spatial = sum(n for v, n in atom.variable_count if v != t) if isinstance(atom, sympy.Derivative) else 0
    order = sum(n for _, n in atom.variable_count) if isinstance(atom, sympy.Derivative) else 0
    return (spatial, order, str(atom))


def reduce_modulo(expr, equations: list) -> object:
    """Rewrite expr using equations (each `e == 0`) until none applies.

    Each equation is solved for its most spatial derivative, which is
    substituted wherever it appears. What survives is expressed in the
    quantities the equations cannot eliminate, usually rates of change in time.
    """
    expr = sympy.expand(expr)
    rules = []
    for eq in equations:
        eq = sympy.expand(eq)
        atoms = sorted(eq.atoms(sympy.Derivative), key=_pivot_rank, reverse=True)
        if not atoms:
            continue
        pivot = atoms[0]
        solved = sympy.solve(eq, pivot)
        if len(solved) == 1:
            rules.append((pivot, solved[0]))
    for _ in range(len(rules) + 1):
        before = expr
        for pivot, value in rules:
            if expr.has(pivot):
                expr = sympy.expand(expr.subs(pivot, value))
        if expr == before:
            break
    return sympy.simplify(expr)


def static(expr):
    """expr in the static regime, where every rate of change in time is zero."""
    derivs = [d for d in expr.atoms(sympy.Derivative) if any(v == t for v, _ in d.variable_count)]
    return expr.subs({d: 0 for d in derivs})
