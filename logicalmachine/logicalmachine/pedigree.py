"""Where each probability in a world came from, and how well it is known.

An annotation may be a bare number, as always, or a wrapper that says where
the number came from:

    0.25::rain.                         guessed: a typed number
    beta(3, 7)::meeting.                a Beta distribution
    between(0.3, 0.6)::bed_late.        a 90% interval, fitted as a Beta
    guess(0.9, 20)::set_alarm.          a point worth about 20 cases
    counts(71, 365, noaa)::rain.        71 of 365, from the cited reference class
    counts(71, 365, noaa, weight(0.3))  the same count, discounted to 30%

`KnowledgeBase.add_clause` replaces each wrapper with its point value, so the
grounder and inference see an ordinary number and bare-number worlds answer
exactly as before. The `HeadSpec` keeps the rest for ranges and audits.
"""

from __future__ import annotations

from dataclasses import dataclass

from .builtins import PrologError
from .dists import fit_between
from .terms import Struct, fmt

TAGS = ("guessed", "drafted", "symmetry", "counted", "mechanism", "learned", "published")
GUESS_STRENGTH = 4.0  # what a bare typed number is worth, in cases; decision D1 in docs/NUMBERS_PLAN.md
COUNT_PRIOR = 1.0  # pseudo-count added to each outcome of a count (Laplace); decision D2
DRAFTED_CAP = 10.0  # the most a number an LLM wrote may be worth


@dataclass(frozen=True)
class HeadSpec:
    """One head's number: how it was written, where it came from, and its distribution's parameters.

    `alpha` is the head's Beta or Dirichlet parameter and `rest` the weight on
    every other outcome, so a single head is Beta(alpha, rest). For a bare
    number written as an expression, `point` is None until grounding.
    """
    form: str
    tag: str
    point: float | None
    alpha: float | None = None
    rest: float | None = None
    source: str | None = None
    count: tuple[float, float] | None = None

    @property
    def worth(self) -> float | None:
        """Roughly how many cases of evidence the number stands for."""
        if self.alpha is None or self.rest is None:
            return GUESS_STRENGTH if self.tag in ("guessed", "drafted") else None
        return self.alpha + self.rest


WRAPPERS = {("beta", 2), ("between", 2), ("guess", 2), ("counts", 3), ("counts", 4)}


def is_wrapper(p) -> bool:
    return isinstance(p, Struct) and (p.name, len(p.args)) in WRAPPERS


def read(p, default_tag: str, where: str) -> HeadSpec:
    """The spec for one annotation term. Wrapper arguments must be numbers or atoms when the world loads."""
    if not is_wrapper(p):
        point = float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None
        return HeadSpec(fmt(p), default_tag, point)
    name, args = p.name, p.args
    if name == "beta":
        a, b = _numbers(args, where, name)
        _need(a > 0 and b > 0, where, f"beta(A, B) needs A > 0 and B > 0, got {fmt(p)}")
        return HeadSpec(fmt(p), default_tag, a / (a + b), a, b)
    if name == "between":
        lo, hi = _numbers(args, where, name)
        try:
            a, b = fit_between(lo, hi)
        except ValueError as e:
            raise PrologError(f"{where}: {e}") from None
        return HeadSpec(fmt(p), default_tag, a / (a + b), a, b)
    if name == "guess":
        point, weight = _numbers(args, where, name)
        _need(0 <= point <= 1 and weight > 0, where, f"guess(P, W) needs 0 <= P <= 1 and W > 0, got {fmt(p)}")
        return HeadSpec(fmt(p), default_tag, point, point * weight, (1 - point) * weight)
    k, n = _numbers(args[:2], where, name)
    _need(0 <= k <= n and n > 0, where, f"counts(K, N, Source) needs 0 <= K <= N, got {fmt(p)}")
    source = args[2]
    _need(isinstance(source, Struct) and not source.args, where, f"the source of a count must be a name, got {fmt(source)}")
    weight = 1.0
    if len(args) == 4:
        w = args[3]
        ok = isinstance(w, Struct) and w.name == "weight" and len(w.args) == 1 and _is_number(w.args[0])
        _need(ok and 0 < w.args[0] <= 1, where, f"a count's discount is weight(W) with 0 < W <= 1, got {fmt(w)}")
        weight = float(w.args[0])
    return HeadSpec(fmt(p), "counted", None, source=source.name, count=(k * weight, n * weight))


def finish_counts(specs: list[HeadSpec], where: str) -> list[HeadSpec]:
    """Give each counted head of a clause its Dirichlet posterior mean; the heads must share one N."""
    counted = [s for s in specs if s.count is not None]
    if not counted:
        return specs
    _need(len(counted) == len(specs), where, "an annotated disjunction must count every head or none of them")
    totals = {s.count[1] for s in counted}
    _need(len(totals) == 1, where, f"every head of a counted disjunction must name the same N, got {sorted(totals)}")
    (n,) = totals
    seen = sum(s.count[0] for s in counted)
    _need(seen <= n + 1e-9, where, f"the head counts add up to {seen:g}, more than N = {n:g}")
    outcomes = len(specs) + (0 if len(specs) == 1 else 1)
    total = n + COUNT_PRIOR * (outcomes if len(specs) > 1 else 2)
    out = []
    for s in specs:
        alpha = s.count[0] + COUNT_PRIOR
        out.append(HeadSpec(s.form, s.tag, alpha / total, alpha, total - alpha, s.source, s.count))
    return out


def _numbers(args, where: str, name: str) -> tuple[float, ...]:
    _need(all(_is_number(a) for a in args), where, f"{name}(...) needs numbers, got {', '.join(fmt(a) for a in args)}")
    return tuple(float(a) for a in args)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _need(ok: bool, where: str, message: str):
    if not ok:
        raise PrologError(f"{where}: {message}")
