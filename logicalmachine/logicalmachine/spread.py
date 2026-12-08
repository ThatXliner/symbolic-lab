"""How well an answer is known, given how well its numbers are known.

The question's BDD is compiled once. Each number is then drawn many times
from its pedigree, and the BDD is re-weighted under every draw in a single
pass, so S draws cost one traversal with lists of S values at each node.

Draws are tied: one draw per distinct number, shared by every grounding that
uses it. Under evidence e, each draw is weighted by P(e | draw), which turns
the prior over the numbers into the posterior given what was observed (self-
normalised importance sampling). The range is the weighted 10th to 90th
percentile of P(q | e, draw).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from .bdd import FALSE, TRUE, BudgetExceeded
from .dists import dirichlet_sample
from .engine import is_tunable
from .infer import Compiler, InconsistentEvidence, stick_break
from . import pedigree
from .question import Question, parse_question

DRAWS = 2000  # decision D8 in docs/NUMBERS_PLAN.md
MIN_EFFECTIVE = 0.1  # the smallest effective share of draws, so 200 of the default 2,000
NODE_CAP = 200_000
LEVEL = 0.8


@dataclass
class Spread:
    """An 80% range for an answer, from uncertainty in the world's numbers."""
    point: float
    lo: float
    hi: float
    draws: int
    effective: float
    numbers: int
    tags: dict[str, int]
    level: float = LEVEL
    guess_strength: float = 0.0
    values: list[float] | None = None
    weights: list[float] | None = None
    ties: dict | None = None


class NoSpread(Exception):
    """A range cannot be given for this question; the message says why."""


def spread(world, question: str | Question, draws: int = DRAWS, seed: int = 0, tied: bool = True,
           keep_draws: bool = False) -> Spread:
    q = parse_question(question) if isinstance(question, str) else question
    if q.kind not in ("prob", "why"):
        raise NoSpread("ranges are for probability questions")
    deadline = time.monotonic() + world.exact_time_budget
    comp = Compiler(world.choices, world.max_bdd_nodes, deadline)
    try:
        with world._deadline(q, deadline):
            fq, fe, _ = world._compile(q, comp)
    except BudgetExceeded:
        raise NoSpread("no range: this question is too large for exact inference, and ranges need an exact BDD") from None
    comp.bdd.deadline = None
    bdd = comp.bdd
    both = bdd.conj(fq, fe)
    if bdd.size(both) + bdd.size(fe) > NODE_CAP:
        raise NoSpread(f"the question's BDD has more than {NODE_CAP:,} nodes")
    point_den = bdd.wmc(fe)
    if point_den <= 1e-15:
        raise InconsistentEvidence("the evidence is impossible in this world model (probability 0)")
    point = bdd.wmc(both) / point_den

    used = {bdd.labels[v][0] for v in bdd.support(both) | bdd.support(fe)}
    ties = _ties(world, comp, tied, used)
    for attempt in (draws, 2 * draws):
        drawn = draw_numbers(ties, attempt, seed)
        per_var: list = list(bdd.probs)
        for key, vs in comp.group_vars.items():
            tie = _tie_of(world, key, tied)
            if tie not in drawn:
                continue
            samples = drawn[tie]
            columns = list(zip(*(stick_break(s) for s in samples)))
            for v, col in zip(vs, columns):
                per_var[v] = list(col)
        num, den = wmc_batch(bdd, [both, fe], per_var, attempt)
        effective = sum(den) ** 2 / sum(d * d for d in den) if any(den) else 0.0
        if effective >= MIN_EFFECTIVE * attempt:
            break
    else:
        raise NoSpread(f"range unreliable: the evidence is rare under these numbers "
                       f"(effective draws {effective:.0f} of {attempt:,})")
    values = [n / d if d > 0 else 0.0 for n, d in zip(num, den)]
    lo, hi = weighted_quantiles(values, den, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    tags: dict[str, int] = {}
    for prior in ties.values():
        for tag in prior[2]:
            tags[tag] = tags.get(tag, 0) + 1
    return Spread(point, lo, hi, attempt, effective, sum(len(p[2]) for p in ties.values()), tags, LEVEL,
                  pedigree.GUESS_STRENGTH,
                  values=values if keep_draws else None, weights=den if keep_draws else None,
                  ties=ties if keep_draws else None)


def draw_numbers(ties: dict, size: int, seed: int) -> dict:
    """`size` draws of every tied number, in a fixed order so a seed reproduces them."""
    rng = random.Random(seed)
    return {tie: [_draw(prior, rng) for _ in range(size)] for tie, prior in sorted(ties.items(), key=_order)}


def _ties(world, comp: Compiler, tied: bool, used: set) -> dict:
    """Each distinct number's prior: tie -> ("dirichlet", alphas, tags, heads) or ("fixed", probs, tags)."""
    out = {}
    for key in comp.group_vars:
        tie = _tie_of(world, key, tied)
        if key not in used:
            continue
        if tie not in out:
            out[tie] = _prior(world.choices[key])
    return out


def _tie_of(world, key, tied: bool):
    """Groundings of one clause with the same numbers share a draw; untied, every grounding draws its own."""
    g = world.choices[key]
    return (g.clause.id, tuple(g.probs)) if tied else key


def _order(item):
    tie, _ = item
    return repr(tie)


def _prior(g) -> tuple:
    specs = g.clause.specs
    probs = list(g.probs)
    tags = tuple("learnable" if is_tunable(p) else (specs[i].tag if specs else "guessed")
                 for i, (p, _) in enumerate(g.clause.heads))
    alphas = [s.alpha for s in specs] if specs and all(s.alpha is not None for s in specs) else None
    if alphas is None:
        alphas = [p * pedigree.GUESS_STRENGTH for p in probs]
        rest = (1.0 - sum(probs)) * pedigree.GUESS_STRENGTH
    elif len(specs) == 1:
        rest = specs[0].rest
    else:
        rest = specs[0].alpha + specs[0].rest - sum(alphas)
    if any(a <= 1e-12 for a in alphas) or (rest <= 1e-12 and len(probs) == 1):
        return ("fixed", probs, tags)
    return ("dirichlet", alphas + ([rest] if rest > 1e-12 else []), tags, len(probs))


def _draw(prior, rng: random.Random) -> list[float]:
    if prior[0] == "fixed":
        return prior[1]
    sample = dirichlet_sample(prior[1], rng)
    return sample[:prior[3]]


def wmc_batch(bdd, roots: list[int], per_var: list, size: int) -> list[list[float]]:
    """Weighted model counts of each root under `size` weightings at once.

    per_var[v] is either one probability or a list of `size` probabilities.
    """
    zero, one = [0.0] * size, [1.0] * size
    memo = {FALSE: zero, TRUE: one}
    for root in roots:
        stack = [root]
        while stack:
            n = stack[-1]
            if n in memo:
                stack.pop()
                continue
            v, lo, hi = bdd.nodes[n]
            if lo in memo and hi in memo:
                p, a, b = per_var[v], memo[lo], memo[hi]
                if isinstance(p, list):
                    memo[n] = [x + q * (y - x) for x, y, q in zip(a, b, p)]
                else:
                    memo[n] = [x + p * (y - x) for x, y in zip(a, b)]
                stack.pop()
            else:
                if lo not in memo:
                    stack.append(lo)
                if hi not in memo:
                    stack.append(hi)
    return [memo[r] for r in roots]


def weighted_quantiles(values: list[float], weights: list[float], qs: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    total = math.fsum(weights)
    out, acc, i = [], 0.0, 0
    for q in sorted(qs):
        target = q * total
        while i < len(order) - 1 and acc + weights[order[i]] < target:
            acc += weights[order[i]]
            i += 1
        out.append(values[order[i]])
    return out
