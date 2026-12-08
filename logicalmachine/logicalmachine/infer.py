from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from .bdd import BDD, FALSE, TRUE
from .engine import ChoiceGroup, Grounder, GroundProgram, PrologError
from .terms import fmt


class InconsistentEvidence(PrologError):
    pass


class NotStratified(PrologError):
    pass


def sccs(roots, succ) -> list[list]:
    index: dict = {}
    low: dict = {}
    on_stack: set = set()
    stack: list = []
    out: list = []
    counter = 0
    for root in roots:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(succ(root)))]
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(succ(w))))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(comp)
    return out


def _deps(program: GroundProgram, atom) -> list:
    out = []
    seen = set()
    for body in program.rules.get(atom, ()):
        for lit in body:
            if lit[0] == "a" and lit[1] not in seen:
                seen.add(lit[1])
                out.append(lit[1])
    return out


def strata(program: GroundProgram, targets) -> list[list]:
    comps = sccs(targets, lambda a: _deps(program, a))
    for comp in comps:
        if len(comp) == 1 and comp[0] not in _deps(program, comp[0]):
            continue
        members = set(comp)
        for a in comp:
            for body in program.rules.get(a, ()):
                for lit in body:
                    if lit[0] == "a" and not lit[2] and lit[1] in members:
                        raise NotStratified(
                            f"negation through recursion: {fmt(a)} depends negatively on {fmt(lit[1])}"
                        )
    return comps


def stick_break(probs) -> list[float]:
    """Head probabilities as a chain of binary choices: head i given that no earlier head was chosen."""
    out = []
    remaining = 1.0
    for p in probs:
        if remaining <= 1e-12:
            q = 0.0
        elif abs(p - remaining) <= 1e-12:
            q = 1.0
        else:
            q = p / remaining
        out.append(min(max(q, 0.0), 1.0))
        remaining -= p
    return out


class Compiler:
    def __init__(self, choices: dict[tuple, ChoiceGroup], max_nodes: int = 2_000_000, deadline: float | None = None):
        self.bdd = BDD(max_nodes, deadline)
        self.choices = choices
        self.group_vars: dict[tuple, list[int]] = {}
        self._opt: dict[tuple, int] = {}
        self._atoms: dict[int, dict] = {}

    def group_var_list(self, key) -> list[int]:
        vs = self.group_vars.get(key)
        if vs is None:
            g = self.choices[key]
            vs = [self.bdd.new_var(q, (key, i)) for i, q in enumerate(stick_break(g.probs))]
            self.group_vars[key] = vs
        return vs

    def set_group_probs(self, key, probs) -> None:
        """Give a compiled group new head probabilities without recompiling."""
        for v, q in zip(self.group_vars[key], stick_break(probs)):
            self.bdd.probs[v] = q

    def option(self, key, i: int) -> int:
        k = (key, i)
        u = self._opt.get(k)
        if u is None:
            vs = self.group_var_list(key)
            u = self.bdd.var_node(vs[i])
            for j in range(i):
                u = self.bdd.conj(u, self.bdd.neg(self.bdd.var_node(vs[j])))
            self._opt[k] = u
        return u

    def none_option(self, key) -> int:
        vs = self.group_var_list(key)
        return self.bdd.conj_all(self.bdd.neg(self.bdd.var_node(v)) for v in vs)

    def atoms(self, grounder: Grounder, targets: list) -> dict:
        memo = self._atoms.setdefault(id(grounder), {})
        todo = [t for t in targets if t not in memo]
        if not todo:
            return memo
        program = grounder.program
        bdd = self.bdd
        for comp in strata(program, todo):
            if all(a in memo for a in comp):
                continue
            members = set(comp)
            recursive = len(comp) > 1 or comp[0] in _deps(program, comp[0])

            def body_formula(body, cur):
                u = TRUE
                for lit in body:
                    if lit[0] == "c":
                        f = self.option(lit[1], lit[2])
                    else:
                        a = lit[1]
                        f = cur[a] if a in members else memo.get(a, FALSE)
                        if not lit[2]:
                            f = bdd.neg(f)
                    u = bdd.conj(u, f)
                    if u == FALSE:
                        break
                return u

            if not recursive:
                a = comp[0]
                memo[a] = bdd.disj_all(body_formula(b, {}) for b in program.rules.get(a, ()))
                continue
            cur = {a: FALSE for a in comp}
            changed = True
            while changed:
                changed = False
                for a in comp:
                    f = bdd.disj_all(body_formula(b, cur) for b in program.rules.get(a, ()))
                    if f != cur[a]:
                        cur[a] = f
                        changed = True
            memo.update(cur)
        return memo


def evaluate_world(program: GroundProgram, comps: list[list], picks: dict) -> dict:
    stage: dict = {}
    counter = 0

    def holds(lit) -> bool:
        if lit[0] == "c":
            return picks.get(lit[1]) == lit[2]
        t = lit[1] in stage
        return t if lit[2] else not t

    for comp in comps:
        while True:
            newly = [
                a for a in comp
                if a not in stage and any(all(holds(l) for l in body) for body in program.rules.get(a, ()))
            ]
            if not newly:
                break
            counter += 1
            for a in newly:
                stage[a] = counter
    return stage


@dataclass
class Estimate:
    p: float
    method: Literal["exact", "sampling"]
    samples: int = 0
    accepted: int = 0
    stderr: float = 0.0
    bdd_nodes: int = 0
    choices_used: int = 0
    note: str = ""

    def interval(self) -> tuple[float, float]:
        if self.method == "exact":
            return (self.p, self.p)
        return (max(0.0, self.p - 1.96 * self.stderr), min(1.0, self.p + 1.96 * self.stderr))


@dataclass
class Lever:
    group: ChoiceGroup
    outcomes: list[tuple[str, float]]
    prior: list[tuple[str, float]]

    @property
    def swing(self) -> float:
        ps = [p for _, p in self.outcomes if not math.isnan(p)]
        return (max(ps) - min(ps)) if ps else 0.0


@dataclass
class ProofNode:
    text: str
    kind: Literal["atom", "choice", "not", "fact", "seen"]
    children: list["ProofNode"] = field(default_factory=list)
    chance: float | None = None
    cause: str = ""


@dataclass
class Explanation:
    estimate: Estimate
    story_share: float
    world: list[tuple[ChoiceGroup, int | None]]
    proof: ProofNode | None
    levers: list[Lever]
    holds_in_best_world: bool = True
    reasons: list[str] = field(default_factory=list)
