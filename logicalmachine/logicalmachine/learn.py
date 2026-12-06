from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from .engine import ChoiceGroup, ProbClause, is_tunable
from .infer import Compiler, InconsistentEvidence
from .parser import ParseError, parse_program
from .terms import Struct, fmt


@dataclass
class LearnResult:
    iterations: int
    log_likelihood: list[float]
    params: dict[tuple[int, int], float]
    examples: int

    @property
    def converged(self) -> bool:
        h = self.log_likelihood
        return len(h) >= 2 and abs(h[-1] - h[-2]) < 1e-6


def parse_examples(text: str, source: str = "<examples>") -> list[list[tuple[object, bool]]]:
    examples = []
    for block in re.split(r"(?m)^\s*-{3,}\s*$", text):
        if not block.strip():
            continue
        ex = []
        for term, _, line in parse_program(block, source):
            ex.append(_literal(term, source, line))
        if ex:
            examples.append(ex)
    return examples


def _literal(t, source, line) -> tuple[object, bool]:
    if isinstance(t, Struct) and t.name == "evidence" and len(t.args) in (1, 2):
        val = True
        if len(t.args) == 2:
            v = t.args[1]
            if not (isinstance(v, Struct) and v.name in ("true", "false")):
                raise ParseError(f"evidence value must be true or false, got {fmt(v)}", line, source)
            val = v.name == "true"
        inner, pos = _literal(t.args[0], source, line)
        return inner, pos == val
    if isinstance(t, Struct) and t.name in ("not", "\\+") and len(t.args) == 1:
        inner, pos = _literal(t.args[0], source, line)
        return inner, not pos
    return t, True


def learn(world, examples, iterations: int = 100, tol: float = 1e-7) -> LearnResult:
    kb = world.kb
    tunable = {cid for cid, _ in kb.params}
    if not tunable:
        raise ValueError("the program has no learnable probabilities; write them as t(0.5)::fact.")
    counts: dict = {}
    for ex in examples:
        k = frozenset(ex)
        counts[k] = counts.get(k, 0) + 1
    compiled = []
    grounder = world._grounder({})
    for ex, weight in counts.items():
        comp = Compiler(world.choices, world.max_bdd_nodes)
        atoms = [(grounder.ground_goal(g), v) for g, v in ex]
        formulas = comp.atoms(grounder, [a for a, _ in atoms])
        bdd = comp.bdd
        fe = bdd.conj_all(formulas[a] if v else bdd.neg(formulas[a]) for a, v in atoms)
        if fe == 0:
            raise InconsistentEvidence(f"an example is impossible under the model's structure: {_show(ex)}")
        groups = [k for k in comp.group_vars if k[0] in tunable]
        compiled.append((comp, fe, groups, weight))

    history: list[float] = []
    it = 0
    for it in range(1, iterations + 1):
        num: dict = defaultdict(float)
        den: dict = defaultdict(float)
        ll = 0.0
        for comp, fe, groups, weight in compiled:
            _refresh(comp, world.choices)
            bdd = comp.bdd
            pe = bdd.wmc(fe)
            if pe <= 0.0:
                raise InconsistentEvidence("an example has probability 0 under the current parameters")
            ll += weight * math.log(pe)
            for key in groups:
                g = world.choices[key]
                for i in range(len(g.probs)):
                    if (key[0], i) in kb.params:
                        num[(key[0], i)] += weight * bdd.wmc(bdd.conj(comp.option(key, i), fe)) / pe
                        den[(key[0], i)] += weight
        for k in num:
            kb.params[k] = num[k] / den[k]
        for g in world.choices.values():
            for i, (p, _) in enumerate(g.clause.heads):
                if is_tunable(p):
                    g.probs[i] = kb.params[(g.clause.id, i)]
        history.append(ll)
        if len(history) >= 2 and abs(history[-1] - history[-2]) < tol:
            break
    return LearnResult(it, history, dict(kb.params), len(examples))


def _show(ex) -> str:
    return ", ".join(fmt(a) if v else f"not {fmt(a)}" for a, v in ex)


def _refresh(comp: Compiler, choices: dict[tuple, ChoiceGroup]):
    for key, vs in comp.group_vars.items():
        remaining = 1.0
        for v, p in zip(vs, choices[key].probs):
            if remaining <= 1e-12:
                q = 0.0
            elif abs(p - remaining) <= 1e-12:
                q = 1.0
            else:
                q = min(max(p / remaining, 0.0), 1.0)
            comp.bdd.probs[v] = q
            remaining -= p


def learned_clauses(world) -> list[str]:
    out = []
    for pc in world.kb.prob_clauses:
        if not any(is_tunable(p) for p, _ in pc.heads):
            continue
        out.append(_clause_text(pc, world.kb.params))
    return out


def _clause_text(pc: ProbClause, params: dict) -> str:
    heads = []
    for i, (p, h) in enumerate(pc.heads):
        prob = f"{params[(pc.id, i)]:.4g}" if is_tunable(p) else fmt(p)
        heads.append(f"{prob}::{fmt(h)}")
    text = "; ".join(heads)
    if fmt(pc.body) != "true":
        text += f" :- {fmt(pc.body)}"
    return text + "."
