"""Probabilistic engine checked against an independent brute-force oracle.

The oracle never touches logicalmachine's code. Programs are built as Python
data (`Spec`), rendered to Prolog text for the engine, and evaluated by the
oracle by enumerating every assignment of the random choices and computing
the stratified least model of each world with a naive Datalog evaluator.
"""

from __future__ import annotations

import doctest
import itertools
import math
import random
import subprocess
import sys
import time
from pathlib import Path
import unittest
from collections import defaultdict
from dataclasses import dataclass, field

from logicalmachine import World
from logicalmachine.engine import PrologError
from logicalmachine.infer import InconsistentEvidence
from logicalmachine.parser import ParseError

TOL = 1e-9
ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# oracle
#
# An atom is a tuple ("name", arg, ...). Strings that start with an uppercase
# letter are variables. A literal is (atom, positive). The pseudo-atom
# ("!=", A, B) is an inequality test.


def _is_var(x) -> bool:
    return isinstance(x, str) and x[:1].isupper()


def _subst(a, sub):
    return (a[0],) + tuple(sub.get(x, x) if _is_var(x) else x for x in a[1:])


def _match(pattern, fact, sub):
    if pattern[0] != fact[0] or len(pattern) != len(fact):
        return None
    out = dict(sub)
    for p, f in zip(pattern[1:], fact[1:]):
        if _is_var(p):
            if p in out:
                if out[p] != f:
                    return None
            else:
                out[p] = f
        elif p != f:
            return None
    return out


def _joins(pos, by_pred, sub):
    if not pos:
        yield sub
        return
    first = pos[0]
    for fact in list(by_pred.get((first[0], len(first)), ())):
        s2 = _match(first, fact, sub)
        if s2 is not None:
            yield from _joins(pos[1:], by_pred, s2)


def _check_rest(body, sub, model):
    for a, positive in body:
        if a[0] == "!=":
            x, y = (sub.get(t, t) for t in a[1:])
            if x == y:
                return False
        elif not positive:
            if _subst(a, sub) in model:
                return False
    return True


@dataclass
class PClause:
    probs: list
    heads: list
    body: list = field(default_factory=list)
    level: int = 0


@dataclass
class Rule:
    head: tuple
    body: list
    level: int = 0


@dataclass
class Spec:
    rules: list = field(default_factory=list)
    pclauses: list = field(default_factory=list)
    extra_text: str = ""

    # -- rendering for the engine
    def text(self) -> str:
        lines = []
        for pc in self.pclauses:
            hs = "; ".join(f"{p}::{render_atom(h)}" for p, h in zip(pc.probs, pc.heads))
            lines.append(f"{hs} :- {render_body(pc.body)}." if pc.body else f"{hs}.")
        for r in self.rules:
            lines.append(f"{render_atom(r.head)} :- {render_body(r.body)}." if r.body else f"{render_atom(r.head)}.")
        return "\n".join(lines) + "\n" + self.extra_text

    def levels(self):
        return sorted({r.level for r in self.rules} | {pc.level for pc in self.pclauses})


def render_atom(a) -> str:
    if a[0] == "!=":
        return f"{a[1]} \\= {a[2]}"
    return a[0] if len(a) == 1 else f"{a[0]}({', '.join(a[1:])})"


def render_body(body) -> str:
    pos = [render_atom(a) for a, p in body if p and a[0] != "!="]
    neq = [render_atom(a) for a, p in body if a[0] == "!="]
    neg = [f"\\+ {render_atom(a)}" for a, p in body if not p]
    return ", ".join(pos + neq + neg)


def render_lit(a, positive: bool) -> str:
    return render_atom(a) if positive else f"not {render_atom(a)}"


def render_question(target, evidence=(), do=None, cf=None) -> str:
    q = ", ".join(render_lit(a, v) for a, v in target)
    if len(target) > 1:
        q = f"({q})"
    if cf:
        q += " @ " + ", ".join(render_lit(a, v) for a, v in cf.items())
    cond = [f"do({render_lit(a, v)})" for a, v in (do or {}).items()]
    cond += [render_lit(a, v) for a, v in evidence]
    return f"P({q}{' | ' + ', '.join(cond) if cond else ''})"


class Oracle:
    def __init__(self, spec: Spec, extra_true=()):
        self.spec = spec
        self.instances = self._ground(set(extra_true))

    def _ground(self, extra_true):
        """Ground instances of probabilistic clauses whose body may hold in some world.

        Possible atoms are over-approximated by ignoring negation and letting
        every probabilistic head hold.
        """
        model = set(extra_true)
        by_pred = defaultdict(set)
        for a in model:
            by_pred[(a[0], len(a))].add(a)
        clauses = [([r.head], r.body) for r in self.spec.rules]
        clauses += [(pc.heads, pc.body) for pc in self.spec.pclauses]
        changed = True
        while changed:
            changed = False
            for heads, body in clauses:
                pos = [a for a, p in body if p and a[0] != "!="]
                for sub in list(_joins(pos, by_pred, {})):
                    if not _check_rest([(a, p) for a, p in body if a[0] == "!="], sub, model):
                        continue
                    for h in heads:
                        g = _subst(h, sub)
                        if g not in model:
                            model.add(g)
                            by_pred[(g[0], len(g))].add(g)
                            changed = True
        out = []
        for pc in self.spec.pclauses:
            pos = [a for a, p in pc.body if p and a[0] != "!="]
            seen = set()
            for sub in _joins(pos, by_pred, {}):
                if not _check_rest([(a, p) for a, p in pc.body if a[0] == "!="], sub, set()):
                    continue
                k = tuple(sorted(sub.items()))
                if k in seen:
                    continue
                seen.add(k)
                heads = [_subst(h, sub) for h in pc.heads]
                body = [(_subst(a, sub), p) for a, p in pc.body]
                out.append((pc.probs, heads, body, pc.level))
        return out

    def worlds(self):
        opts = []
        for probs, *_ in self.instances:
            o = [(i, p) for i, p in enumerate(probs)]
            rest = 1.0 - sum(probs)
            if rest > 1e-12:
                o.append((None, rest))
            opts.append(o)
        for combo in itertools.product(*opts):
            w = 1.0
            for _, p in combo:
                w *= p
            yield [i for i, _ in combo], w

    def model(self, picks, do: dict) -> set:
        model = {a for a, v in do.items() if v}
        by_pred = defaultdict(set)
        for a in model:
            by_pred[(a[0], len(a))].add(a)
        ground_rules = defaultdict(list)
        for (probs, heads, body, level), k in zip(self.instances, picks):
            if len(heads) > 1:
                # an annotated disjunction is one multi-valued variable: do(h) fixes its value to h
                forced = [i for i, h in enumerate(heads) if do.get(h) is True]
                if forced:
                    k = forced[0]
            if k is not None:
                ground_rules[level].append((heads[k], body))
        rules = defaultdict(list)
        for r in self.spec.rules:
            rules[r.level].append((r.head, r.body))
        for level in sorted(set(rules) | set(ground_rules)):
            rs = rules[level] + ground_rules[level]
            changed = True
            while changed:
                changed = False
                for head, body in rs:
                    pos = [a for a, p in body if p and a[0] != "!="]
                    for sub in list(_joins(pos, by_pred, {})):
                        if not _check_rest(body, sub, model):
                            continue
                        h = _subst(head, sub)
                        if h in do or h in model:
                            continue
                        model.add(h)
                        by_pred[(h[0], len(h))].add(h)
                        changed = True
        return model

    def prob(self, target, evidence=(), do=None, cf=None):
        do = dict(do or {})
        num = den = 0.0
        for picks, w in self.worlds():
            mf = self.model(picks, do)
            if not all((a in mf) == v for a, v in evidence):
                continue
            den += w
            mq = self.model(picks, {**do, **cf}) if cf else mf
            if all((a in mq) == v for a, v in target):
                num += w
        return None if den == 0 else num / den

    def distribution(self, pattern, evidence=(), do=None, cf=None):
        """P(instance) for every ground instance of ``pattern`` with nonzero probability."""
        do = dict(do or {})
        num = defaultdict(float)
        den = 0.0
        for picks, w in self.worlds():
            mf = self.model(picks, do)
            if not all((a in mf) == v for a, v in evidence):
                continue
            den += w
            mq = self.model(picks, {**do, **cf}) if cf else mf
            for a in mq:
                if _match(pattern, a, {}) is not None:
                    num[a] += w
        return {a: v / den for a, v in num.items() if v / den > 0}


def oracle_for(spec, do=None, cf=None) -> Oracle:
    extra = [a for a, v in {**(do or {}), **(cf or {})}.items() if v]
    return Oracle(spec, extra)


def engine_p(w: World, target, evidence=(), do=None, cf=None, **kw):
    return w.ask(render_question(target, evidence, do, cf), **kw).estimate


# --------------------------------------------------------------------------
# random program generators


def _p(rng) -> float:
    return round(rng.uniform(0.05, 0.95), 2)


def _ad_probs(rng, n):
    if rng.random() < 0.4:
        cuts = sorted(rng.sample(range(5, 96, 5), n - 1))
        parts = [b - a for a, b in zip([0] + cuts, cuts + [100])]
        return [x / 100 for x in parts]
    budget = 100
    out = []
    for _ in range(n):
        x = rng.randint(5, max(5, budget // (n - len(out)) - 1))
        out.append(x)
        budget -= x
    return [x / 100 for x in out]


def has_deterministic_cycle(spec) -> bool:
    """True when atoms with no random ancestry recurse on each other.

    The engine solves such predicates with plain SLD resolution, which loops
    on cycles (see Recursion.test_deterministic_cycle_*), so the random
    probability tests steer around them.
    """
    prob = {h[0] for pc in spec.pclauses for h in pc.heads}
    changed = True
    while changed:
        changed = False
        for r in spec.rules:
            if r.head[0] not in prob and any(a[0] in prob for a, _ in r.body):
                prob.add(r.head[0])
                changed = True
    graph = defaultdict(set)
    for r in spec.rules:
        if r.head[0] not in prob:
            graph[r.head[0]] |= {a[0] for a, _ in r.body if a[0] != "!=" and a[0] not in prob}
    state = {}

    def visit(n):
        state[n] = 1
        for m in graph[n]:
            if state.get(m) == 1 or (m not in state and visit(m)):
                return True
        state[n] = 2
        return False

    return any(n not in state and visit(n) for n in list(graph))


def gen_propositional(rng):
    while True:
        spec, names = _gen_propositional(rng)
        if not has_deterministic_cycle(spec):
            return spec, names


def _gen_propositional(rng):
    n = rng.randint(4, 7)
    names = [(f"a{i}",) for i in range(n)]
    level = {a: i // 2 for i, a in enumerate(names)}
    spec = Spec()
    groups = 0
    for a in names:
        if rng.random() < 0.45 and groups < 7:
            spec.pclauses.append(PClause([_p(rng)], [a], [], level[a]))
            groups += 1
    for _ in range(rng.randint(0, 2)):
        if groups >= 8:
            break
        L = rng.choice(sorted(set(level.values())))
        same = [a for a in names if level[a] == L]
        if len(same) < 2:
            continue
        heads = rng.sample(same, 2)
        body = _rand_body(rng, names, level, L, rng.randint(0, 2))
        spec.pclauses.append(PClause(_ad_probs(rng, 2), heads, body, L))
        groups += 1
    for _ in range(rng.randint(3, 8)):
        h = rng.choice(names)
        L = level[h]
        body = _rand_body(rng, names, level, L, rng.randint(1, 3))
        spec.rules.append(Rule(h, body, L))
    defined = {r.head for r in spec.rules} | {h for pc in spec.pclauses for h in pc.heads}
    for a in names:
        if a not in defined:
            spec.extra_text += f"{a[0]} :- fail.\n"
    return spec, names


def _rand_body(rng, names, level, L, k):
    body = []
    for _ in range(k):
        lower = [a for a in names if level[a] < L]
        if lower and rng.random() < 0.3:
            body.append((rng.choice(lower), False))
        else:
            body.append((rng.choice([a for a in names if level[a] <= L]), True))
    return body


def gen_graph(rng):
    k = rng.randint(3, 5)
    nodes = [f"n{i}" for i in range(k)]
    spec = Spec()
    pairs = [(x, y) for x in nodes for y in nodes if x != y or rng.random() < 0.1]
    rng.shuffle(pairs)
    nprob = 0
    for x, y in pairs[: rng.randint(3, 8)]:
        if (rng.random() < 0.8 or nprob == 0) and nprob < 8:
            spec.pclauses.append(PClause([_p(rng)], [("edge", x, y)], [], 0))
            nprob += 1
        else:
            spec.rules.append(Rule(("edge", x, y), [], 0))
    for x in nodes:
        spec.rules.append(Rule(("node", x), [], 0))
    style = rng.choice(["left", "right", "double"])
    spec.rules.append(Rule(("path", "X", "Y"), [(("edge", "X", "Y"), True)], 1))
    if style == "left":
        body = [(("path", "X", "Z"), True), (("edge", "Z", "Y"), True)]
    elif style == "right":
        body = [(("edge", "X", "Z"), True), (("path", "Z", "Y"), True)]
    else:
        body = [(("path", "X", "Z"), True), (("path", "Z", "Y"), True)]
    spec.rules.append(Rule(("path", "X", "Y"), body, 1))
    spec.rules.append(Rule(("cut_off", "X", "Y"),
                           [(("node", "X"), True), (("node", "Y"), True), (("!=", "X", "Y"), True),
                            (("path", "X", "Y"), False)], 2))
    if rng.random() < 0.5:
        spec.pclauses.append(PClause(_ad_probs(rng, 2), [("alarm", "X"), ("quiet", "X")],
                                     [(("cut_off", "n0", "X"), True)], 3))
    spec.extra_text += "alarm(_) :- fail.\nquiet(_) :- fail.\n"
    return spec, nodes, style


def gen_infection(rng):
    people = [f"p{i}" for i in range(3)]
    spec = Spec()
    for x in people:
        spec.rules.append(Rule(("person", x), [], 0))
    pairs = [(x, y) for x in people for y in people if x != y]
    rng.shuffle(pairs)
    for x, y in pairs[: rng.randint(2, 4)]:
        spec.rules.append(Rule(("contact", x, y), [], 0))
    spec.pclauses.append(PClause([_p(rng)], [("sick", "X")], [(("person", "X"), True)], 0))
    spec.pclauses.append(PClause([_p(rng)], [("spreads", "X", "Y")], [(("contact", "X", "Y"), True)], 0))
    spec.rules.append(Rule(("inf", "X"), [(("sick", "X"), True)], 1))
    spec.rules.append(Rule(("inf", "Y"), [(("inf", "X"), True), (("contact", "X", "Y"), True),
                                          (("spreads", "X", "Y"), True)], 1))
    spec.pclauses.append(PClause(_ad_probs(rng, 2), [("recovered", "X"), ("dead", "X")],
                                 [(("inf", "X"), True)], 2))
    spec.rules.append(Rule(("well", "X"), [(("person", "X"), True), (("inf", "X"), False)], 2))
    spec.rules.append(Rule(("outbreak",), [(("inf", "X"), True), (("inf", "Y"), True), (("!=", "X", "Y"), True)], 2))
    spec.extra_text += "dead(_) :- fail.\nrecovered(_) :- fail.\n"
    return spec, people


def _rand_lit(rng, atoms):
    return (rng.choice(atoms), rng.random() < 0.75)


# --------------------------------------------------------------------------
# tests


class Harness(unittest.TestCase):
    def check(self, spec, target, evidence=(), do=None, cf=None, msg=""):
        w = World.from_text(spec.text())
        oracle = oracle_for(spec, do, cf)
        expected = oracle.prob(target, evidence, do, cf)
        q = render_question(target, evidence, do, cf)
        ctx = f"{msg}\nquestion: {q}\nprogram:\n{spec.text()}"
        if expected is None:
            with self.assertRaises(InconsistentEvidence, msg=ctx):
                w.ask(q, method="exact")
            return None
        got = w.ask(q, method="exact").estimate
        self.assertEqual(got.method, "exact", ctx)
        self.assertAlmostEqual(got.p, expected, delta=TOL, msg=ctx)
        return expected


class OracleSelfTest(unittest.TestCase):
    """The oracle reproduces textbook numbers, so disagreements implicate the engine."""

    def test_alarm(self):
        spec = Spec(
            rules=[],
            pclauses=[PClause([0.1], [("burglary",)]), PClause([0.2], [("earthquake",)]),
                      PClause([0.9], [("alarm",)], [(("burglary",), True)]),
                      PClause([0.3], [("alarm",)], [(("earthquake",), True)])],
        )
        o = Oracle(spec)
        pa = 1 - (1 - 0.1 * 0.9) * (1 - 0.2 * 0.3)
        p_b_and_a = 0.1 * (1 - 0.1 * (1 - 0.2 * 0.3))
        self.assertAlmostEqual(o.prob([(("alarm",), True)]), pa, delta=1e-12)
        self.assertAlmostEqual(o.prob([(("burglary",), True)], [(("alarm",), True)]), p_b_and_a / pa, delta=1e-12)

    def test_cycle_least_model(self):
        spec = Spec(rules=[Rule(("a",), [(("b",), True)]), Rule(("b",), [(("a",), True)])],
                    pclauses=[PClause([0.5], [("c",)])])
        self.assertEqual(Oracle(spec).prob([(("a",), True)]), 0.0)


class RandomPrograms(Harness):
    """Exact inference equals the oracle on hundreds of random programs."""

    def _queries(self, rng, atoms, interventions):
        out = []
        for _ in range(4):
            target = [_rand_lit(rng, atoms) for _ in range(rng.randint(1, 2))]
            ev = [_rand_lit(rng, atoms) for _ in range(rng.randint(0, 2))]
            do = cf = None
            r = rng.random() if interventions else 1.0
            if r < 0.3:
                do = {rng.choice(interventions): rng.random() < 0.5}
            elif r < 0.55:
                cf = {rng.choice(interventions): rng.random() < 0.5}
                if rng.random() < 0.3:
                    do = {rng.choice(interventions): rng.random() < 0.5}
                    if set(do) & set(cf):
                        do = None
            out.append((target, ev, do, cf))
        return out

    def test_propositional(self):
        rng = random.Random(1234)
        for i in range(150):
            spec, names = gen_propositional(rng)
            # do() on an annotated-disjunction head is covered by Causal.test_do_on_ad_head_*
            ad_heads = {h for pc in spec.pclauses if len(pc.heads) > 1 for h in pc.heads}
            levers = [a for a in names if a not in ad_heads]
            for target, ev, do, cf in self._queries(rng, names, levers):
                with self.subTest(program=i, q=render_question(target, ev, do, cf)):
                    self.check(spec, target, ev, do, cf, msg=f"propositional #{i}")

    def test_graphs(self):
        rng = random.Random(99)
        for i in range(60):
            spec, nodes, style = gen_graph(rng)
            paths = [("path", x, y) for x in nodes for y in nodes]
            cuts = [("cut_off", x, y) for x in nodes for y in nodes if x != y]
            edges = [h for pc in spec.pclauses for h in pc.heads if h[0] == "edge"]
            atoms = paths + cuts + [("alarm", y) for y in nodes]
            for target, ev, do, cf in self._queries(rng, atoms, edges + paths[:4]):
                with self.subTest(program=i, style=style, q=render_question(target, ev, do, cf)):
                    self.check(spec, target, ev, do, cf, msg=f"graph #{i} ({style})")

    def test_infection(self):
        rng = random.Random(7)
        for i in range(25):
            spec, people = gen_infection(rng)
            atoms = ([("inf", x) for x in people] + [("well", x) for x in people] + [("dead", x) for x in people]
                     + [("outbreak",)] + [("sick", x) for x in people])
            for target, ev, do, cf in self._queries(rng, atoms, [("sick", x) for x in people] + [("inf", "p0")]):
                with self.subTest(program=i, q=render_question(target, ev, do, cf)):
                    self.check(spec, target, ev, do, cf, msg=f"infection #{i}")

    def test_distributions_complete(self):
        """Non-ground queries list every possible answer with the right probability (left recursion too)."""
        rng = random.Random(4242)
        for i in range(40):
            spec, nodes, style = gen_graph(rng)
            w = World.from_text(spec.text())
            for pattern in [("path", "n0", "X"), ("path", "X", "n1"), ("cut_off", "n0", "Y")]:
                ev = [] if rng.random() < 0.5 else [_rand_lit(rng, [("path", x, y) for x in nodes for y in nodes])]
                expected = oracle_for(spec).distribution(pattern, ev)
                q = render_question([(pattern, True)], ev)
                with self.subTest(program=i, style=style, q=q):
                    try:
                        got = {_key(a): e.p for a, e in w.ask(q, method="exact").distribution}
                    except InconsistentEvidence:
                        self.assertIsNone(oracle_for(spec).prob([(("node", "n0"), True)], ev), q)
                        continue
                    want = {_key(render_atom(a)): p for a, p in expected.items()}
                    self.assertEqual(set(got), set(want), f"{q}\n{spec.text()}")
                    for a in want:
                        self.assertAlmostEqual(got[a], want[a], delta=TOL, msg=f"{a} in {q}\n{spec.text()}")

    def test_sampling_agrees(self):
        rng = random.Random(555)
        cases = []
        for _ in range(4):
            spec, names = gen_propositional(rng)
            cases.append((spec, [(rng.choice(names), True)], [_rand_lit(rng, names)]))
        for _ in range(3):
            spec, nodes, _ = gen_graph(rng)
            cases.append((spec, [(("path", nodes[0], nodes[-1]), True)], []))
        spec, people = gen_infection(rng)
        cases.append((spec, [(("outbreak",), True)], [(("inf", "p1"), True)]))
        for i, (spec, target, ev) in enumerate(cases):
            expected = oracle_for(spec).prob(target, ev)
            if expected is None:
                continue
            w = World.from_text(spec.text())
            est = engine_p(w, target, ev, method="sample", samples=20_000, seed=i)
            self.assertEqual(est.method, "sampling")
            se = math.sqrt(max(expected * (1 - expected), 1e-12) / max(est.accepted, 1))
            with self.subTest(case=i):
                self.assertLess(abs(est.p - expected), 5 * se + 1e-9,
                                f"{render_question(target, ev)} sample={est.p} exact={expected}\n{spec.text()}")


def _key(a) -> str:
    return (a if isinstance(a, str) else repr(a)).replace(" ", "")


# --------------------------------------------------------------------------
# hand-written causal checks


ALARM = """
0.1::burglary.  0.2::earthquake.
0.9::alarm :- burglary.  0.3::alarm :- earthquake.
0.7::calls :- alarm.
"""


def alarm_spec():
    return Spec(pclauses=[PClause([0.1], [("burglary",)]), PClause([0.2], [("earthquake",)]),
                          PClause([0.9], [("alarm",)], [(("burglary",), True)]),
                          PClause([0.3], [("alarm",)], [(("earthquake",), True)]),
                          PClause([0.7], [("calls",)], [(("alarm",), True)])])


class Causal(Harness):
    def test_burglary_given_alarm(self):
        w = World.from_text(ALARM)
        pa = 1 - 0.91 * 0.94
        self.assertAlmostEqual(w.p("burglary | alarm"), 0.1 * (1 - 0.1 * 0.94) / pa, delta=TOL)

    def test_world_docstring_example(self):
        import logicalmachine.world as world_module
        runner = doctest.DocTestRunner()
        for t in doctest.DocTestFinder().find(world_module.World, "World", globs={"World": World}):
            runner.run(t, out=lambda _s: None)
        self.assertEqual(runner.failures, 0, "World docstring example prints a wrong number")

    def test_do_differs_from_conditioning(self):
        spec = alarm_spec()
        self.check(spec, [(("burglary",), True)], [], {("alarm",): True})
        self.check(spec, [(("burglary",), True)], [(("alarm",), True)])
        self.check(spec, [(("calls",), True)], [], {("alarm",): False})
        self.check(spec, [(("calls",), True)], [(("burglary",), True)], {("alarm",): True})

    def test_counterfactuals(self):
        spec = alarm_spec()
        self.check(spec, [(("calls",), True)], [(("calls",), True)], cf={("burglary",): False})
        self.check(spec, [(("alarm",), True)], [(("alarm",), True), (("earthquake",), False)],
                   cf={("burglary",): False})
        self.check(spec, [(("calls",), True)], [(("calls",), False)], cf={("alarm",): True})
        self.check(spec, [(("alarm",), False)], [(("calls",), True)], cf={("earthquake",): True})

    def test_counterfactual_shares_noise(self):
        # firing squad: if A had not fired, the prisoner still dies because B fired
        text = "0.5::order.  0.5::nervous.\na :- order.  a :- nervous.\nb :- order.\ndead :- a.  dead :- b.\n"
        w = World.from_text(text)
        self.assertAlmostEqual(w.p("dead @ not a | dead"), 2 / 3, delta=TOL)
        self.assertAlmostEqual(w.p("dead @ not a | dead, not order"), 0.0, delta=TOL)

    def test_do_on_deterministic_fact(self):
        w = World.from_text("0.5::x.\nf.\nq :- f, x.\n")
        self.assertAlmostEqual(w.p("q | do(not f)"), 0.0, delta=TOL)
        self.assertAlmostEqual(w.p("q"), 0.5, delta=TOL)

    def test_do_reaches_through_meta_call(self):
        """do(not f(a)) must cut f(a) even when it is reached through maplist/call."""
        w = World.from_text("0.5::x.\nf(a).  f(b).\nallf :- maplist(f, [a, b]).\nq :- allf, x.\n")
        self.assertAlmostEqual(w.p("q"), 0.5, delta=TOL)
        self.assertAlmostEqual(w.p("q | do(not f(a))"), 0.0, delta=TOL)

    def test_do_on_ad_head_sets_the_choice(self):
        w = World.from_text("0.3::red; 0.5::green.\nlit :- red.  lit :- green.\n")
        self.assertAlmostEqual(w.p("lit | do(not red)"), 0.5, delta=TOL)
        self.assertAlmostEqual(w.p("green @ red | green"), 0.0, delta=TOL)
        self.assertAlmostEqual(w.p("green | do(red)"), 0.0, delta=TOL)

    def test_do_on_ad_head_keeps_siblings_other_causes(self):
        """do(red) fixes the colour choice, but green painted by another rule stays green."""
        text = "0.3::red; 0.5::green.\n0.4::paint.\ngreen :- paint.\n"
        spec = Spec(pclauses=[PClause([0.3, 0.5], [("red",), ("green",)]), PClause([0.4], [("paint",)])],
                    rules=[Rule(("green",), [(("paint",), True)])])
        self.assertAlmostEqual(Oracle(spec).prob([(("green",), True)], do={("red",): True}), 0.4, delta=TOL)
        self.check(spec, [(("green",), True)], do={("red",): True})

    def test_programmatic_api(self):
        w = World.from_text(ALARM)
        spec = alarm_spec()
        o = oracle_for(spec, cf={("burglary",): False})
        self.assertAlmostEqual(w.prob("calls", given=["calls"], cf={"burglary": False}),
                               o.prob([(("calls",), True)], [(("calls",), True)], cf={("burglary",): False}), delta=TOL)
        self.assertAlmostEqual(w.prob("calls", do={"alarm": False}), 0.0, delta=TOL)


class Semantics(Harness):
    def test_repeated_fact_is_independent(self):
        w = World.from_text("0.5::a.  0.5::a.")
        self.assertAlmostEqual(w.p("a"), 0.75, delta=TOL)

    def test_ad_same_head_twice(self):
        w = World.from_text("0.3::a; 0.3::a.")
        self.assertAlmostEqual(w.p("a"), 0.6, delta=TOL)

    def test_body_only_variable_grounds_separately(self):
        w = World.from_text("b(1). b(2).\n0.5::a :- b(X).\n")
        self.assertAlmostEqual(w.p("a"), 0.75, delta=TOL)

    def test_extreme_probabilities(self):
        w = World.from_text("1.0::a.  0.0::b.  1.0::c; 0.0::d.\n")
        self.assertEqual(w.p("a"), 1.0)
        self.assertEqual(w.p("b"), 0.0)
        self.assertEqual(w.p("c"), 1.0)
        self.assertEqual(w.p("d"), 0.0)

    def test_probability_expression(self):
        w = World.from_text("0.5*0.5::a.\nP::b(P) :- member(P, [0.2, 0.4]).\n")
        self.assertAlmostEqual(w.p("a"), 0.25, delta=TOL)
        self.assertAlmostEqual(w.p("b(0.4)"), 0.4, delta=TOL)

    def test_query_forms(self):
        w = World.from_text("0.5::a. 0.4::b.")
        self.assertAlmostEqual(w.p("(a ; b)"), 0.7, delta=TOL)
        self.assertAlmostEqual(w.p("(a, not b)"), 0.3, delta=TOL)
        self.assertAlmostEqual(w.p("not a | b"), 0.5, delta=TOL)
        self.assertAlmostEqual(w.p("P(a | a ; b)"), 0.5 / 0.7, delta=TOL)

    def test_problog_query_declarations(self):
        w = World.from_text("0.5::a. 0.4::b. c :- a. c :- b.\nquery(c).\nevidence(a, false).\n")
        [(atom_, est)] = w.queries()
        self.assertAlmostEqual(est.p, 0.4, delta=TOL)

    def test_grounder_cache_across_queries(self):
        """Asking in different orders over the same World gives the same numbers."""
        spec, _, _ = gen_graph(random.Random(3))
        qs = ["P(path(n0, n2))", "P(path(n0, X))", "P(path(n1, n0) | path(n0, n1))", "P(cut_off(n0, n2))"]
        w1 = World.from_text(spec.text())
        a = [_flat(w1.ask(q, method="exact")) for q in qs]
        w2 = World.from_text(spec.text())
        b = [_flat(w2.ask(q, method="exact")) for q in reversed(qs)][::-1]
        for x, y in zip(a, b):
            self.assertEqual(set(x), set(y))
            for k in x:
                self.assertAlmostEqual(x[k], y[k], delta=TOL)


def _flat(ans):
    if ans.distribution is not None:
        return {_key(a): e.p for a, e in ans.distribution}
    return {"p": ans.p}


class Recursion(Harness):
    def test_cyclic_reachability(self):
        text = """
0.6::edge(a, b). 0.7::edge(b, c). 0.5::edge(c, a). 0.4::edge(b, a). 0.3::edge(a, c).
path(X, Y) :- edge(X, Y).
path(X, Y) :- path(X, Z), edge(Z, Y).
"""
        spec = Spec(pclauses=[PClause([p], [("edge", x, y)]) for p, x, y in
                              [(0.6, "a", "b"), (0.7, "b", "c"), (0.5, "c", "a"), (0.4, "b", "a"), (0.3, "a", "c")]],
                    rules=[Rule(("path", "X", "Y"), [(("edge", "X", "Y"), True)]),
                           Rule(("path", "X", "Y"), [(("path", "X", "Z"), True), (("edge", "Z", "Y"), True)])])
        w = World.from_text(text)
        o = Oracle(spec)
        for x in "abc":
            for y in "abc":
                self.assertAlmostEqual(w.p(f"path({x}, {y})"), o.prob([(("path", x, y), True)]), delta=TOL)
        dist = {_key(a): e.p for a, e in w.ask("P(path(X, Y))", method="exact").distribution}
        self.assertEqual(len(dist), 9)

    def test_mutual_recursion(self):
        text = """
0.5::s(0). 0.4::link(0,1). 0.6::link(1,2). 0.7::link(2,0). 0.5::link(1,0).
even(X) :- s(X).
odd(Y) :- even(X), link(X, Y).
even(Y) :- odd(X), link(X, Y).
"""
        spec = Spec(pclauses=[PClause([0.5], [("s", "0")])] + [PClause([p], [("link", x, y)]) for p, x, y in
                                                                [(0.4, "0", "1"), (0.6, "1", "2"), (0.7, "2", "0"), (0.5, "1", "0")]],
                    rules=[Rule(("even", "X"), [(("s", "X"), True)]),
                           Rule(("odd", "Y"), [(("even", "X"), True), (("link", "X", "Y"), True)]),
                           Rule(("even", "Y"), [(("odd", "X"), True), (("link", "X", "Y"), True)])])
        w = World.from_text(text)
        o = Oracle(spec)
        for atom_ in ["even(0)", "even(1)", "even(2)", "odd(0)", "odd(1)", "odd(2)"]:
            name, arg = atom_[:-3], atom_[-2]
            self.assertAlmostEqual(w.p(atom_), o.prob([((name, arg), True)]), delta=TOL, msg=atom_)
        got = {_key(a): e.p for a, e in w.ask("P(odd(X))", method="exact").distribution}
        want = {_key(f"odd({a[1]})"): p for a, p in o.distribution(("odd", "X")).items()}
        self.assertEqual(set(got), set(want))

    def test_left_recursion_nonground_first_call(self):
        """The documented 'may be incomplete' case: first call to a left-recursive pred is non-ground."""
        text = """
0.5::e(a,b). 0.5::e(b,c). 0.5::e(c,d). 0.5::e(d,a). 0.5::e(b,d).
r(X, Y) :- e(X, Y).
r(X, Y) :- r(X, Z), e(Z, Y).
q(Y) :- r(a, Y).
both :- r(X, d), r(d, X).
"""
        spec = Spec(pclauses=[PClause([0.5], [("e", x, y)]) for x, y in
                              [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("b", "d")]],
                    rules=[Rule(("r", "X", "Y"), [(("e", "X", "Y"), True)]),
                           Rule(("r", "X", "Y"), [(("r", "X", "Z"), True), (("e", "Z", "Y"), True)]),
                           Rule(("q", "Y"), [(("r", "a", "Y"), True)]),
                           Rule(("both",), [(("r", "X", "d"), True), (("r", "d", "X"), True)])])
        o = Oracle(spec)
        w = World.from_text(text)
        got = {_key(a): e.p for a, e in w.ask("P(q(Y))", method="exact").distribution}
        want = {_key(f"q({a[1]})"): p for a, p in o.distribution(("q", "Y")).items()}
        self.assertEqual(set(got), set(want))
        for k in want:
            self.assertAlmostEqual(got[k], want[k], delta=TOL)
        self.assertAlmostEqual(w.p("both"), o.prob([(("both",), True)]), delta=TOL)
        self.assertAlmostEqual(w.p("r(c, b)"), o.prob([(("r", "c", "b"), True)]), delta=TOL)

    def test_deterministic_cycle_feeding_probabilistic_rule(self):
        """Reachability over certain edges with a cycle: the least model is finite, so this must not loop.

        Runs in a subprocess because the engine spends minutes before giving up.
        """
        program = (
            "edge(a, b). edge(b, a). edge(b, c).\n"
            "path(X, Y) :- edge(X, Y).\n"
            "path(X, Y) :- path(X, Z), edge(Z, Y).\n"
            "0.5::rain.\n"
            "wet :- rain, path(a, c).\n"
        )
        script = f"from logicalmachine import World\nprint(World.from_text({program!r}).p('wet'))\n"
        try:
            out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20,
                                 cwd=ROOT)
        except subprocess.TimeoutExpired:
            self.fail("P(wet) did not answer within 20s (deterministic left recursion over a cycle)")
        self.assertEqual(out.returncode, 0, out.stderr[-300:])
        self.assertAlmostEqual(float(out.stdout.strip()), 0.5, delta=TOL)

    def test_nonground_negation_inside_a_filling_table(self):
        """\\+ guard(Y, _) is grounded while r/1's table is still growing; it must see r(3) once r(3) appears."""
        text = """
s(1).
0.5::e(1,2). 0.5::e(1,3).
bad(3, 2).
r(X) :- s(X).
r(Y) :- r(X), e(X, Y), \\+ guard(Y, _).
guard(Y, Z) :- r(Z), bad(Z, Y).
"""
        w = World.from_text(text)
        self.assertAlmostEqual(w.p("r(2)"), 0.5 * 0.5, delta=TOL)

    def test_negation_of_nonground_recursive_goal(self):
        text = """
0.5::e(a,b). 0.5::e(b,c). 0.5::e(c,a).
r(X, Y) :- e(X, Y).
r(X, Y) :- r(X, Z), e(Z, Y).
isolated(X) :- member(X, [a, b, c]), \\+ r(X, _).
"""
        spec = Spec(pclauses=[PClause([0.5], [("e", x, y)]) for x, y in [("a", "b"), ("b", "c"), ("c", "a")]],
                    rules=[Rule(("r", "X", "Y"), [(("e", "X", "Y"), True)]),
                           Rule(("r", "X", "Y"), [(("r", "X", "Z"), True), (("e", "Z", "Y"), True)])])
        o = Oracle(spec)
        w = World.from_text(text)
        for x in "abc":
            p_iso = o.prob([(("r", x, y), False) for y in "abc"])
            self.assertAlmostEqual(w.p(f"isolated({x})"), p_iso, delta=TOL, msg=x)


class Errors(unittest.TestCase):
    def assertClean(self, exc_types, fn):
        try:
            fn()
        except exc_types as e:
            self.assertTrue(str(e), "error message must not be empty")
            return e
        except Exception as e:  # noqa: BLE001
            self.fail(f"leaked internal exception {type(e).__name__}: {e}")
        self.fail("expected an error")

    def test_nonground_probabilistic_clause(self):
        w = World.from_text("0.5::p(X).\nq :- p(_).\n")
        self.assertAlmostEqual(w.p("p(a)"), 0.5, delta=TOL)
        e = self.assertClean(PrologError, lambda: w.p("q"))
        self.assertIn("not ground", str(e))
        self.assertClean(PrologError, lambda: w.ask("P(p(X))"))

    def test_negation_through_recursion(self):
        w = World.from_text("0.5::a.\np :- a, \\+ q.\nq :- p.\n")
        e = self.assertClean(PrologError, lambda: w.p("p"))
        self.assertIn("negation", str(e))

    def test_deterministic_negation_loop(self):
        w = World.from_text("p :- \\+ q.\nq :- \\+ p.\n0.5::z.\nr :- z, p.\n")
        self.assertClean(PrologError, lambda: w.p("r"))

    def test_impossible_evidence(self):
        w = World.from_text("0.5::a.  b :- fail.\n")
        self.assertClean(InconsistentEvidence, lambda: w.p("a | b"))
        self.assertClean(InconsistentEvidence, lambda: w.p("a | a, not a"))
        self.assertClean(InconsistentEvidence, lambda: w.ask("P(a | b)", method="sample", samples=200, seed=1))

    def test_evidence_impossible_because_ad_sums_to_one(self):
        """With 0.95 + 0.05 = 1 there is no 'neither' world, so 'not c' is impossible evidence."""
        w = World.from_text("0.95::a; 0.05::b.\nc :- a.  c :- b.\n0.3::d.\n")
        self.assertClean(InconsistentEvidence, lambda: w.p("d | not c"))
        w3 = World.from_text("0.7::a; 0.2::b; 0.1::c.\n")
        self.assertClean(InconsistentEvidence, lambda: w3.p("a | not a, not b, not c"))

    def test_unknown_predicate(self):
        w = World.from_text("0.5::a.\n")
        self.assertClean(PrologError, lambda: w.p("nosuch"))
        w2 = World.from_text("0.5::a.\nb :- a, nosuch(1).\n")
        self.assertClean(PrologError, lambda: w2.p("b"))

    def test_ad_over_one(self):
        w = World.from_text("0.6::a; 0.6::b.\n")
        e = self.assertClean(PrologError, lambda: w.p("a"))
        self.assertIn("sum", str(e))
        self.assertClean(PrologError, lambda: World.from_text("1.5::a.\n").p("a"))
        self.assertClean(PrologError, lambda: World.from_text("-0.1::a.\n").p("a"))
        self.assertClean(PrologError, lambda: World.from_text("foo::a.\n").p("a"))

    def test_cut_findall_and_ite_over_probabilistic(self):
        w = World.from_text("0.5::a.\nb :- a, !.\nc :- findall(x, a, L), L = [_].\nd :- (a -> true ; fail).\n")
        for q in ("b", "c", "d"):
            self.assertClean(PrologError, lambda q=q: w.p(q))

    def test_solving_probabilistic_predicate(self):
        w = World.from_text("0.5::a.\n")
        self.assertClean(PrologError, lambda: w.ask("?- a."))

    def test_parse_errors(self):
        self.assertClean(ParseError, lambda: World.from_text("a :- .\n"))
        self.assertClean((ParseError, PrologError), lambda: World.from_text("0.5::a\n"))
        w = World.from_text("0.5::a.")
        self.assertClean(ParseError, lambda: w.p("P(a | b | c)"))
        self.assertClean(ParseError, lambda: w.p("P(a"))

    def test_intervention_must_be_ground(self):
        w = World.from_text("0.5::p(a).")
        self.assertClean(ParseError, lambda: w.p("p(a) | do(p(X))"))

    def test_infinite_deterministic_recursion_is_an_error(self):
        w = World.from_text("loop(X) :- loop(X).\n")
        start = time.time()
        self.assertClean(PrologError, lambda: list(w.solve("loop(1)")))
        self.assertLess(time.time() - start, 30)


class Sampling(unittest.TestCase):
    """Monte Carlo must estimate the same least-model probability as exact inference."""

    LEFT = """
0.5::e(a, b). 0.5::e(b, c). 0.5::e(a, c). 0.5::e(c, d).
r(X, Y) :- e(X, Y).
r(X, Y) :- r(X, Z), e(Z, Y).
"""

    def _agree(self, text, q, samples=20_000):
        w = World.from_text(text)
        exact = w.ask(q, method="exact").p
        est = w.ask(q, method="sample", samples=samples, seed=11).estimate
        se = math.sqrt(max(exact * (1 - exact), 1e-12) / est.accepted)
        self.assertLess(abs(est.p - exact), 5 * se + 1e-9, f"{q}: sampled {est.p}, exact {exact}")

    def test_left_recursion_ground_query(self):
        self._agree(self.LEFT, "P(r(a, d))")

    def test_left_recursion_distribution(self):
        w = World.from_text(self.LEFT)
        exact = {_key(a): e.p for a, e in w.ask("P(r(a, X))", method="exact").distribution}
        sampled = {_key(a): e.p for a, e in w.ask("P(r(a, X))", method="sample", samples=20_000, seed=3).distribution}
        for k, p in exact.items():
            self.assertLess(abs(sampled.get(k, 0.0) - p), 0.02, f"{k}: sampled {sampled.get(k)}, exact {p}")

    def test_nonground_conjunction_over_recursive_pred(self):
        text = """
0.5::sick(a). 0.5::sick(b). 0.5::sick(c).
contact(a, b). contact(b, c). contact(c, a).
0.6::spreads(X, Y) :- contact(X, Y).
inf(X) :- sick(X).
inf(Y) :- inf(X), contact(X, Y), spreads(X, Y).
outbreak :- inf(X), inf(Y), X \\= Y.
"""
        self._agree(text, "P(outbreak)")
        self._agree(text, "P(outbreak | inf(b))")

    def test_fallback_when_bdd_too_big(self):
        n = 5
        lines = []
        for i in range(n):
            for j in range(n):
                if i + 1 < n:
                    lines.append(f"0.5::e(c({i},{j}), c({i + 1},{j})).")
                if j + 1 < n:
                    lines.append(f"0.5::e(c({i},{j}), c({i},{j + 1})).")
        lines += ["r(X, Y) :- e(X, Y).", "r(X, Y) :- r(X, Z), e(Z, Y)."]
        text = "\n".join(lines)
        q = f"P(r(c(0,0), c({n - 1},{n - 1})))"
        exact = World.from_text(text).ask(q, method="exact").p
        small = World.from_text(text, max_bdd_nodes=300)
        est = small.ask(q, samples=4000, seed=5).estimate
        self.assertEqual(est.method, "sampling")
        self.assertLess(abs(est.p - exact), 0.04, f"fallback sampled {est.p}, exact {exact}")


class Performance(unittest.TestCase):
    def test_chain_of_200(self):
        lines = [f"0.9::e({i}, {i + 1})." for i in range(200)]
        lines += ["r(X, Y) :- e(X, Y).", "r(X, Y) :- e(X, Z), r(Z, Y)."]
        w = World.from_text("\n".join(lines))
        t = time.time()
        p = w.p("r(0, 200)")
        elapsed = time.time() - t
        self.assertAlmostEqual(p, 0.9 ** 200, delta=1e-12)
        self.assertLess(elapsed, 10, f"chain took {elapsed:.1f}s")

    def test_grid_of_about_200(self):
        n = 10
        lines = []
        for i in range(n):
            for j in range(n):
                if i + 1 < n:
                    lines.append(f"0.5::e(c({i},{j}), c({i + 1},{j})).")
                if j + 1 < n:
                    lines.append(f"0.5::e(c({i},{j}), c({i},{j + 1})).")
        lines += ["r(X, Y) :- e(X, Y).", "r(X, Y) :- r(X, Z), e(Z, Y)."]
        self.assertEqual(len(lines) - 2, 180)
        w = World.from_text("\n".join(lines), max_bdd_nodes=200_000)
        t = time.time()
        ans = w.ask(f"P(r(c(0,0), c({n - 1},{n - 1})))", samples=2000, seed=1)
        elapsed = time.time() - t
        self.assertLess(elapsed, 60, f"grid took {elapsed:.1f}s via {ans.estimate.method}")
        self.assertTrue(0.0 < ans.p < 1.0)


if __name__ == "__main__":
    unittest.main()
