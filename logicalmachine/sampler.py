from __future__ import annotations

import math
import random
import time
from typing import Iterator

from .builtins import inst_error, type_error
from .engine import RANDOM_BUILTINS, Cut, Grounder, _strip_carets, add_args
from .terms import Struct, Var, is_ground, rename, resolve, unify, variant_key, walk


class _Frame:
    __slots__ = ("dirty",)

    def __init__(self):
        self.dirty = False


class _Table:
    __slots__ = ("answers", "complete", "hit")

    def __init__(self):
        self.answers: dict = {}
        self.complete = False
        self.hit = False


class WorldRun:
    def __init__(self, grounder: Grounder, picks: dict, rng: random.Random):
        self.g = grounder
        self.engine = grounder.engine
        self.choices = grounder.choices
        self.picks = picks
        self.rng = rng
        self.true: set = set()
        self.false: set = set()
        self.tables: dict = {}
        self.frames: list[_Frame] = []
        self.frame_index: dict = {}

    def pick(self, key) -> int | None:
        if key in self.picks:
            return self.picks[key]
        probs = self.choices[key].probs
        r = self.rng.random()
        acc = 0.0
        choice = None
        for i, p in enumerate(probs):
            acc += p
            if r < acc:
                choice = i
                break
        self.picks[key] = choice
        return choice

    def holds(self, goal) -> bool:
        for _ in self.solve(goal, {}):
            return True
        return False

    def solve(self, goal, s: dict) -> Iterator[dict]:
        goal = _strip_carets(walk(goal, s))
        if isinstance(goal, Var):
            raise inst_error("goal")
        if not isinstance(goal, Struct):
            raise type_error("callable", goal)
        name, args = goal.name, goal.args
        key = (name, len(args))
        if key == ("true", 0):
            yield s
            return
        if key == (",", 2):
            for s1 in self.solve(args[0], s):
                yield from self.solve(args[1], s1)
            return
        if key == (";", 2):
            lhs = walk(args[0], s)
            if isinstance(lhs, Struct) and lhs.name in ("->", "*->") and len(lhs.args) == 2:
                for s1 in self.engine.solve(lhs.args[0], s, 0, Cut()):
                    yield from self.solve(lhs.args[1], s1)
                    return
                yield from self.solve(args[1], s)
                return
            yield from self.solve(args[0], s)
            yield from self.solve(args[1], s)
            return
        if key == ("->", 2):
            for s1 in self.engine.solve(args[0], s, 0, Cut()):
                yield from self.solve(args[1], s1)
                return
            return
        if key in (("\\+", 1), ("not", 1)):
            inner = resolve(args[0], s)
            if self.g.is_det(inner) and not self.g.reaches_recursion_tabled(inner):
                for _ in self.engine.solve(inner, {}, 0, Cut()):
                    return
                yield s
                return
            for _ in self.solve(inner, {}):
                return
            yield s
            return
        if name == "call" and args:
            g = walk(args[0], s)
            if len(args) > 1:
                g = add_args(g, args[1:])
            yield from self.solve(g, s)
            return
        if key in RANDOM_BUILTINS:
            ck, values = self.g.select_group(goal, s)
            i = self.pick(ck)
            if i is not None:
                s1 = unify(args[-1], values[i], s)
                if s1 is not None:
                    yield s1
            return
        if key not in self.g.prob_preds and key not in self.g.recursion_tabled:
            yield from self.engine.solve(goal, s, 0, Cut())
            return
        g = resolve(goal, s)
        if is_ground(g):
            if self._ground_true(g):
                yield s
            return
        for inst in self._table(g):
            s1 = unify(g, inst, s)
            if s1 is not None:
                yield s1

    def _hit(self, key):
        for f in self.frames[self.frame_index[key] + 1:]:
            f.dirty = True

    def _push(self, key) -> _Frame:
        f = _Frame()
        self.frame_index[key] = len(self.frames)
        self.frames.append(f)
        return f

    def _pop(self, key):
        self.frames.pop()
        del self.frame_index[key]

    def _ground_true(self, g: Struct) -> bool:
        if g in self.true:
            return True
        if g in self.false:
            return False
        if g in self.g.interventions:
            return self.g.interventions[g]
        if g in self.frame_index:
            self._hit(g)
            return False
        frame = self._push(g)
        found = False
        try:
            for _ in self._instances(g):
                found = True
                break
        finally:
            self._pop(g)
        if found:
            self.true.add(g)
        elif not frame.dirty:
            self.false.add(g)
        return found

    def _table(self, g: Struct) -> list:
        k = ("$variant", variant_key(g))
        t = self.tables.get(k)
        if t is not None:
            if t.complete:
                return list(t.answers)
            if k in self.frame_index:
                t.hit = True
                self._hit(k)
                return list(t.answers)
        t = self.tables[k] = _Table()
        frame = self._push(k)
        try:
            while True:
                t.hit = False
                before = len(t.answers)
                for inst in self._instances(rename(g, {})):
                    t.answers.setdefault(inst, None)
                if not (t.hit and len(t.answers) > before):
                    break
        finally:
            self._pop(k)
        if frame.dirty:
            del self.tables[k]
        else:
            t.complete = True
        return list(t.answers)

    def _instances(self, goal: Struct) -> Iterator[Struct]:
        interventions = self.g.interventions
        for e in self.g.kb.preds.get(goal.key, ()):
            m: dict = {}
            if e.kind == "rule":
                head = rename(e.rule.head, m)
                s = unify(head, goal, {})
                if s is None:
                    continue
                for s1 in self.solve(rename(e.rule.body, m), s):
                    inst = resolve(goal, s1)
                    if inst not in interventions:
                        yield inst
            else:
                pc = e.prob
                head = rename(pc.heads[e.index][1], m)
                s = unify(head, goal, {})
                if s is None:
                    continue
                for s1 in self.solve(rename(pc.body, m), s):
                    inst = resolve(goal, s1)
                    if inst in interventions or self.g.choice_blocked(pc, e.index, m, s1):
                        continue
                    if self.pick(self.g._choice(pc, m, s1)) == e.index:
                        yield inst
        if not is_ground(goal):
            for a, val in interventions.items():
                if val and unify(a, goal, {}) is not None:
                    yield a


def estimate(make_world, target, evidence, samples: int | None, seed, time_budget: float = 10.0,
             target_stderr: float = 0.004, min_samples: int = 2000):
    rng = random.Random(seed)
    hits = accepted = n = 0
    start = time.perf_counter()
    while True:
        if samples is not None:
            if n >= samples:
                break
        else:
            if n >= min_samples and accepted > 30:
                p = hits / accepted
                if math.sqrt(max(p * (1 - p), 1e-4) / accepted) < target_stderr:
                    break
            if n >= 1_000_000 or (n >= 100 and time.perf_counter() - start > time_budget):
                break
        n += 1
        picks: dict = {}
        qrun, erun = make_world(picks, rng)
        if not all(erun.holds(g) == val for g, val in evidence):
            continue
        accepted += 1
        hits += qrun.holds(target)
    return hits, accepted, n
