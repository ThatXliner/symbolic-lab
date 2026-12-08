from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from typing import Iterator, Literal

from .bdd import BudgetExceeded
from .builtins import (
    BUILTINS,
    CONTROL,
    PRELUDE,
    PrologError,
    evaluate,
    inst_error,
    type_error,
)
from .parser import parse_program
from .pedigree import HeadSpec, finish_counts
from .pedigree import TAGS, is_wrapper
from .pedigree import read as read_spec
from .terms import (
    NIL,
    TRUE,
    Struct,
    Var,
    fmt,
    is_ground,
    list_items,
    make_list,
    rename,
    resolve,
    term_vars,
    unify,
    variant_key,
    walk,
)


class GroundingError(PrologError):
    pass


class ExistenceError(PrologError):
    pass


@dataclass
class Rule:
    head: Struct
    body: object
    source: str = ""
    line: int = 0


@dataclass
class ProbClause:
    id: int
    heads: list[tuple[object, Struct]]
    body: object
    vars: list[Var]
    source: str = ""
    line: int = 0
    specs: list[HeadSpec] = field(default_factory=list)

    def text(self) -> str:
        hs = "; ".join(f"{fmt(p)}::{fmt(h)}" for p, h in self.heads)
        return hs if self.body == TRUE else f"{hs} :- {fmt(self.body)}"


@dataclass
class Entry:
    kind: Literal["rule", "prob"]
    rule: Rule | None = None
    prob: ProbClause | None = None
    index: int = 0


class Cut:
    __slots__ = ("cut",)

    def __init__(self):
        self.cut = False


def _goal_key(t) -> tuple[str, int] | None:
    if isinstance(t, Struct):
        return (t.name, len(t.args))
    return None


class KnowledgeBase:
    def __init__(self):
        self.preds: dict[tuple[str, int], list[Entry]] = {}
        self.prob_clauses: list[ProbClause] = []
        self.params: dict[tuple[int, int], float] = {}
        self.directives: list[tuple[object, str, int]] = []
        self.library: set[tuple[str, int]] = set()
        self._user_defined: set[tuple[str, int]] = set()
        self._prob_cache: dict[frozenset, set] = {}
        self.tabled: set[tuple[str, int]] = set()
        self._recursive: set | None = None
        self.default_tag = "guessed"
        self.consult_text(PRELUDE, "<prelude>", library=True)

    def consult_text(self, text: str, source: str = "<text>", library: bool = False):
        header = re.search(r"^%%\s*numbers\s*:\s*(\w+)", text, re.M)
        if header:
            if header.group(1) not in TAGS:
                raise PrologError(f"{source}: %% numbers: must be one of {', '.join(TAGS)}, got {header.group(1)}")
            self.default_tag = header.group(1)
        for term, _vars, line in parse_program(text, source):
            self.add_clause(term, source, line, library)
        self._prob_cache.clear()
        self._recursive = None

    def add_clause(self, term, source: str = "", line: int = 0, library: bool = False):
        if isinstance(term, Struct) and term.name == ":-" and len(term.args) == 1:
            self.directives.append((term.args[0], source, line))
            return
        if isinstance(term, Struct) and term.name == "?-" and len(term.args) == 1:
            self.directives.append((term.args[0], source, line))
            return
        head, body = term, TRUE
        if isinstance(term, Struct) and term.name == ":-" and len(term.args) == 2:
            head, body = term.args
        if isinstance(term, Struct) and term.name == "-->":
            raise PrologError(f"{source}:{line}: DCG rules (-->) are not supported")
        heads = _disjuncts(head)
        if any(_is_annotated(h) for h in heads):
            if not all(_is_annotated(h) for h in heads):
                raise PrologError(f"{source}:{line}: every head of an annotated disjunction needs a probability")
            pairs = []
            for h in heads:
                p, a = h.args
                if not isinstance(a, Struct):
                    raise PrologError(f"{source}:{line}: probabilistic head must be an atom, got {fmt(a)}")
                pairs.append((p, a))
            where = f"{source}:{line}"
            specs = finish_counts([read_spec(p, self.default_tag, where) for p, _ in pairs], where)
            pairs = [(spec.point if is_wrapper(p) else p, a) for (p, a), spec in zip(pairs, specs)]
            pc = ProbClause(len(self.prob_clauses), pairs, body, term_vars(term), source, line, specs)
            self.prob_clauses.append(pc)
            for i, (p, _) in enumerate(pairs):
                if is_tunable(p):
                    init = p.args[0]
                    self.params[(pc.id, i)] = float(init) if isinstance(init, (int, float)) else 1.0 / (len(pairs) + 1)
            for i, (_, a) in enumerate(pairs):
                self._add_entry(a.key, Entry("prob", prob=pc, index=i), library)
            return
        if isinstance(head, Var):
            raise PrologError(f"{source}:{line}: clause head is a variable")
        if not isinstance(head, Struct):
            raise PrologError(f"{source}:{line}: clause head must be callable, got {fmt(head)}")
        if head.key in CONTROL or head.key in BUILTINS:
            raise PrologError(f"{source}:{line}: cannot redefine built-in {head.name}/{head.arity}")
        self._add_entry(head.key, Entry("rule", rule=Rule(head, body, source, line)), library)

    def _add_entry(self, key, entry: Entry, library: bool):
        if library:
            self.library.add(key)
        elif key in self.library and key not in self._user_defined:
            self.preds[key] = []
            self.library.discard(key)
        if not library:
            self._user_defined.add(key)
        self.preds.setdefault(key, []).append(entry)

    def facts(self, name: str, arity: int) -> list[Struct]:
        return [e.rule.head for e in self.preds.get((name, arity), []) if e.kind == "rule" and e.rule.body == TRUE]

    def probabilistic_preds(self, extra: frozenset = frozenset()) -> set[tuple[str, int]]:
        cached = self._prob_cache.get(extra)
        if cached is not None:
            return cached
        callers: dict[tuple, set] = {}
        prob = set(extra) | set(RANDOM_BUILTINS)
        for key, entries in self.preds.items():
            for e in entries:
                if e.kind == "prob":
                    prob.add(key)
                body = e.rule.body if e.kind == "rule" else e.prob.body
                for callee in _called_keys(body):
                    if callee == _DYNAMIC:
                        if extra:
                            prob.add(key)
                        continue
                    callers.setdefault(callee, set()).add(key)
        todo = list(prob)
        while todo:
            k = todo.pop()
            for c in callers.get(k, ()):
                if c not in prob:
                    prob.add(c)
                    todo.append(c)
        self._prob_cache[extra] = prob
        return prob

    def recursive_preds(self) -> set[tuple[str, int]]:
        if self._recursive is None:
            calls: dict[tuple, set] = {}
            for key, entries in self.preds.items():
                if key in self.library:
                    continue
                for e in entries:
                    body = e.rule.body if e.kind == "rule" else e.prob.body
                    calls.setdefault(key, set()).update(k for k in _called_keys(body) if k in self.preds)
            rec = set()
            for start in calls:
                seen, todo = set(), list(calls[start])
                while todo:
                    k = todo.pop()
                    if k == start:
                        rec.add(start)
                        break
                    if k not in seen:
                        seen.add(k)
                        todo.extend(calls.get(k, ()))
            self._recursive = rec
        return self._recursive


RANDOM_BUILTINS = {("select_uniform", 3), ("select_weighted", 4)}


def is_tunable(p) -> bool:
    return isinstance(p, Struct) and p.name == "t" and len(p.args) == 1


def _disjuncts(t):
    if isinstance(t, Struct) and t.name == ";" and len(t.args) == 2:
        return _disjuncts(t.args[0]) + _disjuncts(t.args[1])
    return [t]


def _is_annotated(t) -> bool:
    return isinstance(t, Struct) and t.name == "::" and len(t.args) == 2


_META_ARGS = {
    ("findall", 3): (1,), ("findall", 4): (1,), ("forall", 2): (0, 1),
    ("aggregate_all", 3): (1,), ("bagof", 3): (1,), ("setof", 3): (1,),
    ("once", 1): (0,), ("ignore", 1): (0,), ("call", 1): (0,),
    ("\\+", 1): (0,), ("not", 1): (0,), (",", 2): (0, 1), (";", 2): (0, 1),
    ("->", 2): (0, 1), ("*->", 2): (0, 1), ("catch", 3): (0, 2),
}


_DYNAMIC = ("$dynamic call", 0)


def _called_keys(body) -> Iterator[tuple[str, int]]:
    body = _strip_carets(body)
    if isinstance(body, Var):
        yield _DYNAMIC
        return
    if not isinstance(body, Struct):
        return
    k = body.key
    if k in _META_ARGS:
        for i in _META_ARGS[k]:
            yield from _called_keys(body.args[i])
        return
    if body.name == "call" and len(body.args) > 1:
        g = body.args[0]
        if isinstance(g, Struct):
            yield (g.name, len(g.args) + len(body.args) - 1)
        else:
            yield _DYNAMIC
        return
    if k in BUILTINS:
        return
    yield k


def _strip_carets(t):
    while isinstance(t, Struct) and t.name == "^" and len(t.args) == 2:
        t = t.args[1]
    return t


def add_args(goal, extra: tuple):
    goal_t = goal
    if isinstance(goal_t, Struct):
        return Struct(goal_t.name, goal_t.args + extra)
    raise type_error("callable", goal_t)


class Engine:
    def __init__(self, kb: KnowledgeBase, output=None, max_depth: int = 40_000):
        self.kb = kb
        self.memo: dict = {}
        self._tabling: dict = {}
        self._frames: list = []
        self.max_depth = max_depth
        self._output = output

    def out(self, text: str):
        if self._output is not None:
            self._output(text)
        else:
            sys.stdout.write(text)

    def solve(self, goal, s: dict | None = None, depth: int = 0, cut: Cut | None = None) -> Iterator[dict]:
        if s is None:
            s = {}
        if cut is None:
            cut = Cut()
        goal = walk(goal, s)
        if isinstance(goal, Var):
            raise inst_error("goal")
        if not isinstance(goal, Struct):
            raise type_error("callable", goal)
        if depth > self.max_depth:
            raise PrologError(
                f"depth limit ({self.max_depth:,}) exceeded; is there an infinite recursion? "
                "A predicate that recurses through a cycle needs a ':- table name/arity.' declaration"
            )
        name, args = goal.name, goal.args
        n = len(args)
        key = (name, n)

        if key == (",", 2):
            for s1 in self.solve(args[0], s, depth + 1, cut):
                yield from self.solve(args[1], s1, depth + 1, cut)
                if cut.cut:
                    return
            return
        if key == ("!", 0):
            yield s
            cut.cut = True
            return
        if key == (";", 2):
            lhs = walk(args[0], s)
            if isinstance(lhs, Struct) and lhs.name == "->" and len(lhs.args) == 2:
                for s1 in self.solve(lhs.args[0], s, depth + 1, Cut()):
                    yield from self.solve(lhs.args[1], s1, depth + 1, cut)
                    return
                yield from self.solve(args[1], s, depth + 1, cut)
                return
            if isinstance(lhs, Struct) and lhs.name == "*->" and len(lhs.args) == 2:
                found = False
                for s1 in self.solve(lhs.args[0], s, depth + 1, Cut()):
                    found = True
                    yield from self.solve(lhs.args[1], s1, depth + 1, cut)
                if not found:
                    yield from self.solve(args[1], s, depth + 1, cut)
                return
            yield from self.solve(args[0], s, depth + 1, cut)
            if cut.cut:
                return
            yield from self.solve(args[1], s, depth + 1, cut)
            return
        if key == ("->", 2):
            for s1 in self.solve(args[0], s, depth + 1, Cut()):
                yield from self.solve(args[1], s1, depth + 1, cut)
                return
            return
        if key == ("*->", 2):
            for s1 in self.solve(args[0], s, depth + 1, Cut()):
                yield from self.solve(args[1], s1, depth + 1, cut)
            return
        if key in (("\\+", 1), ("not", 1)):
            for _ in self.solve(args[0], s, depth + 1, Cut()):
                return
            yield s
            return
        if name == "call" and n >= 1:
            g = walk(args[0], s)
            if n > 1:
                g = add_args(g, args[1:])
            yield from self.solve(g, s, depth + 1, Cut())
            return
        if key == ("once", 1):
            for s1 in self.solve(args[0], s, depth + 1, Cut()):
                yield s1
                return
            return
        if key == ("ignore", 1):
            for s1 in self.solve(args[0], s, depth + 1, Cut()):
                yield s1
                return
            yield s
            return
        if key in (("findall", 3), ("findall", 4)):
            results = [resolve(args[0], s1) for s1 in self.solve(args[1], s, depth + 1, Cut())]
            tail = args[3] if n == 4 else NIL
            r = unify(args[2], make_list(results, tail), s)
            if r is not None:
                yield r
            return
        if key in (("bagof", 3), ("setof", 3)):
            yield from self._bagof(name, args, s, depth)
            return
        if key == ("catch", 3):
            yield from self._catch(args, s, depth)
            return
        if key == ("forall", 2):
            for s1 in self.solve(args[0], s, depth + 1, Cut()):
                if not any(True for _ in self.solve(args[1], s1, depth + 1, Cut())):
                    return
            yield s
            return
        if key == ("aggregate_all", 3):
            yield from self._aggregate_all(args, s, depth)
            return

        bi = BUILTINS.get(key)
        if bi is not None:
            yield from bi(self, args, s)
            return

        entries = self.kb.preds.get(key)
        if entries is None:
            raise ExistenceError(f"unknown procedure {name}/{n}")
        if key in self.kb.tabled:
            yield from self._tabled(goal, s, depth)
            return
        yield from self._clauses(goal, entries, s, depth)

    def _tabled(self, goal: Struct, s: dict, depth: int) -> Iterator[dict]:
        g = resolve(goal, s)
        k = variant_key(g)
        answers = self.memo.get(k)
        if answers is None:
            table = self._tabling.get(k)
            if table is not None:
                table.hit = True
                for f in self._frames[table.frame + 1:]:
                    f.dirty = True
                answers = list(table.answers.values())
            else:
                answers = self._fill_table(g, k, depth)
        for a in answers:
            s1 = unify(goal, rename(a, {}), s)
            if s1 is not None:
                yield s1

    def _fill_table(self, g: Struct, k, depth: int) -> list:
        table = _Table(in_progress=True, frame=len(self._frames))
        frame = _Frame()
        self._frames.append(frame)
        self._tabling[k] = table
        try:
            while True:
                table.hit = False
                before = len(table.answers)
                for s1 in self._clauses(g, self.kb.preds[g.key], {}, depth):
                    a = resolve(g, s1)
                    table.answers.setdefault(variant_key(a), a)
                if not (table.hit and len(table.answers) > before):
                    break
        finally:
            self._frames.pop()
            del self._tabling[k]
        answers = list(table.answers.values())
        if not frame.dirty:
            self.memo[k] = answers
        return answers

    def _clauses(self, goal: Struct, entries: list, s: dict, depth: int) -> Iterator[dict]:
        name, n = goal.name, len(goal.args)
        call_cut = Cut()
        for e in entries:
            if e.kind != "rule":
                raise PrologError(
                    f"{name}/{n} is probabilistic; ask for its probability with P({fmt(goal, s)}) instead of solving it"
                )
            m: dict = {}
            head = rename(e.rule.head, m)
            s1 = unify(head, goal, s)
            if s1 is None:
                continue
            body = e.rule.body
            if body == TRUE:
                yield s1
            else:
                yield from self.solve(rename(body, m), s1, depth + 1, call_cut)
            if call_cut.cut:
                return

    def _catch(self, args, s, depth):
        goal, catcher, recovery = args
        gen = self.solve(goal, s, depth + 1, Cut())
        while True:
            try:
                s1 = next(gen)
            except StopIteration:
                return
            except PrologError as e:
                r = unify(catcher, rename(e.ball(), {}), s)
                if r is None:
                    raise
                yield from self.solve(recovery, r, depth + 1, Cut())
                return
            yield s1

    def _bagof(self, name, args, s, depth):
        template, goal, out = args
        goal = walk(goal, s)
        free_excl = set()
        while isinstance(goal, Struct) and goal.name == "^" and len(goal.args) == 2:
            for v in term_vars(goal.args[0], s):
                free_excl.add(v)
            goal = walk(goal.args[1], s)
        tv = set(term_vars(template, s))
        witness = [v for v in term_vars(goal, s) if v not in tv and v not in free_excl]
        groups: dict = {}
        order = []
        wt = make_list(witness)
        for s1 in self.solve(goal, s, depth + 1, Cut()):
            w = resolve(wt, s1)
            k = variant_key(w)
            if k not in groups:
                groups[k] = (w, [])
                order.append(k)
            groups[k][1].append(resolve(template, s1))
        for k in order:
            w, items = groups[k]
            if name == "setof":
                from .builtins import _Key, compare_terms
                srt = sorted(items, key=lambda t: _Key(t, {}))
                items = []
                for x in srt:
                    if not items or compare_terms(items[-1], x, {}) != 0:
                        items.append(x)
            r = unify(wt, w, s)
            r = unify(out, make_list(items), r) if r is not None else None
            if r is not None:
                yield r

    def _aggregate_all(self, args, s, depth):
        spec, goal, out = args
        spec = walk(spec, s)
        if isinstance(spec, Struct) and spec.name == "count" and not spec.args:
            n = sum(1 for _ in self.solve(goal, s, depth + 1, Cut()))
            r = unify(out, n, s)
        elif isinstance(spec, Struct) and len(spec.args) == 1 and spec.name in ("count", "sum", "max", "min", "bag", "set"):
            vals = [resolve(spec.args[0], s1) for s1 in self.solve(goal, s, depth + 1, Cut())]
            if spec.name == "count":
                r = unify(out, len(vals), s)
            elif spec.name == "sum":
                r = unify(out, sum(evaluate(v, {}) for v in vals), s)
            elif spec.name in ("max", "min"):
                if not vals:
                    return
                nums = [evaluate(v, {}) for v in vals]
                r = unify(out, max(nums) if spec.name == "max" else min(nums), s)
            elif spec.name == "bag":
                r = unify(out, make_list(vals), s)
            else:
                from .builtins import _Key, compare_terms
                srt = sorted(vals, key=lambda t: _Key(t, {}))
                uniq = []
                for x in srt:
                    if not uniq or compare_terms(uniq[-1], x, {}) != 0:
                        uniq.append(x)
                r = unify(out, make_list(uniq), s)
        else:
            raise PrologError(f"aggregate_all/3: unsupported spec {fmt(spec, s)}")
        if r is not None:
            yield r

    def run_directives(self, start: int = 0):
        for goal, source, line in self.kb.directives[start:]:
            if isinstance(goal, Struct) and goal.key in (("query", 1), ("evidence", 1), ("evidence", 2), ("describe", 2)):
                continue
            try:
                for _ in self.solve(goal):
                    break
            except PrologError as e:
                self.out(f"warning: {source}:{line}: directive {fmt(goal)} raised: {e}\n")


Lit = tuple


@dataclass
class ChoiceGroup:
    key: tuple
    clause: ProbClause
    probs: list[float]
    heads: list[Struct]

    def label(self, i: int) -> str:
        return fmt(self.heads[i])

    def body(self):
        if self.clause.id < 0:
            return self.clause.body
        return resolve(self.clause.body, dict(zip(self.clause.vars, self.key[1])))

    def describe(self) -> str:
        if len(self.heads) == 1:
            return f"{_pfmt(self.probs[0])}::{fmt(self.heads[0])}"
        return "; ".join(f"{_pfmt(p)}::{fmt(h)}" for p, h in zip(self.probs, self.heads))


def _pfmt(p: float) -> str:
    return f"{p:.6g}"


@dataclass
class GroundProgram:
    rules: dict[Struct, dict[tuple, None]] = field(default_factory=dict)


@dataclass
class _Table:
    answers: dict = field(default_factory=dict)
    complete: bool = False
    in_progress: bool = False
    hit: bool = False
    frame: int = -1


class _Frame:
    __slots__ = ("dirty",)

    def __init__(self):
        self.dirty = False


class Grounder:
    def __init__(self, kb: KnowledgeBase, engine: Engine, choices: dict, interventions: dict | None = None):
        self.kb = kb
        self.engine = engine
        self.choices = choices
        self.interventions: dict[Struct, bool] = dict(interventions or {})
        for a in self.interventions:
            if not is_ground(a):
                raise GroundingError(f"intervention do({fmt(a)}) must be ground")
        self.prob_preds = kb.probabilistic_preds(frozenset(a.key for a in self.interventions))
        self.recursion_tabled = kb.recursive_preds() - self.prob_preds - kb.tabled
        self.program = GroundProgram()
        self.done: set = set()
        self.in_progress: set = set()
        self.tables: dict = {}
        self.frames: list[_Frame] = []
        self.deadline: float | None = None
        self._ticks = 0
        self._select_cache: dict = {}

    def choice_blocked(self, pc: ProbClause, index: int, m: dict, s: dict) -> bool:
        if len(pc.heads) < 2 or not self.interventions:
            return False
        for j, (_, h) in enumerate(pc.heads):
            if j != index and self.interventions.get(resolve(rename(h, m), s)) is True:
                return True
        return False

    def ground_goal(self, goal) -> Struct:
        goal = _strip_carets(goal)
        if (isinstance(goal, Struct) and is_ground(goal) and goal.key not in CONTROL
                and (goal.key in self.prob_preds or goal.key in self.recursion_tabled)):
            for _ in self.call_prob(goal, {}):
                break
            self.program.rules.setdefault(goal, {})
            return goal
        return self._aux_atom(goal, "$goal")

    def answers(self, goal) -> list[Struct]:
        seen = {}
        for s, _ in self.psolve(goal, {}):
            inst = resolve(goal, s)
            if not is_ground(inst):
                raise GroundingError(f"answer {fmt(inst)} is not ground")
            seen.setdefault(inst, None)
        return list(seen)

    def is_det(self, goal) -> bool:
        goal = _strip_carets(goal)
        if isinstance(goal, Var):
            return False
        if not isinstance(goal, Struct):
            return True
        k = goal.key
        if k in _META_ARGS:
            return all(self.is_det(goal.args[i]) for i in _META_ARGS[k])
        if goal.name == "call" and len(goal.args) > 1:
            g = goal.args[0]
            if isinstance(g, Var):
                return False
            return self.is_det(add_args(g, goal.args[1:]))
        if k in BUILTINS:
            return True
        return k not in self.prob_preds

    def reaches_recursion_tabled(self, goal) -> bool:
        return bool(self.recursion_tabled) and any(k in self.recursion_tabled for k in _called_keys(goal))

    def _aux_atom(self, goal, tag: str) -> Struct:
        aux = Struct(tag, (_numbervars(goal),))
        if aux in self.done or aux in self.in_progress:
            return aux
        bodies = self.program.rules.setdefault(aux, {})
        frame = _Frame()
        self.frames.append(frame)
        self.in_progress.add(aux)
        try:
            g = rename(goal, {})
            for _, lits in self.psolve(g, {}):
                bodies[_body(lits)] = None
        finally:
            self.in_progress.discard(aux)
            self.frames.pop()
        if not frame.dirty:
            self.done.add(aux)
        return aux

    def psolve(self, goal, s: dict) -> Iterator[tuple[dict, tuple]]:
        goal = walk(goal, s)
        if isinstance(goal, Var):
            raise inst_error("goal")
        if not isinstance(goal, Struct):
            raise type_error("callable", goal)
        name, args = goal.name, goal.args
        key = (name, len(args))

        if key == ("true", 0):
            yield s, ()
            return
        if key == (",", 2):
            for s1, l1 in self.psolve(args[0], s):
                for s2, l2 in self.psolve(args[1], s1):
                    yield s2, l1 + l2
            return
        if key == (";", 2):
            lhs = walk(args[0], s)
            if isinstance(lhs, Struct) and lhs.name in ("->", "*->") and len(lhs.args) == 2:
                cond = resolve(lhs.args[0], s)
                if not self.is_det(cond):
                    raise GroundingError(
                        f"the condition of if-then-else must be deterministic: {fmt(cond)}"
                    )
                for s1 in self.engine.solve(lhs.args[0], s, 0, Cut()):
                    yield from self.psolve(lhs.args[1], s1)
                    return
                yield from self.psolve(args[1], s)
                return
            yield from self.psolve(args[0], s)
            yield from self.psolve(args[1], s)
            return
        if key == ("->", 2):
            if not self.is_det(resolve(args[0], s)):
                raise GroundingError(f"the condition of if-then-else must be deterministic: {fmt(args[0], s)}")
            for s1 in self.engine.solve(args[0], s, 0, Cut()):
                yield from self.psolve(args[1], s1)
                return
            return
        if key in (("\\+", 1), ("not", 1)):
            inner = resolve(args[0], s)
            if self.is_det(inner) and not self.reaches_recursion_tabled(inner):
                for _ in self.engine.solve(inner, {}, 0, Cut()):
                    return
                yield s, ()
                return
            target = self.ground_goal(inner)
            yield s, (("a", target, False),)
            return
        if name == "call" and len(args) >= 1:
            g = walk(args[0], s)
            if len(args) > 1:
                g = add_args(g, args[1:])
            yield from self.psolve(g, s)
            return
        if key == ("!", 0):
            raise GroundingError("cut (!) is not allowed in probabilistic clauses")
        if key in RANDOM_BUILTINS:
            yield from self._select(goal, s)
            return
        if key in self.recursion_tabled:
            yield from self.call_prob(goal, s)
            return
        if key in CONTROL or key in BUILTINS or key not in self.prob_preds:
            if key in CONTROL and not self.is_det(resolve(goal, s)):
                raise GroundingError(
                    f"{name}/{len(args)} over a probabilistic goal is not supported: {fmt(goal, s)}"
                )
            for s1 in self.engine.solve(goal, s, 0, Cut()):
                yield s1, ()
            return
        yield from self.call_prob(goal, s)

    def call_prob(self, goal, s: dict) -> Iterator[tuple[dict, tuple]]:
        g = resolve(goal, s)
        if is_ground(g):
            if g in self.in_progress:
                yield s, (("a", g, True),)
                return
            if g not in self.done:
                self._expand_ground(g)
            if self.program.rules.get(g):
                yield s, (("a", g, True),)
            return
        for ans in self._answers_for(g):
            s2 = unify(g, ans, s)
            if s2 is not None:
                yield s2, (("a", ans, True),)

    def _expand_ground(self, g: Struct):
        bodies = self.program.rules.setdefault(g, {})
        if g in self.interventions:
            bodies.clear()
            if self.interventions[g]:
                bodies[()] = None
            self.done.add(g)
            return
        frame = _Frame()
        self.frames.append(frame)
        self.in_progress.add(g)
        try:
            for _, lits in self._resolve_clauses(g):
                bodies[_body(lits)] = None
        finally:
            self.in_progress.discard(g)
            self.frames.pop()
        if not frame.dirty:
            self.done.add(g)

    def _answers_for(self, g: Struct) -> list[Struct]:
        key = variant_key(g)
        t = self.tables.get(key)
        if t is not None:
            if t.complete:
                return list(t.answers)
            if t.in_progress:
                t.hit = True
                for f in self.frames[t.frame + 1:]:
                    f.dirty = True
                return list(t.answers)
        t = _Table(in_progress=True)
        self.tables[key] = t
        frame = _Frame()
        self.frames.append(frame)
        t.frame = len(self.frames) - 1
        try:
            while True:
                t.hit = False
                before = len(t.answers)
                for head, lits in self._resolve_clauses(rename(g, {})):
                    t.answers.setdefault(head, None)
                    self.program.rules.setdefault(head, {})[_body(lits)] = None
                for a, val in self.interventions.items():
                    if val and unify(a, g, {}) is not None:
                        t.answers.setdefault(a, None)
                        self.program.rules.setdefault(a, {})[()] = None
                if not (t.hit and len(t.answers) > before):
                    break
        finally:
            self.frames.pop()
            t.in_progress = False
        if frame.dirty:
            del self.tables[key]
        else:
            t.complete = True
        return list(t.answers)

    def _resolve_clauses(self, goal: Struct) -> Iterator[tuple[Struct, tuple]]:
        self._ticks += 1
        if self.deadline is not None and not self._ticks & 0xFF and time.monotonic() > self.deadline:
            raise BudgetExceeded("grounding ran out of time")
        entries = self.kb.preds.get(goal.key)
        if entries is None:
            raise ExistenceError(f"unknown procedure {goal.name}/{goal.arity}")
        for e in entries:
            m: dict = {}
            if e.kind == "rule":
                head = rename(e.rule.head, m)
                s = unify(head, goal, {})
                if s is None:
                    continue
                for s1, lits in self.psolve(rename(e.rule.body, m), s):
                    inst = resolve(goal, s1)
                    if not is_ground(inst):
                        raise GroundingError(
                            f"{fmt(inst)} is not ground after proving its body "
                            f"({e.rule.source}:{e.rule.line}); probabilistic rules must bind every head variable"
                        )
                    if inst in self.interventions:
                        continue
                    yield inst, lits
            else:
                pc = e.prob
                head = rename(pc.heads[e.index][1], m)
                s = unify(head, goal, {})
                if s is None:
                    continue
                body = rename(pc.body, m)
                for s1, lits in self.psolve(body, s):
                    inst = resolve(goal, s1)
                    if inst in self.interventions or self.choice_blocked(pc, e.index, m, s1):
                        continue
                    ckey = self._choice(pc, m, s1)
                    yield inst, lits + (("c", ckey, e.index),)

    def _select(self, goal: Struct, s: dict) -> Iterator[tuple[dict, tuple]]:
        key, values = self.select_group(goal, s)
        target = goal.args[-1]
        for i, v in enumerate(values):
            s1 = unify(target, v, s)
            if s1 is not None:
                yield s1, (("c", key, i),)

    def select_group(self, goal: Struct, s: dict) -> tuple[tuple, list]:
        uniform = goal.name == "select_uniform"
        ident = resolve(goal.args[0], s)
        vterm = walk(goal.args[1 if uniform else 2], s)
        wterm = None if uniform else walk(goal.args[1], s)
        ck = (ident, id(vterm), id(wterm))
        hit = self._select_cache.get(ck)
        if hit is not None and hit[0] is vterm and hit[1] is wterm:
            return hit[2], hit[3]
        key, values = self._select_group(goal, s, uniform, ident)
        if len(self._select_cache) > 50_000:
            self._select_cache.clear()
        # the cache holds the list terms themselves, so their ids cannot be reused while cached
        self._select_cache[ck] = (vterm, wterm, key, values)
        return key, values

    def _select_group(self, goal: Struct, s: dict, uniform: bool, ident) -> tuple[tuple, list]:
        values = list_items(goal.args[1 if uniform else 2], s)
        if values is None or not is_ground(ident):
            raise GroundingError(f"{goal.name}: the id and the value list must be ground: {fmt(goal, s)}")
        values = [resolve(v, s) for v in values]
        if not all(is_ground(v) for v in values):
            raise GroundingError(f"{goal.name}: values must be ground: {fmt(goal, s)}")
        if uniform:
            weights = [1.0] * len(values)
        else:
            ws = list_items(goal.args[1], s)
            if ws is None or len(ws) != len(values):
                raise GroundingError(f"select_weighted: need one weight per value: {fmt(goal, s)}")
            weights = [float(evaluate(w, s)) for w in ws]
            if any(w < 0 for w in weights):
                raise GroundingError(f"select_weighted: negative weight in {fmt(goal, s)}")
        total = sum(weights)
        if not values or total <= 0:
            raise GroundingError(f"{goal.name}: nothing to choose from in {fmt(goal, s)}")
        key = ("$select", ident, tuple(values))
        if key not in self.choices:
            probs = [w / total for w in weights]
            heads = [Struct("=", (ident, v)) for v in values]
            pc = ProbClause(-1, list(zip(probs, heads)), TRUE, [], "<select>", 0)
            self.choices[key] = ChoiceGroup(key, pc, probs, heads)
        return key, values

    def _choice(self, pc: ProbClause, m: dict, s: dict) -> tuple:
        vals = tuple(resolve(rename(v, m), s) for v in pc.vars)
        if not all(is_ground(v) for v in vals):
            heads = " ; ".join(fmt(resolve(rename(h, m), s)) for _, h in pc.heads)
            raise GroundingError(
                f"probabilistic clause at {pc.source}:{pc.line} is not ground when used: {heads}. "
                "Bind its variables in the body (e.g. person(X)) or query a ground atom."
            )
        key = (pc.id, vals)
        if key not in self.choices:
            probs = []
            for i, (p, _) in enumerate(pc.heads):
                if is_tunable(p):
                    probs.append(self.kb.params[(pc.id, i)])
                    continue
                try:
                    v = evaluate(rename(p, m), s)
                except PrologError as err:
                    raise GroundingError(f"bad probability {fmt(p, s)} at {pc.source}:{pc.line}: {err}") from None
                if not (0.0 <= v <= 1.0 + 1e-12):
                    raise GroundingError(f"probability {v} out of range at {pc.source}:{pc.line}")
                probs.append(float(min(v, 1.0)))
            if sum(probs) > 1.0 + 1e-9:
                raise GroundingError(
                    f"probabilities of an annotated disjunction sum to {sum(probs):.6g} > 1 at {pc.source}:{pc.line}"
                )
            heads = [resolve(rename(h, m), s) for _, h in pc.heads]
            self.choices[key] = ChoiceGroup(key, pc, probs, heads)
        return key


def _body(lits: tuple) -> tuple:
    return tuple(dict.fromkeys(lits))


def _numbervars(t):
    names: dict = {}

    def go(x):
        if isinstance(x, Var):
            if x not in names:
                names[x] = Struct("$VAR", (len(names),))
            return names[x]
        if isinstance(x, Struct) and x.args:
            return Struct(x.name, tuple(go(a) for a in x.args))
        return x

    return go(t)
