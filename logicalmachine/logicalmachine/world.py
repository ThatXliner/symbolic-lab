from __future__ import annotations

import math
import os
import random
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Iterable, Iterator

from . import sampler as sampling
from .bdd import FALSE, TRUE, BudgetExceeded
from .engine import ChoiceGroup, Engine, Grounder, KnowledgeBase, ProbClause
from .infer import (
    Compiler,
    Estimate,
    Explanation,
    InconsistentEvidence,
    Lever,
    ProofNode,
    evaluate_world,
    strata,
)
from .parser import parse_term
from .question import Question, looks_like_notation, parse_question
from .sampler import WorldRun
from .terms import Struct, fmt, resolve, term_vars, unify

WORLDS_DIR = Path(__file__).parent / "worlds"

_local = threading.local()


def deep(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if getattr(_local, "deep", False) or sys.platform == "emscripten":
            return fn(*args, **kwargs)
        box: dict = {}

        def run():
            _local.deep = True
            try:
                box["value"] = fn(*args, **kwargs)
            except BaseException as e:
                box["error"] = e

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, 400_000))
        old_size = threading.stack_size()
        threading.stack_size(512 * 1024 * 1024)
        try:
            t = threading.Thread(target=run, daemon=True)
            t.start()
        finally:
            threading.stack_size(old_size)
        t.join()
        if "error" in box:
            raise box["error"]
        return box["value"]

    return wrapper


@dataclass
class Answer:
    """The result of a probability question."""
    question: Question
    estimate: Estimate | None = None
    distribution: list[tuple[Struct, Estimate]] | None = None
    explanation: Explanation | None = None
    solutions: list[dict] | None = None

    @property
    def p(self) -> float:
        if self.estimate is None:
            raise ValueError("this answer is a distribution or a list of solutions; see .distribution / .solutions")
        return self.estimate.p


def _goal(x) -> object:
    if isinstance(x, str):
        return parse_term(x)[0]
    return x


def _lits(items) -> list[tuple[object, bool]]:
    out = []
    for it in items or ():
        if isinstance(it, tuple) and len(it) == 2 and isinstance(it[1], bool):
            out.append((_goal(it[0]), it[1]))
            continue
        g = _goal(it)
        val = True
        while isinstance(g, Struct) and g.name in ("not", "\\+") and len(g.args) == 1:
            g, val = g.args[0], not val
        out.append((g, val))
    return out


class World:
    """A probabilistic logic program you can query.

    >>> w = World.from_text('''
    ...     0.1::burglary.  0.2::earthquake.
    ...     0.9::alarm :- burglary.  0.3::alarm :- earthquake.
    ... ''')
    >>> round(w.p("burglary | alarm"), 4)
    0.6266
    """

    def __init__(self, output=None, max_bdd_nodes: int = 1_500_000, exact_time_budget: float = 8.0,
                 sample_time_budget: float = 6.0):
        self.kb = KnowledgeBase()
        self.engine = Engine(self.kb, output=output)
        self.choices: dict[tuple, ChoiceGroup] = {}
        self._grounders: dict[frozenset, Grounder] = {}
        self.max_bdd_nodes = max_bdd_nodes
        self.exact_time_budget = exact_time_budget
        self.sample_time_budget = sample_time_budget
        self.sources: list[str] = []

    @classmethod
    def from_text(cls, text: str, **kw) -> "World":
        w = cls(**kw)
        w.consult_text(text)
        return w

    @classmethod
    def load(cls, *paths: str | os.PathLike, **kw) -> "World":
        w = cls(**kw)
        for p in paths:
            w.consult(p)
        return w

    def consult(self, path: str | os.PathLike):
        path = resolve_world_path(path)
        self.consult_text(Path(path).read_text(), str(path))

    def consult_text(self, text: str, source: str = "<text>"):
        start = len(self.kb.directives)
        self.kb.consult_text(text, source)
        self.sources.append(source)
        self._grounders.clear()
        deep(self.engine.run_directives)(start)

    def _grounder(self, do: dict) -> Grounder:
        key = frozenset(do.items())
        g = self._grounders.get(key)
        if g is None:
            g = self._grounders[key] = Grounder(self.kb, self.engine, self.choices, do)
        return g

    def p(self, text: str) -> float:
        """Probability for notation like ``"alarm | burglary"`` or ``"P(a | do(b))"``."""
        if not looks_like_notation(text):
            text = f"P({text})"
        ans = self.ask(text)
        return ans.p

    @deep
    def ask(self, text_or_question: str | Question, method: str = "auto", samples: int | None = None,
            seed: int | None = None) -> Answer:
        q = parse_question(text_or_question) if isinstance(text_or_question, str) else text_or_question
        if q.kind == "solve":
            return Answer(q, solutions=list(self.solve(q.target, q.varnames)))
        if q.kind == "sample":
            method = "sample"
        n = samples or q.samples
        if term_vars(q.target):
            return Answer(q, distribution=self._distribution(q, method, n, seed))
        if q.kind == "why":
            try:
                exp = self._explain(q)
            except BudgetExceeded as e:
                est = self._sample(q, n, seed)
                est.note = f"{e}; too large to explain exactly, so this is a sampled estimate without a story"
                return Answer(q, estimate=est)
            return Answer(q, estimate=exp.estimate, explanation=exp)
        return Answer(q, estimate=self._estimate(q, method, n, seed))

    def prob(self, query, given: Iterable = (), do: dict | Iterable = (), cf: dict | Iterable | None = None,
             method: str = "auto") -> float:
        """Programmatic form: ``w.prob("alarm", given=["burglary"], do={"earthquake": False})``."""
        q = Question("prob", _goal(query), evidence=_lits(given), do=_as_do(do), cf=None if cf is None else _as_do(cf))
        return self.ask(q, method=method).p

    def explain(self, text: str) -> Explanation:
        if not text.lstrip().lower().startswith(("why", "explain")):
            text = "why " + (text if text.strip().startswith("P(") else f"P({text})")
        ans = self.ask(text)
        if ans.explanation is None:
            raise ValueError("explanations need a ground query")
        return ans.explanation

    @deep
    def solve(self, goal, varnames: dict | None = None, limit: int | None = None) -> Iterator[dict]:
        """Run a deterministic Prolog query; yields {name: value} bindings."""
        if isinstance(goal, str):
            goal, varnames = parse_term(goal)
        names = {k: v for k, v in (varnames or {}).items() if not k.startswith("_")}
        out = []
        for i, s in enumerate(self.engine.solve(goal, {})):
            out.append({k: resolve(v, s) for k, v in names.items()})
            if limit is not None and i + 1 >= limit:
                break
        return iter(out)

    @deep
    def queries(self) -> list[tuple[Struct, Estimate]]:
        """Evaluate the program's own ``query/1`` and ``evidence/1,2`` declarations (ProbLog style)."""
        evidence = []
        for f in self.kb.facts("evidence", 2):
            v = f.args[1]
            evidence.append((f.args[0], not (isinstance(v, Struct) and v.name == "false")))
        for f in self.kb.facts("evidence", 1):
            evidence.append(_lits([f.args[0]])[0])
        for goal, _src, _line in self.kb.directives:
            if isinstance(goal, Struct) and goal.key == ("evidence", 2):
                v = goal.args[1]
                evidence.append((goal.args[0], not (isinstance(v, Struct) and v.name == "false")))
            elif isinstance(goal, Struct) and goal.key == ("evidence", 1):
                evidence.append(_lits([goal.args[0]])[0])
        targets = [f.args[0] for f in self.kb.facts("query", 1)]
        targets += [g.args[0] for g, _s, _l in self.kb.directives if isinstance(g, Struct) and g.key == ("query", 1)]
        results: list[tuple[Struct, Estimate]] = []
        for t in targets:
            q = Question("prob", t, evidence=list(evidence))
            if term_vars(t):
                results.extend(self._distribution(q, "auto", None, None))
            else:
                results.append((t, self._estimate(q, "auto", None, None)))
        return results

    def numbers(self) -> list[tuple[ProbClause, int]]:
        """Every number the world's author wrote: (clause, head index), in file order."""
        return [(pc, i) for pc in self.kb.prob_clauses if pc.source != "<prelude>" for i in range(len(pc.heads))]

    def descriptions(self) -> list[tuple[Struct, str]]:
        """``describe(Atom, "text")`` facts, used by the English front end."""
        out = []
        for f in self.kb.facts("describe", 2):
            text = f.args[1]
            text = text if isinstance(text, str) else fmt(text)
            out.append((f.args[0], text))
        for g, _s, _l in self.kb.directives:
            if isinstance(g, Struct) and g.key == ("describe", 2):
                out.append((g.args[0], g.args[1] if isinstance(g.args[1], str) else fmt(g.args[1])))
        return out

    def _phraser(self):
        """Map a ground atom to its first describe/2 phrase, filling in variables."""
        patterns = self.descriptions()

        def phrase(a) -> str:
            atom = a.args[0] if isinstance(a, Struct) and a.name == "$goal" and len(a.args) == 1 else a
            for pat, text in patterns:
                s = unify(pat, atom, {})
                if s is None:
                    continue
                for v in term_vars(pat):
                    text = re.sub(rf"\b{re.escape(v.name)}\b", fmt(resolve(v, s)), text)
                return text
            return _show_atom(a).replace("_", " ")

        return phrase

    def _prepare(self, q: Question):
        ge = self._grounder(q.do)
        ev = [(ge.ground_goal(g), val) for g, val in q.evidence]
        if q.cf:
            gq = self._grounder({**q.do, **q.cf})
        else:
            gq = ge
        qa = gq.ground_goal(q.target)
        return gq, qa, ge, ev

    def _compile(self, q: Question, comp: Compiler):
        gq, qa, ge, ev = self._prepare(q)
        bdd = comp.bdd
        fe_atoms = comp.atoms(ge, [a for a, _ in ev]) if ev else {}
        fe = bdd.conj_all(fe_atoms[a] if val else bdd.neg(fe_atoms[a]) for a, val in ev)
        fq = comp.atoms(gq, [qa])[qa]
        return fq, fe, (gq, qa, ge, ev)

    def _estimate(self, q: Question, method: str, n: int | None, seed) -> Estimate:
        if method == "sample":
            return self._sample(q, n, seed)
        deadline = None if method == "exact" else time.monotonic() + self.exact_time_budget
        comp = Compiler(self.choices, self.max_bdd_nodes, deadline)
        try:
            with self._deadline(q, deadline):
                fq, fe, _ = self._compile(q, comp)
            return self._exact(comp, fq, fe)
        except BudgetExceeded as e:
            if method == "exact":
                raise
            est = self._sample(q, n, seed)
            est.note = f"{e}; switched to sampling"
            return est

    @contextmanager
    def _deadline(self, q: Question, deadline: float | None):
        keys = [frozenset(q.do.items())]
        if q.cf:
            keys.append(frozenset({**q.do, **q.cf}.items()))
        grounders = [self._grounder(dict(k)) for k in keys]
        for g in grounders:
            g.deadline = deadline
        try:
            yield
        except BudgetExceeded:
            for k in keys:
                self._grounders.pop(k, None)
            raise
        finally:
            for g in grounders:
                g.deadline = None

    def _exact(self, comp: Compiler, fq: int, fe: int) -> Estimate:
        bdd = comp.bdd
        pe = bdd.wmc(fe)
        if pe <= 1e-15:
            raise InconsistentEvidence("the evidence is impossible in this world model (probability 0)")
        both = bdd.conj(fq, fe)
        p = bdd.wmc(both) / pe
        return Estimate(min(max(p, 0.0), 1.0), "exact", bdd_nodes=bdd.size(both),
                        choices_used=len({bdd.labels[v][0] for v in bdd.support(both)}))

    def _world_maker(self, q: Question):
        ge = self._grounder(q.do)
        gq = self._grounder({**q.do, **q.cf}) if q.cf else ge

        def make(picks, rng):
            erun = WorldRun(ge, picks, rng)
            return (erun if gq is ge else WorldRun(gq, picks, rng)), erun

        return make

    def _sample(self, q: Question, n: int | None, seed) -> Estimate:
        hits, accepted, total = sampling.estimate(
            self._world_maker(q), q.target, q.evidence, n, seed, self.sample_time_budget)
        if accepted == 0:
            raise InconsistentEvidence(
                f"none of {total:,} sampled worlds matched the evidence; it is very unlikely or impossible")
        p = hits / accepted
        return Estimate(p, "sampling", samples=total, accepted=accepted,
                        stderr=math.sqrt(max(p * (1 - p), 1.0 / accepted) / accepted))

    def _distribution(self, q: Question, method: str, n: int | None, seed) -> list[tuple[Struct, Estimate]]:
        if method != "sample":
            deadline = None if method == "exact" else time.monotonic() + self.exact_time_budget
            g = self._grounder({**q.do, **(q.cf or {})})
            try:
                with self._deadline(q, deadline):
                    instances = g.answers(q.target)
                out = []
                for inst in instances:
                    sub = Question("prob", inst, list(q.evidence), dict(q.do), None if q.cf is None else dict(q.cf))
                    est = self._estimate(sub, "exact" if method == "exact" else "auto", n, seed)
                    if est.p > 0:
                        out.append((inst, est))
                out.sort(key=lambda x: -x[1].p)
                return out
            except BudgetExceeded:
                if method == "exact":
                    raise
        return self._sample_distribution(q, n, seed)

    def _sample_distribution(self, q: Question, n: int | None, seed) -> list[tuple[Struct, Estimate]]:
        make = self._world_maker(q)
        rng = random.Random(seed)
        counts: dict = {}
        accepted = total = 0
        start = time.perf_counter()
        limit = n or 5000
        while total < limit and (n is not None or total < 100 or time.perf_counter() - start < self.sample_time_budget):
            total += 1
            qrun, erun = make({}, rng)
            if not all(erun.holds(g) == val for g, val in q.evidence):
                continue
            accepted += 1
            seen = set()
            for s in qrun.solve(q.target, {}):
                inst = resolve(q.target, s)
                if inst not in seen:
                    seen.add(inst)
                    counts[inst] = counts.get(inst, 0) + 1
        if accepted == 0:
            raise InconsistentEvidence(
                f"none of {total:,} sampled worlds matched the evidence; it is very unlikely or impossible")
        out = []
        for inst, c in counts.items():
            p = c / accepted
            out.append((inst, Estimate(p, "sampling", samples=total, accepted=accepted,
                                       stderr=math.sqrt(max(p * (1 - p), 1.0 / accepted) / accepted))))
        out.sort(key=lambda x: -x[1].p)
        return out

    def _explain(self, q: Question, max_levers: int = 8) -> Explanation:
        deadline = time.monotonic() + self.exact_time_budget
        comp = Compiler(self.choices, self.max_bdd_nodes, deadline)
        with self._deadline(q, deadline):
            fq, fe, (gq, qa, ge, ev) = self._compile(q, comp)
        est = self._exact(comp, fq, fe)
        bdd = comp.bdd
        bdd.deadline = None
        both = bdd.conj(fq, fe)
        holds = True
        target = both
        if both == FALSE:
            target = bdd.conj(bdd.neg(fq), fe)
            holds = False
        best = bdd.most_probable(target)
        assign = best[1] if best else {}
        groups_in = []
        seen = set()
        for v in sorted(bdd.support(target)):
            key = bdd.labels[v][0]
            if key not in seen:
                seen.add(key)
                groups_in.append(key)
        picks = {}
        for key, vs in comp.group_vars.items():
            picks[key] = next((i for i, v in enumerate(vs) if assign.get(v, False)), None)
        proof = None
        live: set = set()
        if best:
            comps = strata(gq.program, [qa])
            stage = evaluate_world(gq.program, comps, picks)
            live = _live_choices(gq.program, comps, stage, picks)
            if ev:
                comps_e = strata(ge.program, [a for a, _ in ev])
                live |= _live_choices(ge.program, comps_e, evaluate_world(ge.program, comps_e, picks), picks)
            if holds and qa in stage:
                proof = _proof(gq.program, qa, stage, picks, self.choices)
        world = [(self.choices[k], picks[k]) for k in groups_in if k in live]
        story = bdd.conj_all(
            comp.option(g.key, i) if i is not None else comp.none_option(g.key) for g, i in world
        )
        pt = bdd.wmc(target)
        share = bdd.wmc(bdd.conj(story, target)) / pt if pt > 0 else 0.0
        levers = []
        for key in groups_in:
            g = self.choices[key]
            if q.target in g.heads:
                continue
            outcomes = []
            opts = [(g.label(i), comp.option(key, i)) for i in range(len(g.probs))]
            if len(g.probs) == 1:
                opts.append((f"not {g.label(0)}", bdd.neg(comp.option(key, 0))))
            elif sum(g.probs) < 1 - 1e-9:
                opts.append(("none of these", comp.none_option(key)))
            prior = []
            for label, f in opts:
                fe_opt = bdd.conj(fe, f)
                pe = bdd.wmc(fe_opt)
                prior.append((label, bdd.wmc(f)))
                outcomes.append((label, bdd.wmc(bdd.conj(fq, fe_opt)) / pe if pe > 0 else math.nan))
            levers.append(Lever(g, outcomes, prior))
        levers.sort(key=lambda lv: -lv.swing)
        reasons = [] if q.cf else self._reasons(comp, gq, qa, ge, ev, fq, fe)
        return Explanation(est, share, world, proof, levers[:max_levers], holds, reasons)

    def _reasons(self, comp, gq, qa, ge, ev, fq, fe, limit: int = 3) -> list[str]:
        """Explain the number itself, averaged over every way things can go.

        First, for each observation, the hidden cause it moves most. Then the
        atoms the query's rules depend on directly, with the answer if each
        turned out true or false.
        """
        bdd = comp.bdd
        phrase = self._phraser()
        seen = {a for a, _ in ev}
        rules = gq.program.rules
        cands = [a for a in rules if a != qa and a not in seen and not fmt(a).startswith("$")]
        fa = comp.atoms(gq, cands)
        fev = comp.atoms(ge, list(seen)) if ev else {}

        def p(f, given=TRUE) -> float:
            pg = bdd.wmc(given)
            return bdd.wmc(bdd.conj(f, given)) / pg if pg > 0 else math.nan

        out = [f"before what you told me, the chance that {phrase(qa)} was {_pct(p(fq))}."] if ev else []
        moved = set()
        for a, val in ev:
            e = fev[a] if val else bdd.neg(fev[a])
            shifts = [(abs(p(fa[c], e) - p(fa[c])), fmt(c), c) for c in cands if c not in moved]
            if not shifts:
                continue
            shift, _, c = max(shifts)
            if shift < 0.05:
                continue
            moved.add(c)
            said = phrase(a) if val else negate(phrase(a))
            out.append(f"you told me {said}, so the chance that {phrase(c)} goes from {_pct(p(fa[c]))} "
                       f"to {_pct(p(fa[c], fe))}.")
        routes = []
        for b in dict.fromkeys(lit[1] for body in rules.get(qa, ()) for lit in body if lit[0] == "a"):
            if b in seen or b not in fa:
                continue
            on, off = p(fq, bdd.conj(fe, fa[b])), p(fq, bdd.conj(fe, bdd.neg(fa[b])))
            if not (math.isnan(on) or math.isnan(off)) and abs(on - off) >= 0.02:
                routes.append((-abs(on - off), fmt(b), b, on, off))
        likely = "now " if ev else ""
        for _, _, b, on, off in sorted(routes)[:limit]:
            out.append(f"if {phrase(b)} ({likely}{_pct(p(fa[b], fe))} likely), the chance that {phrase(qa)} "
                       f"is {_pct(on)}; if not, {_pct(off)}.")
        return [_sentence(x) for x in out]


def _live_choices(program, comps, stage: dict, picks: dict) -> set:
    def holds(lit) -> bool:
        if lit[0] == "c":
            return picks.get(lit[1]) == lit[2]
        return (lit[1] in stage) == lit[2]

    live = set()
    for comp in comps:
        for a in comp:
            for body in program.rules.get(a, ()):
                choices = [l for l in body if l[0] == "c"]
                if not choices or not all(holds(l) for l in body if l[0] != "c"):
                    continue
                for c in choices:
                    if all(holds(o) for o in choices if o is not c):
                        live.add(c[1])
    return live


def _as_do(x) -> dict:
    if isinstance(x, dict):
        return {_goal(k): bool(v) for k, v in x.items()}
    return {g: v for g, v in _lits(x)}


def _show_atom(a: Struct) -> str:
    if a.name in ("$goal",) and len(a.args) == 1:
        return fmt(a.args[0])
    return fmt(a)


def _proof(program, root, stage: dict, picks: dict, choices: dict, max_nodes: int = 60) -> ProofNode:
    budget = [max_nodes]
    shown: set = set()

    def build(a) -> ProofNode:
        text = _show_atom(a)
        if a in shown:
            return ProofNode(text, "seen")
        shown.add(a)
        budget[0] -= 1
        node = ProofNode(text, "atom")
        if budget[0] <= 0:
            return node
        st = stage[a]
        for body in program.rules.get(a, ()):
            ok = True
            for lit in body:
                if lit[0] == "c":
                    ok = picks.get(lit[1]) == lit[2]
                elif lit[2]:
                    ok = lit[1] in stage and stage[lit[1]] < st
                else:
                    ok = lit[1] not in stage
                if not ok:
                    break
            if not ok:
                continue
            if not body:
                node.kind = "fact"
            for lit in sorted(body, key=_lit_order):
                if lit[0] == "c":
                    g = choices[lit[1]]
                    cond = fmt(g.body()).replace("\\+ ", "not ")
                    node.children.append(ProofNode(g.label(lit[2]), "choice", chance=g.probs[lit[2]],
                                                   cause="" if cond == "true" else cond))
                elif lit[2]:
                    node.children.append(build(lit[1]))
                else:
                    node.children.append(ProofNode(f"not {_show_atom(lit[1])}", "not"))
            return node
        return node

    return build(root)


def _pct(p: float) -> str:
    return f"{round(p * 100)}%" if p >= 0.1 else f"{p * 100:.2g}%"


def _sentence(text: str) -> str:
    text = re.sub(r"\bi\b", "I", text)
    return text[0].upper() + text[1:]


def negate(phrase: str) -> str:
    """Best-effort English negation of a describe/2 phrase."""
    w = phrase.split()
    for k, x in enumerate(w[:4]):
        if x in ("is", "are", "am", "was", "were"):
            return " ".join(w[:k + 1] + ["not"] + w[k + 1:])
    if len(w) > 1 and w[0] in ("i", "you", "we", "they"):
        return " ".join([w[0], "don't"] + w[1:])
    if len(w) > 1 and w[0] in ("it", "he", "she") and w[1].endswith("s"):
        verb = w[1][:-3] + "y" if w[1].endswith("ies") else w[1][:-2] if w[1].endswith(("shes", "ches", "xes", "oes")) else w[1][:-1]
        return " ".join([w[0], "doesn't", verb] + w[2:])
    return "it is not the case that " + phrase


def _lit_order(lit):
    return (0 if lit[0] == "a" and lit[2] else 1 if lit[0] == "a" else 2, fmt(lit[1]) if lit[0] == "a" else str(lit[2]))


def resolve_world_path(path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    for cand in (WORLDS_DIR / p, WORLDS_DIR / f"{p}.lm", WORLDS_DIR / f"{p}.pl"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no world file named {path!s} (looked in . and {WORLDS_DIR})")


def bundled_worlds() -> list[Path]:
    return sorted(WORLDS_DIR.glob("*.lm"))
