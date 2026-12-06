"""What an English reader may know about a world, as plain data.

The reader package never imports logicalmachine. It gets this dictionary:

    {"predicates": [{"name": "take", "arity": 1, "probabilistic": true}, ...],
     "domains": {"take/1/0": ["bike", "car", "train"], ...},
     "atoms": ["rain", "take(car)", ...],
     "describe": [["take(M)", "I take the M"], ...]}

`atoms` lists the ground atoms a question can be about: every probabilistic
predicate of arity 0, 1 or 2, instantiated over its argument domains.
`describe` is empty when the world's describe/2 facts are withheld.
"""

from __future__ import annotations

import itertools

from .terms import Struct, Var, fmt

MAX_ATOMS_PER_PREDICATE = 60

_META_PREDS = {("describe", 2), ("query", 1), ("evidence", 1), ("evidence", 2)}


def _user_clauses(world):
    kb = world.kb
    seen_prob = set()
    for key, entries in kb.preds.items():
        if key in kb.library or key in _META_PREDS:
            continue
        for e in entries:
            if e.kind == "rule":
                yield e.rule.head, _literals(e.rule.body)
            elif e.prob.id not in seen_prob:
                seen_prob.add(e.prob.id)
                for _p, h in e.prob.heads:
                    yield h, _literals(e.prob.body)


def _user_predicates(world) -> list[tuple[str, int]]:
    kb = world.kb
    return sorted(k for k in kb.preds if k not in kb.library and k not in _META_PREDS and k[1] <= 2)


def _literals(body) -> list[Struct]:
    out, stack = [], [body]
    while stack:
        t = stack.pop()
        if isinstance(t, Struct) and t.name in (",", ";", "->") and len(t.args) == 2:
            stack.extend(t.args)
        elif isinstance(t, Struct) and t.name in ("\\+", "not") and len(t.args) == 1:
            stack.append(t.args[0])
        elif isinstance(t, Struct):
            out.append(t)
    return out


def _domains(world) -> dict[tuple[str, int, int], set]:
    dom: dict[tuple, set] = {}
    clauses = list(_user_clauses(world))
    for at, _ in world.descriptions():
        if isinstance(at, Struct):
            clauses.append((at, []))
    for head, body in clauses:
        for lit in [head] + body:
            for i, a in enumerate(lit.args):
                if _is_constant(a):
                    dom.setdefault((lit.name, lit.arity, i), set()).add(a)
            if lit.key == ("between", 3) and all(isinstance(x, int) for x in lit.args[:2]):
                lo, hi = lit.args[:2]
                if hi - lo <= 1000:
                    dom.setdefault(("between", 3, 2), set()).update(range(lo, hi + 1))
    for _ in range(8):
        changed = False
        for head, body in clauses:
            for i, a in enumerate(head.args):
                if not isinstance(a, Var):
                    continue
                target = dom.setdefault((head.name, head.arity, i), set())
                before = len(target)
                for lit in body:
                    for j, b in enumerate(lit.args):
                        if b is a:
                            target |= dom.get((lit.name, lit.arity, j), set())
                changed |= len(target) != before
        if not changed:
            break
    return {k: v for k, v in dom.items() if v}


def _is_constant(a) -> bool:
    return (isinstance(a, Struct) and not a.args and a.name not in ("[]", "true", "false")) or (
        isinstance(a, int) and not isinstance(a, bool))


def world_info(world, describe: bool = True) -> dict:
    probabilistic = world.kb.probabilistic_preds()
    domains = _domains(world)
    preds, atoms = [], []
    for name, arity in _user_predicates(world):
        is_prob = (name, arity) in probabilistic
        preds.append({"name": name, "arity": arity, "probabilistic": is_prob})
        if not is_prob:
            continue
        if arity == 0:
            atoms.append(name)
            continue
        columns = [sorted(domains.get((name, arity, i), ()), key=fmt) for i in range(arity)]
        if not all(columns):
            continue
        for args in itertools.islice(itertools.product(*columns), MAX_ATOMS_PER_PREDICATE):
            atoms.append(fmt(Struct(name, tuple(args))))
    return {
        "predicates": preds,
        "domains": {f"{n}/{a}/{i}": sorted(fmt(v) for v in vals) for (n, a, i), vals in sorted(domains.items(), key=str)},
        "atoms": atoms,
        "describe": [[fmt(at, None), text] for at, text in world.descriptions()] if describe else [],
    }
