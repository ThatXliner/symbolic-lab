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

from .nl import _domains, _user_predicates
from .terms import Struct, fmt

MAX_ATOMS_PER_PREDICATE = 60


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
