"""Theories as explicit, removable axioms.

A system can only question an assumption it can see. So nothing a theory
relies on is built into the engine: every law, definition, and postulate is an
`Axiom` in a `Theory`, and revising a theory means returning a new `Theory`
with an axiom dropped, replaced, or added.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import sympy

Kind = Literal["law", "definition", "postulate", "conservation"]


@dataclass(frozen=True)
class Axiom:
    name: str
    lhs: object
    rhs: object
    kind: Kind = "law"
    confirmed: str = "everywhere"
    source: str = ""

    def residual(self):
        """The axiom as `expr == 0`, componentwise for vectors."""
        return sympy.Matrix(self.lhs) - sympy.Matrix(self.rhs) if _is_vector(self.lhs) else self.lhs - self.rhs

    def __str__(self) -> str:
        return f"{self.name}: {_show(self.lhs)} = {_show(self.rhs)}"


@dataclass(frozen=True)
class Theory:
    name: str
    axioms: tuple[Axiom, ...] = ()
    history: tuple[str, ...] = field(default_factory=tuple)

    def __getitem__(self, name: str) -> Axiom:
        for a in self.axioms:
            if a.name == name:
                return a
        raise KeyError(name)

    def with_axiom(self, axiom: Axiom, why: str) -> "Theory":
        return replace(self, axioms=self.axioms + (axiom,), history=self.history + (why,))

    def without(self, name: str, why: str) -> "Theory":
        self[name]
        return replace(self, axioms=tuple(a for a in self.axioms if a.name != name), history=self.history + (why,))

    def revised(self, axiom: Axiom, why: str) -> "Theory":
        self[axiom.name]
        axioms = tuple(axiom if a.name == axiom.name else a for a in self.axioms)
        return replace(self, axioms=axioms, history=self.history + (why,))


def _is_vector(x) -> bool:
    return isinstance(x, sympy.MatrixBase)


def _show(x) -> str:
    if _is_vector(x):
        return "[" + ", ".join(str(c) for c in x) + "]"
    return str(x)
