"""Physical dimensions as exponent vectors over the SI base quantities."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

BASE = ("M", "L", "T", "I")


@dataclass(frozen=True)
class Dim:
    exps: tuple[Fraction, ...] = (Fraction(0),) * len(BASE)

    @classmethod
    def of(cls, **powers: int | Fraction) -> "Dim":
        unknown = set(powers) - set(BASE)
        if unknown:
            raise ValueError(f"unknown base dimension(s) {sorted(unknown)}; use {BASE}")
        return cls(tuple(Fraction(powers.get(b, 0)) for b in BASE))

    def __mul__(self, other: "Dim") -> "Dim":
        return Dim(tuple(a + b for a, b in zip(self.exps, other.exps)))

    def __truediv__(self, other: "Dim") -> "Dim":
        return Dim(tuple(a - b for a, b in zip(self.exps, other.exps)))

    def __pow__(self, k: int | Fraction) -> "Dim":
        return Dim(tuple(a * Fraction(k) for a in self.exps))

    @property
    def dimensionless(self) -> bool:
        return not any(self.exps)

    def __str__(self) -> str:
        parts = []
        for b, e in zip(BASE, self.exps):
            if e == 1:
                parts.append(b)
            elif e:
                parts.append(f"{b}^{e}")
        return "·".join(parts) or "1"


ONE = Dim()
MASS, LENGTH, TIME, CURRENT = (Dim.of(**{b: 1}) for b in BASE)
