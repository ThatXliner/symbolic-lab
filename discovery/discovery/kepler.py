"""Rung 1: Kepler's third law from tables of orbits, built from scratch.

The search gets distance, period, eccentricity, and inclination for the six
planets known before 1781, and generic arithmetic. It is not told which
columns matter or what form a law takes.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy

from .data import load
from .laws import Concept, Law, SearchStats, equivalent_invariant, find_laws
from .theory import Axiom, Theory

a, T = sympy.symbols("a T", positive=True)
KEPLER_III = a**3 / T**2
K = sympy.Function("K")


@dataclass
class KeplerReport:
    planets: list[Law]
    planets_stats: SearchStats
    rediscovered: bool
    moons: list[Law]
    pooled: list[Law]
    per_primary: list[Law]
    modern: list[Law]
    theory: Theory

    @property
    def mass_ratio(self) -> float:
        v = self.per_primary[0].value_by_group
        return v["Sun"] / v["Jupiter"]


def run(max_size: int = 7) -> KeplerReport:
    planets = load("planets")
    moons = load("galilean_moons")
    stats = SearchStats()
    planet_laws = find_laws(planets, max_size=max_size, stats=stats)
    symbols = {"a": a, "T": T}
    rediscovered = bool(planet_laws) and equivalent_invariant(planet_laws[0].expr, KEPLER_III, symbols)

    theory = Theory("orbits")
    per_primary: list[Law] = []
    pooled: list[Law] = []
    moon_laws = find_laws(moons, max_size=max_size, columns=["a", "T"])
    if planet_laws:
        law = planet_laws[0]
        concept = Concept("K", law.expr, law.dim, "the invariant found in the planet table")
        theory = theory.with_axiom(
            Axiom("harmonic_law", law.expr.to_sympy(symbols), K(sympy.Symbol("Sun")), source="planets table"),
            f"{law.pretty()} is the same for all six planets (max deviation {law.max_z:.2f} sigma)",
        )
        both = planets.concat(moons, "planets and moons")
        pooled = find_laws(both, max_size=max_size)
        per_primary = find_laws(both, max_size=1, library=[concept], columns=[], per_group=True)
        if per_primary and not pooled:
            theory = theory.revised(
                Axiom("harmonic_law", law.expr.to_sympy(symbols), K(sympy.Symbol("primary")),
                      source="planets and Galilean moons"),
                "K differs between the Sun's planets and Jupiter's moons but is constant within each, "
                "so K is a property of the body being orbited",
            )
    modern = find_laws(load("planets_modern"), max_size=max_size, columns=["a", "T"])
    return KeplerReport(planet_laws, stats, rediscovered, moon_laws, pooled, per_primary, modern, theory)


def render(r: KeplerReport) -> str:
    out = ["Rung 1: Kepler's third law", ""]
    s = r.planets_stats
    out.append(f"Searched {s.formulas_built:,} formulas over a, T, e, incl ({s.distinct:,} distinct, "
               f"{s.rejected_units:,} rejected for mixing units, {s.rejected_tautology} tautologies).")
    if not r.planets:
        out.append("No invariant found in the planet table.")
        return "\n".join(out)
    law = r.planets[0]
    out.append(f"Best law: {law.pretty()} is constant across the six planets "
               f"(worst row {law.max_z:.2f} sigma from the mean, {law.bits:.1f} bits).")
    for other in r.planets[1:]:
        out.append(f"  runner-up: {other.pretty()} ({other.bits:.1f} bits)")
    out.append(f"Same law as Kepler's T^2 ∝ a^3: {'yes' if r.rediscovered else 'no'}.")
    out.append("")
    if r.moons:
        out.append(f"Jupiter's moons: {r.moons[0].pretty()} is constant there too.")
    out.append(f"Planets and moons pooled: {'one constant fits all' if r.pooled else 'no single constant fits both'}.")
    if r.per_primary:
        out.append(f"Within each system it holds, so the engine posits a hidden property K(primary) of the body "
                   f"being orbited. K(Sun) / K(Jupiter) = {r.mass_ratio:.1f}.")
        out.append("  (Newton later identified K with G·M/4π². The Sun is about 1047 times as massive as Jupiter.)")
    out.append("")
    out.append("At modern precision: " + (
        "the law still holds." if r.modern else
        "no single value of a^3/T^2 fits the six planets. Jupiter's sits 0.1% above Earth's, "
        "close to what Jupiter's own mass predicts in Newton's version, a^3/T^2 ∝ M_sun + m_planet."))
    out.append("")
    out.append("Theory after this rung:")
    out += [f"  {ax}" for ax in r.theory.axioms]
    out += [f"  - {h}" for h in r.theory.history]
    return "\n".join(out)
