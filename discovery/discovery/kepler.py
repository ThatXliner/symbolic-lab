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
    modern_outlier: tuple[str, float, float] | None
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
    symbols = {"a": a, "T": T, **{n: sympy.Symbol(n, positive=True) for n in planets.columns if n not in "aT"}}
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
    modern_table = load("planets_modern")
    modern = find_laws(modern_table, max_size=max_size, columns=["a", "T"])
    outlier = _worst_row(modern_table, planet_laws[0]) if planet_laws and not modern else None
    return KeplerReport(planet_laws, stats, rediscovered, moon_laws, pooled, per_primary, modern, outlier, theory)


def _worst_row(ds, law: Law) -> tuple[str, float, float]:
    """The row farthest from the law's mean value: (label, percent off, measurement errors off)."""
    from .laws import _row_sigma
    names = list(ds.columns)
    envs = [{n: ds.columns[n].values[i] for n in names} for i in range(len(ds))]
    values = [law.expr.evaluate(env) for env in envs]
    sigmas = [_row_sigma(law.expr, envs[i], ds, i, names, []) for i in range(len(ds))]
    mean = sorted(values)[len(values) // 2]
    i = max(range(len(ds)), key=lambda j: abs(values[j] - mean) / sigmas[j])
    return ds.labels[i], 100 * (values[i] / mean - 1), (values[i] - mean) / sigmas[i]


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
        out.append("Rule applied: an invariant that is constant within each group but not across groups becomes "
                   "a property of the group. New quantity: K(primary), a property of the body being orbited.")
        out.append(f"K(Sun) / K(Jupiter) = {r.mass_ratio:.1f}. This number uses modern distances in AU and km, "
                   "which nobody had in 1610.")
        out.append("  For comparison: Newton identified K with G·M/4π², and the Sun is about 1047 times as massive as Jupiter.")
    out.append("")
    out.append("At modern precision: " + (
        "the law still holds." if r.modern else
        "no single value of the law fits the six planets."
        + (f" The worst is {r.modern_outlier[0]}, {r.modern_outlier[1]:+.3f}% from the median, "
           f"{r.modern_outlier[2]:+.0f} measurement errors." if r.modern_outlier else "")))
    out.append("")
    out.append("Theory after this rung:")
    out += [f"  {ax}" for ax in r.theory.axioms]
    out += [f"  - {h}" for h in r.theory.history]
    return "\n".join(out)
