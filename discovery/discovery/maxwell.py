"""Rung 2: the displacement current, found by repairing a contradiction.

The starting theory is electromagnetism as it stood around 1860: Gauss's law,
no magnetic monopoles, Faraday's law, Ampère's law for steady currents, and
conservation of charge. Nothing in it mentions a displacement current, and the
term grammar has no special building block for one.

The engine looks for consequences that clash with what is observed, then
searches for the smallest change to an axiom that removes the clash without
disturbing any axiom where it has been confirmed.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import sympy

from .fields import COORDS, Quantity, curl, dim_of, div, dt, grad, reduce_modulo, static, t, x
from .theory import Axiom, Theory
from .units import Dim

QUANTITIES = {
    "E": Quantity("E", Dim.of(M=1, L=1, T=-3, I=-1), vector=True),
    "B": Quantity("B", Dim.of(M=1, T=-2, I=-1), vector=True),
    "J": Quantity("J", Dim.of(I=1, L=-2), vector=True),
    "rho": Quantity("rho", Dim.of(I=1, T=1, L=-3)),
    "epsilon0": Quantity("epsilon0", Dim.of(M=-1, L=-3, T=4, I=2), constant=True),
    "mu0": Quantity("mu0", Dim.of(M=1, L=1, T=-2, I=-2), constant=True),
}
E, B, J, rho = (QUANTITIES[n].value for n in ("E", "B", "J", "rho"))
eps0, mu0 = QUANTITIES["epsilon0"].value, QUANTITIES["mu0"].value
CONSTANTS = (eps0, mu0)

WEBER_KOHLRAUSCH = 3.1074e8
FIZEAU = 3.14858e8


def theory_1860() -> Theory:
    return Theory("electromagnetism, about 1860", (
        Axiom("gauss", div(E), rho / eps0, confirmed="static", source="Coulomb's law, electrostatics"),
        Axiom("no_monopoles", div(B), sympy.Integer(0), source="no isolated magnetic poles are ever seen"),
        Axiom("faraday", curl(E), -dt(B), source="induction by changing magnetic fields, 1831"),
        Axiom("ampere", curl(B), mu0 * J, confirmed="static", source="forces between steady currents, 1826"),
        Axiom("conservation", div(J) + dt(rho), sympy.Integer(0), kind="conservation",
              source="charge on a capacitor plate changes exactly as current flows in"),
    ))


@dataclass(frozen=True)
class Observation:
    """A quantity that has been seen to be nonzero."""
    name: str
    expr: object


OBSERVATIONS = (
    Observation("charge density changes while a capacitor charges", dt(rho)),
    Observation("current flows into and out of regions of a circuit", div(J)),
    *(Observation(f"currents flow ({c} component)", J[i]) for i, c in enumerate("xyz")),
    *(Observation(f"magnetic fields change, which is how induction works ({c} component)", dt(B[i])) for i, c in enumerate("xyz")),
    *(Observation(f"electric fields change when charges move ({c} component)", dt(E[i])) for i, c in enumerate("xyz")),
)


@dataclass
class Conflict:
    axiom: str
    consequence: object
    observation: Observation
    vector: bool

    def __str__(self) -> str:
        how = (f"taking the divergence of {self.axiom} and reducing with the other laws gives" if self.vector
               else f"{self.axiom}, reduced with the other laws, says")
        return f"{how} {show(self.consequence)} = 0, but {self.observation.name}"


def _scalar_equations(theory: Theory) -> list:
    eqs = []
    for ax in theory.axioms:
        r = ax.residual()
        if not isinstance(r, sympy.MatrixBase):
            eqs += [r, dt(r)]
    return eqs


def consequence(theory: Theory, axiom: Axiom):
    """What a law forces to be zero once the theory's other scalar laws are used.

    For a scalar law that is the law itself. For a vector law it is the law's
    divergence, its integrability condition.
    """
    others = Theory(theory.name, tuple(a for a in theory.axioms if a.name != axiom.name))
    r = axiom.residual()
    return reduce_modulo(div(r) if isinstance(r, sympy.MatrixBase) else r, _scalar_equations(others))


def conflicts(theory: Theory, observations=OBSERVATIONS) -> list[Conflict]:
    """Laws that force something to zero which has been seen to be nonzero."""
    found = []
    for ax in theory.axioms:
        forced = consequence(theory, ax)
        if forced == 0:
            continue
        for obs in observations:
            ratio = sympy.simplify(forced / obs.expr)
            if ratio != 0 and not ratio.atoms(sympy.Function, sympy.Derivative):
                found.append(Conflict(ax.name, forced, obs, isinstance(ax.residual(), sympy.MatrixBase)))
    return found


@dataclass
class Term:
    expr: object
    text: str
    size: int


def term_grammar(max_ops: int = 2, vector: bool = True) -> list[Term]:
    """Every vector (or scalar) term built from the theory's fields with up to max_ops operators."""
    vectors = [Term(E, "E", 1), Term(B, "B", 1), Term(J, "J", 1)]
    scalars = [Term(rho, "rho", 1)]
    all_vectors, all_scalars = list(vectors), list(scalars)
    for _ in range(max_ops):
        new_v, new_s = [], []
        for v in vectors:
            new_v += [Term(dt(v.expr), f"∂t {v.text}", v.size + 1), Term(curl(v.expr), f"curl {v.text}", v.size + 1)]
            new_s.append(Term(div(v.expr), f"div {v.text}", v.size + 1))
        for s in scalars:
            new_s.append(Term(dt(s.expr), f"∂t {s.text}", s.size + 1))
            new_v.append(Term(grad(s.expr), f"grad {s.text}", s.size + 1))
        vectors, scalars = new_v, new_s
        all_vectors += new_v
        all_scalars += new_s
    return all_vectors if vector else all_scalars


def unit_coefficient(term_dim: Dim, target: Dim, span: int = 2):
    """The product of the theory's constants that gives term the target's units, if any."""
    for p, q in itertools.product(range(-span, span + 1), repeat=2):
        c = eps0**p * mu0**q
        if term_dim * QUANTITIES["epsilon0"].dim ** p * QUANTITIES["mu0"].dim ** q == target:
            return c
    return None


@dataclass
class Repair:
    axiom: str
    term: str
    size: int
    coefficient: object
    revised: Axiom

    def __str__(self) -> str:
        return f"add {show(self.coefficient)}·{self.term} to the right side of {self.axiom}"


@dataclass
class RepairSearch:
    tried: int = 0
    wrong_units: int = 0
    not_conservative: int = 0
    vacuous: int = 0
    no_fix: int = 0
    repairs: list[Repair] = field(default_factory=list)
    drops: list[tuple[str, str]] = field(default_factory=list)


def repair(theory: Theory, conflict: Conflict, max_ops: int = 2, use_units: bool = True,
           observations=OBSERVATIONS) -> RepairSearch:
    """Search for the smallest change to one axiom that removes the conflict.

    A revision may only change an axiom outside the regime where it was
    confirmed, so the new term must vanish there. It must keep the units right,
    must not make the axiom say nothing, and must make the conflicting
    consequence vanish identically.

    With use_units=False the term may carry a brand-new constant of any units,
    so dimensional analysis prunes nothing and the consistency requirement
    alone has to pick the term and fix the constant's value.
    """
    out = RepairSearch()
    for ax in theory.axioms:
        where = "everywhere" if ax.confirmed == "everywhere" else f"in the {ax.confirmed} case"
        if not conflicts(theory.without(ax.name, "probe"), observations):
            allowed = ax.confirmed == "nowhere"
            out.drops.append((ax.name, f"dropping {ax.name} removes the conflict, but a revision must leave a law "
                                       f"unchanged where it was confirmed, and {ax.name} was confirmed {where}: "
                                       + ("allowed" if allowed else "rejected")))
    k = sympy.Symbol("k")
    for ax in theory.axioms:
        if ax.confirmed == "everywhere":
            continue
        is_vector = isinstance(ax.rhs, sympy.MatrixBase)
        target = dim_of(ax.lhs, QUANTITIES)
        for term in term_grammar(max_ops, vector=is_vector):
            out.tried += 1
            coeff = unit_coefficient(dim_of(term.expr, QUANTITIES), target) if use_units else sympy.Integer(1)
            if coeff is None:
                out.wrong_units += 1
                continue
            if static(term.expr) != (sympy.zeros(3, 1) if is_vector else 0):
                out.not_conservative += 1
                continue
            revised = Axiom(ax.name, ax.lhs, ax.rhs + k * coeff * term.expr, confirmed=ax.confirmed,
                            source=ax.source + "; generalized to remove a contradiction")
            if all(sympy.simplify(c) == 0 for c in _components(revised.residual())):
                out.vacuous += 1
                continue
            consequence = _conflict_measure(theory.revised(revised, "probe"), conflict)
            solutions = sympy.solve(sympy.Poly(consequence, *consequence.atoms(sympy.Derivative)).coeffs(), k, dict=True) \
                if consequence != 0 else []
            if not solutions or solutions[0].get(k, 0) == 0:
                out.no_fix += 1
                continue
            value = solutions[0][k]
            fixed = Axiom(ax.name, ax.lhs, ax.rhs + value * coeff * term.expr, confirmed=ax.confirmed, source=revised.source)
            if conflicts(theory.revised(fixed, "probe"), observations):
                out.no_fix += 1
                continue
            out.repairs.append(Repair(ax.name, term.text, term.size, value * coeff, fixed))
    out.repairs.sort(key=lambda r: r.size)
    return out


def _components(r):
    return list(r) if isinstance(r, sympy.MatrixBase) else [r]


def _conflict_measure(theory: Theory, conflict: Conflict):
    return consequence(theory, theory[conflict.axiom])


def wave_speeds(theory: Theory) -> list:
    """Speeds v at which a disturbance of any shape f(x - v t) can travel through empty space."""
    f = sympy.Function("f")
    v = sympy.Symbol("v", positive=True)
    amps = sympy.symbols("e1 e2 e3 b1 b2 b3")
    wave = f(x - v * t)
    fields = {
        **{QUANTITIES["E"].value[i]: amps[i] * wave for i in range(3)},
        **{QUANTITIES["B"].value[i]: amps[3 + i] * wave for i in range(3)},
        **{QUANTITIES["J"].value[i]: 0 for i in range(3)},
        rho: 0,
    }
    equations = []
    for ax in theory.axioms:
        r = ax.residual()
        for comp in (r if isinstance(r, sympy.MatrixBase) else [r]):
            e = sympy.simplify(comp.subs(fields).doit())
            if e != 0:
                equations += sympy.Poly(sympy.expand(e), *e.atoms(sympy.Subs, sympy.Derivative, sympy.Function)).coeffs() \
                    if e.atoms(sympy.Subs, sympy.Derivative, sympy.Function) else [e]
    speeds = set()
    for sol in sympy.solve(equations, list(amps) + [v], dict=True):
        if v in sol and any(sol.get(a, a) != 0 for a in amps[:3]):
            speeds.add(sympy.simplify(sol[v]))
    return sorted(speeds, key=str)


@dataclass
class MaxwellReport:
    before: Theory
    conflicts_before: list[Conflict]
    search: RepairSearch
    search_without_units: RepairSearch
    search_all_static: RepairSearch
    after: Theory
    conflicts_after: list[Conflict]
    waves_before: list
    waves_after: list

    @property
    def predicted_speed(self) -> float | None:
        if not self.waves_after:
            return None
        value = self.waves_after[0].subs(eps0 * mu0, 1 / WEBER_KOHLRAUSCH**2)
        return float(value.subs(eps0, 1 / (WEBER_KOHLRAUSCH**2 * mu0)))


def run(max_ops: int = 2) -> MaxwellReport:
    before = theory_1860()
    found = conflicts(before)
    search = repair(before, found[0], max_ops) if found else RepairSearch()
    blind = repair(before, found[0], max_ops, use_units=False) if found else RepairSearch()
    all_static = Theory(before.name, tuple(Axiom(a.name, a.lhs, a.rhs, a.kind, "static", a.source) for a in before.axioms))
    unlabeled = repair(all_static, found[0], max_ops, use_units=False) if found else RepairSearch()
    after = before
    if search.repairs:
        best = search.repairs[0]
        after = before.revised(best.revised, str(best))
    return MaxwellReport(before, found, search, blind, unlabeled, after, conflicts(after), wave_speeds(before), wave_speeds(after))


def render(r: MaxwellReport) -> str:
    out = ["Rung 2: the displacement current", "", "Starting theory (about 1860):"]
    out += [f"  {a.name:<13} {_law(a)}   [{a.source}]" for a in r.before.axioms]
    out.append("")
    if not r.conflicts_before:
        out.append("No conflict found.")
        return "\n".join(out)
    for c in r.conflicts_before:
        out.append(f"Conflict: {c}.")
    s = r.search
    out.append("")
    out.append("Repairs considered:")
    for _, why in s.drops:
        out.append(f"  {why}")
    out.append(f"  adding a term to a law confirmed only in statics (gauss, ampere): {s.tried} candidates; "
               f"{s.wrong_units} have the wrong units, {s.not_conservative} would change the confirmed static case, "
               f"{s.vacuous} empty the law, {s.no_fix} leave the conflict")
    for rep in s.repairs:
        out.append(f"  {rep}: removes the conflict")
    b = r.search_without_units
    out.append(f"  the same search with units switched off, letting each term carry a new constant of any units: "
               f"{b.tried} candidates; {b.not_conservative} would change the confirmed static case, "
               f"{b.vacuous} empty the law, {b.no_fix} leave the conflict")
    for rep in b.repairs:
        out.append(f"    survivor: {rep}")
    u = r.search_all_static
    out.append(f"  with units off and every law open to revision outside statics: {u.tried} candidates; "
               f"{u.not_conservative} would change the static case, {u.no_fix} leave a conflict, "
               f"{len(u.repairs)} {'survives' if len(u.repairs) == 1 else 'survive'}")
    for rep in u.repairs:
        out.append(f"    survivor: {rep}")
    if len(u.repairs) > len(s.repairs):
        out.append("    so the record of where each law was confirmed is what decides between them")
    elif u.repairs:
        out.append("    so the observations, not the record of where each law was confirmed, decide the repair")
    out.append("")
    if s.repairs:
        out.append(f"Revised: {_law(r.after[s.repairs[0].axiom])}")
        out.append(f"Conflicts left: {len(r.conflicts_after)}")
    out.append("")
    out.append("Prediction check, waves f(x - v·t) in empty space:")
    out.append(f"  before the repair: {', '.join(map(str, r.waves_before)) or 'none'}")
    out.append(f"  after the repair:  v = {', '.join(map(show, r.waves_after)) or 'none'}")
    if r.predicted_speed:
        out.append(f"  with 1/sqrt(epsilon0·mu0) from Weber and Kohlrausch's 1856 electrical measurement, as converted by Maxwell in 1862: "
                   f"v = {r.predicted_speed:.4g} m/s")
        out.append(f"  Fizeau's 1849 optical measurement of the speed of light: {FIZEAU:.4g} m/s "
                   f"({abs(r.predicted_speed / FIZEAU - 1) * 100:.1f}% apart)")
    return "\n".join(out)


def show(e) -> str:
    text = str(e).replace("(x, y, z, t)", "").replace("_", "").replace("epsilon0", "ε0").replace("mu0", "μ0")
    text = re.sub(r"Derivative\((\w+), ([\w, ]+)\)", lambda m: "".join(f"∂{v.strip()}" for v in m.group(2).split(",")) + " " + m.group(1), text)
    return text.replace("rho", "ρ").replace("*", "·")


def _law(a: Axiom) -> str:
    short = show
    if isinstance(a.lhs, sympy.MatrixBase):
        return " ; ".join(f"{short(l)} = {short(r)}" for l, r in zip(a.lhs, a.rhs))
    return f"{short(a.lhs)} = {short(a.rhs)}"
