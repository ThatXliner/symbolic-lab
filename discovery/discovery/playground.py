"""Entry points for the browser playground: plain text in, plain text out.

`find_in_tables` runs the law search on tables the visitor typed.
`repair_theory` runs the contradiction search on a theory the visitor
assembled from the 1860 laws, with their own choice of observations.
"""

from __future__ import annotations

import re
import time

from . import maxwell
from .data import parse
from .laws import SearchStats, _row_sigma, find_laws
from .theory import Axiom, Theory

LIMITS = {"max_size": (3, 7), "max_ops": (1, 3)}


def find_in_tables(text: str, max_size: int = 6, max_z: float = 3.0) -> str:
    """Search for invariants in one table, or several separated by a line of `---`."""
    max_size = _clamp("max_size", max_size)
    tables = [parse(chunk, f"table {i + 1}") for i, chunk in enumerate(re.split(r"^-{3,}\s*$", text, flags=re.M))
              if chunk.strip()]
    if not tables:
        return "Paste a table first."
    ds = tables[0]
    for other in tables[1:]:
        ds = ds.concat(other, "pooled")
    if len(ds) < 3:
        return "A law needs at least three rows to be tested."
    t0 = time.perf_counter()
    stats = SearchStats()
    laws = find_laws(ds, max_size=max_size, max_z=max_z, stats=stats)
    names = list(ds.columns)
    out = [f"Searched {stats.formulas_built:,} formulas over {', '.join(names)}: {stats.distinct:,} distinct, "
           f"{stats.rejected_units:,} rejected for mixing units, {stats.rejected_tautology:,} tautologies."]
    if laws:
        out.append("")
        out.append(f"Invariants, best first (a law is a formula whose value is the same in every row, "
                   f"within {max_z:g} measurement errors):")
        for i, law in enumerate(laws, 1):
            out.append(f"  {i}. {law.pretty()}  =  {_value(law)}   "
                       f"worst row {law.max_z:.2f} errors off · {law.bits:.1f} bits")
        out.append("")
        out.append(f"Row by row for {laws[0].pretty()}:")
        out += _rows(ds, laws[0], names)
    else:
        out.append("")
        out.append(f"No formula up to size {max_size} is the same in every row within {max_z:g} measurement errors.")
    groups = list(dict.fromkeys(ds.groups or []))
    if len(groups) > 1:
        per = find_laws(ds, max_size=max_size, max_z=max_z, per_group=True)
        out.append("")
        if per:
            law = per[0]
            out.append(f"Constant within each group of {', '.join(groups)}, but different between them: {law.pretty()}.")
            out.append("Rule: an invariant that is constant within each group but not across groups becomes a property "
                       "of the group, a quantity no column measured.")
            for g, v in law.value_by_group.items():
                out.append(f"  K({g}) = {v:.6g} {si(law.dim)}")
            if len(groups) == 2:
                a, b = (law.value_by_group[g] for g in groups)
                out.append(f"  K({groups[0]}) / K({groups[1]}) = {a / b:.6g}")
        else:
            out.append(f"No formula up to size {max_size} is constant within each group of {', '.join(groups)}.")
    out.append("")
    out.append(f"{(time.perf_counter() - t0):.1f} s")
    return "\n".join(out)


def _value(law) -> str:
    if len(law.value_by_group) != 1:
        return "a different value per group"
    (v,) = law.value_by_group.values()
    return f"{v:.6g}" + ("" if law.dim.dimensionless else f" {si(law.dim)}")


def _rows(ds, law, names) -> list[str]:
    envs = [{n: ds.columns[n].values[i] for n in names} for i in range(len(ds))]
    values = [law.expr.evaluate(env) for env in envs]
    sigmas = [_row_sigma(law.expr, envs[i], ds, i, names, []) for i in range(len(ds))]
    (mean,) = law.value_by_group.values() if len(law.value_by_group) == 1 else (sum(values) / len(values),)
    width = max(len(label) for label in ds.labels)
    return [f"  {label:<{width}}  {v:<12.6g} {(v - mean) / s:+.2f} errors from the mean"
            for label, v, s in zip(ds.labels, values, sigmas)]


def si(dim) -> str:
    """Write a dimension in SI units, such as m³·s⁻²."""
    sup = str.maketrans("-0123456789/", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹ᐟ")
    parts = [u + ("" if e == 1 else str(e).translate(sup)) for u, e in zip(("kg", "m", "s", "A"), dim.exps) if e]
    return "·".join(parts)


def laws_1860() -> list[dict]:
    """The starting theory, for the page to list: name, the law in symbols, where confirmed, source."""
    return [{"name": a.name, "law": maxwell._law(a), "confirmed": a.confirmed, "source": a.source}
            for a in maxwell.theory_1860().axioms]


def observation_kinds() -> list[str]:
    """The observations grouped by kind: one checkbox per kind, not per vector component."""
    return list(dict.fromkeys(_kind(o) for o in maxwell.OBSERVATIONS))


def _kind(o) -> str:
    return re.sub(r" \([xyz] component\)$", "", o.name)


def repair_theory(laws: list[str], confirmed: dict[str, str], observed: list[str],
                  use_units: bool = True, max_ops: int = 2) -> str:
    """Find what the chosen laws forbid that was observed, then search for the one-term repair."""
    max_ops = _clamp("max_ops", max_ops)
    base = maxwell.theory_1860()
    theory = Theory(base.name, tuple(
        Axiom(a.name, a.lhs, a.rhs, a.kind, confirmed.get(a.name, a.confirmed), a.source)
        for a in base.axioms if a.name in laws))
    observations = tuple(o for o in maxwell.OBSERVATIONS if _kind(o) in observed)
    t0 = time.perf_counter()
    out = ["Theory:"]
    out += [f"  {a.name:<13} {maxwell._law(a)}   [confirmed {a.confirmed}]" for a in theory.axioms] or ["  (no laws)"]
    out.append("")
    found = maxwell.conflicts(theory, observations)
    if not found:
        out.append("No conflict: nothing these laws force to zero has been marked as observed.")
    else:
        seen = set()
        for c in found:
            if (c.axiom, _kind(c.observation)) not in seen:
                seen.add((c.axiom, _kind(c.observation)))
                out.append(f"Conflict: {c}.")
        conflict = found[0]
        s = maxwell.repair(theory, conflict, max_ops, use_units, observations)
        out.append("")
        out.append(f"Repairing the first conflict, in {conflict.axiom}:")
        for _, why in s.drops:
            out.append(f"  {why}")
        open_laws = [a.name for a in theory.axioms if a.confirmed != "everywhere"]
        out.append(f"  adding one term to a law not confirmed everywhere ({', '.join(open_laws) or 'none'}), "
                   f"terms with up to {max_ops} operators, units {'on' if use_units else 'off'}: {s.tried} candidates")
        out.append(f"    {s.wrong_units} have the wrong units, {s.not_conservative} would change the law where it was "
                   f"confirmed, {s.vacuous} empty the law, {s.no_fix} leave a conflict")
        for rep in s.repairs:
            out.append(f"    survivor: {rep}")
        if not s.repairs:
            out.append("    no one-term repair survives")
        if s.repairs:
            best = s.repairs[0]
            after = theory.revised(best.revised, str(best))
            left = maxwell.conflicts(after, observations)
            out.append("")
            out.append(f"Revised: {best.axiom}  {maxwell._law(after[best.axiom])}")
            out.append(f"Conflicts left: {len(left)}")
            theory = after
    out.append("")
    out.append("Waves f(x - v·t) this theory allows in empty space:")
    speeds = maxwell.wave_speeds(theory)
    out.append("  " + (", ".join(f"v = {maxwell.show(v)}" for v in speeds) if speeds else "none"))
    for v in speeds:
        value = v.subs(maxwell.eps0, 1 / (maxwell.WEBER_KOHLRAUSCH ** 2 * maxwell.mu0))
        if not value.free_symbols:
            out.append(f"  with Weber and Kohlrausch's 1856 measurement: v = {float(value):.4g} m/s; "
                       f"Fizeau measured light at {maxwell.FIZEAU:.4g} m/s in 1849")
    out.append("")
    out.append(f"{(time.perf_counter() - t0):.1f} s")
    return "\n".join(out)


def _clamp(key: str, value: int) -> int:
    lo, hi = LIMITS[key]
    return max(lo, min(hi, int(value)))

