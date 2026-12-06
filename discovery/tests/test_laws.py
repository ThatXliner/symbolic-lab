import math
import random
import unittest

import sympy

from discovery import kepler
from discovery.data import Column, Dataset
from discovery.laws import Expr, equivalent_invariant, find_laws, var
from discovery.units import LENGTH, MASS, ONE, TIME, Dim


def table(rows: int, seed: int = 1, **cols) -> Dataset:
    """Columns as name=(dim, fn(rng, i) -> value, relative precision)."""
    rng = random.Random(seed)
    values = {n: [] for n in cols}
    for i in range(rows):
        row = {}
        for n, (_, fn, _) in cols.items():
            row[n] = fn(rng, i, row)
            values[n].append(row[n])
    columns = {n: Column(n, d, values[n], [abs(x) * rel for x in values[n]]) for n, (d, _, rel) in cols.items()}
    return Dataset("synthetic", columns, [str(i) for i in range(rows)])


def noisy(x, rng, rel):
    return x * (1 + rng.uniform(-rel, rel))


class KeplerRung(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = kepler.run()

    def test_finds_keplers_third_law_first(self):
        self.assertTrue(self.report.rediscovered)

    def test_the_law_also_holds_for_jupiters_moons(self):
        a, T = sympy.symbols("a T", positive=True)
        self.assertTrue(equivalent_invariant(self.report.moons[0].expr, kepler.KEPLER_III, {"a": a, "T": T}))

    def test_one_constant_cannot_fit_planets_and_moons(self):
        self.assertEqual(self.report.pooled, [])

    def test_per_primary_constants_track_the_sun_to_jupiter_mass_ratio(self):
        self.assertAlmostEqual(self.report.mass_ratio / 1047.35, 1.0, delta=0.01)

    def test_modern_precision_breaks_the_approximate_law(self):
        self.assertEqual(self.report.modern, [])


class Generality(unittest.TestCase):
    def test_boyles_law_with_a_distractor(self):
        pressure = Dim.of(M=1, L=-1, T=-2)
        ds = table(
            8,
            V=(LENGTH ** 3, lambda r, i, row: 0.001 * (1 + i), 1e-4),
            P=(pressure, lambda r, i, row: noisy(2500.0 / row["V"], r, 1e-4), 1e-4),
            m=(MASS, lambda r, i, row: r.uniform(1, 3), 1e-4),
        )
        laws = find_laws(ds, max_size=5)
        P, V = sympy.symbols("P V", positive=True)
        self.assertTrue(equivalent_invariant(laws[0].expr, P * V, {"P": P, "V": V, "m": sympy.Symbol("m", positive=True)}))

    def test_pendulum_period_squared_over_length(self):
        ds = table(
            7,
            L=(LENGTH, lambda r, i, row: 0.2 + 0.3 * i, 1e-4),
            T=(TIME, lambda r, i, row: noisy(2 * math.pi * math.sqrt(row["L"] / 9.81), r, 1e-5), 1e-4),
        )
        L, T = sympy.symbols("L T", positive=True)
        self.assertTrue(equivalent_invariant(find_laws(ds, max_size=5)[0].expr, T**2 / L, {"L": L, "T": T}))

    def test_random_columns_have_no_law(self):
        ds = table(
            8,
            x=(LENGTH, lambda r, i, row: r.uniform(1, 10), 1e-3),
            y=(TIME, lambda r, i, row: r.uniform(1, 10), 1e-3),
            z=(ONE, lambda r, i, row: r.uniform(1, 10), 1e-3),
        )
        self.assertEqual(find_laws(ds, max_size=6), [])

    def test_a_constant_sum_of_unlike_units_is_not_a_law(self):
        ds = table(
            8,
            x=(LENGTH, lambda r, i, row: 1.0 + i, 1e-6),
            y=(TIME, lambda r, i, row: 20.0 - row["x"], 1e-6),
        )
        self.assertEqual(find_laws(ds, max_size=5), [])


class Equivalence(unittest.TestCase):
    def test_powers_and_reciprocals_state_the_same_law(self):
        a, T = sympy.symbols("a T", positive=True)
        sym = {"a": a, "T": T}
        root_form = Expr("/", (var("T"), Expr("*", (var("a"), Expr("sqrt", (var("a"),))))))
        self.assertTrue(equivalent_invariant(root_form, a**3 / T**2, sym))
        wrong = Expr("/", (Expr("sq", (var("a"),)), var("T")))
        self.assertFalse(equivalent_invariant(wrong, a**3 / T**2, sym))


if __name__ == "__main__":
    unittest.main()
