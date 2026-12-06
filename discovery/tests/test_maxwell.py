import unittest

import sympy

from discovery import maxwell as M
from discovery.fields import curl, dt


class MaxwellRung(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = M.run(max_ops=3)

    def test_the_1860_theory_has_no_displacement_term(self):
        self.assertFalse(M.theory_1860()["ampere"].rhs.atoms(sympy.Derivative))

    def test_finds_that_ampere_forbids_charge_from_changing(self):
        [conflict] = self.report.conflicts_before
        self.assertEqual(conflict.axiom, "ampere")
        self.assertEqual(sympy.simplify(conflict.consequence / dt(M.rho)), M.mu0)

    def test_faradays_law_is_not_flagged(self):
        self.assertEqual(M.integrability(M.theory_1860(), M.theory_1860()["faraday"]), 0)

    def test_dropping_a_confirmed_law_is_rejected(self):
        self.assertEqual({name for name, _ in self.report.search.drops}, {"ampere", "conservation"})
        self.assertEqual(self.report.after["conservation"], M.theory_1860()["conservation"])

    def test_the_only_repair_is_maxwells_displacement_current(self):
        [repair] = self.report.search.repairs
        expected = curl(M.B) - M.mu0 * M.J - M.mu0 * M.eps0 * dt(M.E)
        self.assertEqual(repair.axiom, "ampere")
        self.assertEqual(sympy.simplify(repair.revised.residual() - expected), sympy.zeros(3, 1))

    def test_consistency_alone_fixes_the_term_and_its_constant(self):
        blind = self.report.search_without_units
        self.assertGreater(blind.no_fix, 50)
        [repair] = blind.repairs
        self.assertEqual(repair.term, "∂t E")
        self.assertEqual(repair.coefficient, M.eps0 * M.mu0)

    def test_the_repaired_theory_is_consistent(self):
        self.assertEqual(self.report.conflicts_after, [])

    def test_only_the_repaired_theory_carries_waves_at_the_speed_of_light(self):
        self.assertEqual(self.report.waves_before, [])
        self.assertEqual(self.report.waves_after, [1 / sympy.sqrt(M.eps0 * M.mu0)])
        self.assertAlmostEqual(self.report.predicted_speed / M.FIZEAU, 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
