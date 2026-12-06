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
        self.assertEqual(M.consequence(M.theory_1860(), M.theory_1860()["faraday"]), 0)

    def test_dropping_ampere_clears_the_conflict_but_is_rejected(self):
        self.assertEqual([name for name, _ in self.report.search.drops], ["ampere"])
        self.assertTrue(self.report.search.drops[0][1].endswith("rejected"))

    def test_a_scalar_law_that_forbids_an_observed_change_is_a_conflict(self):
        theory = M.theory_1860()
        no_flow = theory.revised(M.Axiom("conservation", M.div(M.J), sympy.Integer(0)), "probe")
        self.assertIn("conservation", {c.axiom for c in M.conflicts(no_flow)})

    def test_without_units_or_regime_labels_the_repair_is_still_unique(self):
        [repair] = self.report.search_all_static.repairs
        self.assertEqual((repair.axiom, repair.term, repair.coefficient), ("ampere", "∂t E", M.eps0 * M.mu0))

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
