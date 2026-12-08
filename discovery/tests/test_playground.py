import unittest

from discovery import playground
from discovery.data import DATA_DIR


def table(name: str) -> str:
    return (DATA_DIR / f"{name}.csv").read_text()


class LawsFromTypedTables(unittest.TestCase):
    def test_pendulum_ignores_the_bobs_mass(self):
        out = playground.find_in_tables(table("pendulum"), max_size=5)
        self.assertIn("1. T**2/L", out)

    def test_pooled_tables_posit_a_property_of_each_group(self):
        out = playground.find_in_tables(table("planets") + "---\n" + table("galilean_moons"))
        self.assertIn("No formula up to size 6 is the same in every row", out)
        self.assertIn("K(Sun) / K(Jupiter) = 1047", out)

    def test_a_table_without_units_says_what_is_missing(self):
        with self.assertRaisesRegex(ValueError, "# units:"):
            playground.find_in_tables("x,y\n1,2\n2,4\n3,6")

    def test_an_unknown_unit_lists_the_known_ones(self):
        with self.assertRaisesRegex(ValueError, "unknown unit.*furlong.*known: 1, m"):
            playground.find_in_tables("# units: x=furlong\nx\n1\n2\n3")


class RepairAChosenTheory(unittest.TestCase):
    def setUp(self):
        self.laws = [law["name"] for law in playground.laws_1860()]
        self.confirmed = {law["name"]: law["confirmed"] for law in playground.laws_1860()}

    def test_without_the_charging_capacitor_there_is_nothing_to_repair_and_no_waves(self):
        observed = [o for o in playground.observation_kinds() if not o.startswith("charge density")]
        out = playground.repair_theory(self.laws, self.confirmed, observed)
        self.assertIn("No conflict", out)
        self.assertIn("Waves f(x - v·t) this theory allows in empty space:\n  none", out)

    def test_as_maxwell_had_it_the_repair_predicts_light(self):
        out = playground.repair_theory(self.laws, self.confirmed, playground.observation_kinds())
        self.assertIn("survivor: add ε0·μ0·∂t E to the right side of ampere", out)
        self.assertIn("v = 3.107e+08 m/s", out)


if __name__ == "__main__":
    unittest.main()
