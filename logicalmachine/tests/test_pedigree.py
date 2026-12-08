import unittest

from logicalmachine import World
from logicalmachine.builtins import PrologError
from logicalmachine.render import Style, render_numbers


def specs(world):
    return [pc.specs[i] for pc, i in world.numbers()]


class Pedigrees(unittest.TestCase):
    def test_a_beta_answers_its_mean(self):
        self.assertAlmostEqual(World.from_text("beta(3, 7)::x.").ask("P(x)").p, 0.3)

    def test_a_count_answers_its_posterior_mean_and_names_its_source(self):
        w = World.from_text("counts(71, 365, noaa_sf)::rain.")
        self.assertAlmostEqual(w.ask("P(rain)").p, 72 / 367)
        (s,) = specs(w)
        self.assertEqual((s.tag, s.source, s.worth), ("counted", "noaa_sf", 367))

    def test_a_discounted_count_is_worth_less(self):
        (s,) = specs(World.from_text("counts(71, 365, other_station, weight(0.3))::rain."))
        self.assertAlmostEqual(s.worth, 365 * 0.3 + 2)

    def test_a_counted_disjunction_shares_its_total(self):
        w = World.from_text("counts(41, 80, log)::car; counts(33, 80, log)::train; counts(6, 80, log)::bike.")
        self.assertAlmostEqual(w.ask("P(car)").p, 42 / 84)

    def test_a_counted_disjunction_must_name_one_total(self):
        with self.assertRaisesRegex(PrologError, r"<text>:1: .*same N"):
            World.from_text("counts(4, 10, log)::a; counts(3, 12, log)::b.")

    def test_a_counted_disjunction_cannot_count_more_than_its_total(self):
        with self.assertRaisesRegex(PrologError, "more than N"):
            World.from_text("counts(6, 10, log)::a; counts(5, 10, log)::b.")

    def test_between_is_a_90_percent_interval(self):
        (s,) = specs(World.from_text("between(0.3, 0.6)::x."))
        self.assertTrue(0.3 < s.point < 0.6)

    def test_the_header_sets_the_tag_of_bare_numbers(self):
        w = World.from_text("%% numbers: drafted\n0.4::x.\n")
        self.assertEqual(specs(w)[0].tag, "drafted")

    def test_bare_numbers_are_guesses_and_answer_as_before(self):
        w = World.from_text("0.25::rain. 0.5::wet :- rain.")
        self.assertEqual(w.ask("P(wet)").p, 0.125)
        self.assertEqual({s.tag for s in specs(w)}, {"guessed"})

    def test_the_commute_audit_lists_thirty_guessed_numbers(self):
        text = render_numbers(World.load("commute"), Style(False))
        self.assertTrue(text.startswith("30 numbers in 26 clauses  (30 guessed)"))
        self.assertIn("traffic_jam", text)
        self.assertIn("commute.lm:61", text)


if __name__ == "__main__":
    unittest.main()
