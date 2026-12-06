"""Engine bugs found while writing the everyday world packs.

Each test is a minimal reproducer and fails until the engine is fixed.
"""

from __future__ import annotations

import unittest

from logicalmachine import World

REACH = """
node(1). node(2). node(3). node(4). node(5). node(6).
0.5::e(X, Y) :- node(X), node(Y), X < Y.
r(1).
r(Y) :- r(X), e(X, Y).
"""


class TestEngineBugsEveryday(unittest.TestCase):
    def test_sampler_handles_left_recursion(self):
        # Exact (and brute force over the 15 edges) gives 0.884979248046875.
        # The sampler returns about 0.50 for both r(6) and r(3): only the
        # direct edge from 1 counts, as if the recursive call r(X) with X
        # unbound were cut by the ancestor check. Silent wrong number.
        w = World.from_text(REACH)
        exact = w.p("r(6)")
        self.assertAlmostEqual(exact, 0.884979248046875, places=12)
        est = w.ask("P(r(6))", method="sample", samples=20000, seed=1).estimate
        self.assertLess(abs(est.p - exact), 4 * est.stderr, f"sampled {est.p}, exact {exact}")

    def test_why_survives_the_bdd_budget(self):
        # `P(r(6))` falls back to sampling when the BDD is too big, but
        # `why P(r(6))` lets a raw BudgetExceeded escape to the caller.
        w = World.from_text(REACH, max_bdd_nodes=50)
        self.assertEqual(w.ask("P(r(6))").estimate.method, "sampling")
        ans = w.ask("why P(r(6))")
        self.assertIsNotNone(ans.estimate)

    def test_story_omits_choices_whose_condition_failed(self):
        # The "most likely story" lists both `0.9::x :- r` and `0.8::x :- \+ r`
        # as having fired, though r is false in that story. In commute.lm this
        # shows "take(train) (when \+ rain)" next to "rain", and
        # "leave_early (when important_meeting, ...)" while the proof says
        # "not leave_early".
        w = World.from_text("0.3::r.\n0.9::x :- r.\n0.8::x :- \\+ r.\n")
        exp = w.explain("why P(x)")
        picked = {g.clause.text(): i for g, i in exp.world}
        self.assertIsNone(picked["0.3::r"])
        self.assertIsNone(picked.get("0.9::x :- r"), picked)

    def test_do_on_one_head_of_an_annotated_disjunction(self):
        # Design question more than a crash: do(a) on one head of
        # `0.5::a; 0.5::b` leaves b possible, so "a and b" both hold. In
        # weather.lm, P(weather(6, rainy) | do(weather(5, sunny))) is 0.266
        # instead of the transition probability 0.1, because Saturday can be
        # sunny (forced) and rainy (drawn) at once. Either do() should set the
        # whole choice, or the docs should warn against it.
        w = World.from_text("0.5::a; 0.5::b.")
        self.assertAlmostEqual(w.p("b | do(a)"), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
