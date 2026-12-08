import unittest

from logicalmachine import World
from logicalmachine.infer import Compiler
from logicalmachine.question import parse_question
from logicalmachine.spread import NoSpread, _tie_of, draw_numbers, spread


def recompiled(world, question: str, draws: int, seed: int) -> list[float]:
    """P(q | e) under each draw, by setting the numbers and compiling a fresh BDD."""
    q = parse_question(question)
    comp = Compiler(world.choices, world.max_bdd_nodes)
    world._compile(q, comp)
    result = spread(world, question, draws=draws, seed=seed, keep_draws=True)
    draws = result.draws
    drawn = draw_numbers(result.ties, draws, seed)
    saved = {k: list(g.probs) for k, g in world.choices.items()}
    ties = {key: _tie_of(world, key, True) for key in comp.group_vars}
    out = []
    try:
        for s in range(draws):
            for key, tie in ties.items():
                if tie in drawn:
                    world.choices[key].probs[:] = drawn[tie][s]
            fresh = Compiler(world.choices, world.max_bdd_nodes)
            fq, fe, _ = world._compile(q, fresh)
            out.append(fresh.bdd.wmc(fresh.bdd.conj(fq, fe)) / fresh.bdd.wmc(fe))
    finally:
        for k, probs in saved.items():
            world.choices[k].probs[:] = probs
    return out, result.values


class Ranges(unittest.TestCase):
    def test_one_batched_pass_equals_recompiling_for_every_draw(self):
        for name, question in [("sprinkler", "P(rain | wet_grass)"), ("alarm", "P(alarm)"),
                               ("smokers", "P(smokes(ann) | smokes(cal))")]:
            slow, fast = recompiled(World.load(name), question, 200, seed=3)
            for a, b in zip(slow, fast):
                self.assertAlmostEqual(a, b, delta=1e-9, msg=f"{name} {question}")

    def test_the_commute_range_matches_the_plans_prototype(self):
        # The prototype printed 12% to 52%; at 2,000 draws the top end moves about ±0.02 with the seed.
        s = spread(World.load("commute"), "P(late | take(car))")
        self.assertAlmostEqual(s.point, 0.2989, delta=5e-5)
        self.assertAlmostEqual(s.lo, 0.12, delta=0.015)
        self.assertAlmostEqual(s.hi, 0.52, delta=0.03)
        self.assertEqual(s.tags, {"guessed": 25})

    def test_tied_numbers_spread_wider_than_independent_ones(self):
        w = World.load("smokers")
        tied = spread(w, "P(smokes(ann))")
        untied = spread(w, "P(smokes(ann))", tied=False)
        self.assertGreater(tied.hi - tied.lo, untied.hi - untied.lo)

    def test_counted_numbers_narrow_the_range(self):
        guessed = spread(World.from_text("0.2::rain. 0.9::wet :- rain."), "P(wet)")
        counted = spread(World.from_text("counts(73, 365, log)::rain. counts(90, 100, log)::wet :- rain."), "P(wet)")
        self.assertLess(counted.hi - counted.lo, (guessed.hi - guessed.lo) / 4)
        self.assertEqual(counted.tags, {"counted": 2})

    def test_rare_evidence_under_vague_numbers_is_refused_not_guessed(self):
        with self.assertRaisesRegex(NoSpread, "effective draws"):
            spread(World.load("alarm"), "P(burglary | calls(john), calls(mary))")

    def test_a_fixed_number_adds_no_spread(self):
        s = spread(World.from_text("1.0::a. 0.5::b :- a."), "P(b)")
        self.assertLess(s.lo, 0.5)
        self.assertEqual(s.tags, {"guessed": 2})


if __name__ == "__main__":
    unittest.main()
