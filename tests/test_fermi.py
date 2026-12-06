import math
import unittest

from logicalmachine import fermi
from logicalmachine.fermi import EvalError, ParseError, evaluate, render


def one(expr, samples=4000, seed=1):
    return evaluate(f"x = {expr}", samples, seed)["x"]


class PointArithmetic(unittest.TestCase):
    def check(self, expr, expected):
        q = one(expr, samples=10)
        self.assertEqual(q.stats.median, q.stats.mean)
        self.assertAlmostEqual(q.stats.median, expected)

    def test_operators_and_precedence(self):
        self.check("2 + 3 * 4", 14)
        self.check("(2 + 3) * 4", 20)
        self.check("10 - 4 - 3", 3)
        self.check("100 / 10 / 5", 2)
        self.check("-2 ^ 2", -4)
        self.check("2 ^ 3 ^ 2", 512)
        self.check("2 ^ -1", 0.5)

    def test_suffixes(self):
        self.check("2.7M", 2.7e6)
        self.check("3k", 3000)
        self.check("1.5B", 1.5e9)
        self.check("2T", 2e12)
        self.check("15%", 0.15)
        self.check("1e-3", 0.001)
        self.check("1/30", 1 / 30)

    def test_functions(self):
        self.check("min(3, 1, 2)", 1)
        self.check("max(3, 1, 2)", 3)
        self.check("sqrt(16)", 4)
        self.check("log(exp(2))", 2)
        self.check("log10(1000)", 3)
        self.check("abs(-5)", 5)

    def test_references_reuse_one_draw(self):
        r = evaluate("a = 2 to 3\nb = a - a", 500, 0)
        self.assertEqual(r["b"].stats.p95, 0)
        r = evaluate("b = (2 to 3) - (2 to 3)", 500, 0)
        self.assertGreater(r["b"].stats.sd, 0.1)


class Distributions(unittest.TestCase):
    def test_interval_is_a_90_percent_ci_lognormal(self):
        q = one("10 to 1000", samples=20000)
        self.assertAlmostEqual(q.stats.p5, 10, delta=0.5)
        self.assertAlmostEqual(q.stats.p95, 1000, delta=60)
        self.assertAlmostEqual(q.stats.median, 100, delta=6)  # geometric mean
        self.assertGreater(q.stats.mean, q.stats.median)

    def test_interval_with_nonpositive_end_is_normal(self):
        q = one("-10 to 30", samples=20000)
        self.assertAlmostEqual(q.stats.p5, -10, delta=0.8)
        self.assertAlmostEqual(q.stats.p95, 30, delta=0.8)
        self.assertAlmostEqual(q.stats.mean, 10, delta=0.5)

    def test_lognormal_call_matches_interval(self):
        q = one("lognormal(5, 50)", samples=20000)
        self.assertAlmostEqual(q.stats.p5, 5, delta=0.3)
        self.assertAlmostEqual(q.stats.p95, 50, delta=3)

    def test_other_distributions(self):
        self.assertAlmostEqual(one("normal(10, 2)", 20000).stats.mean, 10, delta=0.1)
        self.assertAlmostEqual(one("uniform(0, 4)", 20000).stats.mean, 2, delta=0.1)
        self.assertAlmostEqual(one("beta(2, 6)", 20000).stats.mean, 0.25, delta=0.01)
        self.assertAlmostEqual(one("poisson(4)", 20000).stats.mean, 4, delta=0.1)
        self.assertAlmostEqual(one("poisson(100)", 20000).stats.sd, 10, delta=0.5)
        self.assertAlmostEqual(one("bernoulli(30%)", 20000).stats.mean, 0.3, delta=0.02)
        self.assertAlmostEqual(one("triangular(0, 1, 5)", 20000).stats.mean, 2, delta=0.05)

    def test_invalid_parameters_raise_with_line(self):
        for bad in ("5 to 5", "10 to 2", "normal(0, -1)", "bernoulli(2)", "lognormal(-1, 5)", "uniform(3, 1)"):
            with self.assertRaises(EvalError, msg=bad) as ctx:
                evaluate(f"# header\nx = {bad}")
            self.assertEqual(ctx.exception.line, 2)


class Probability(unittest.TestCase):
    def test_normal_tail(self):
        r = evaluate("P(normal(0, 1) > 1.645)", 20000, 0)
        p = r.probabilities[0]
        self.assertAlmostEqual(p.p, 0.05, delta=0.01)
        self.assertAlmostEqual(p.se, math.sqrt(0.05 * 0.95 / 20000), delta=0.0005)
        self.assertEqual(p.hits, round(p.p * p.n))

    def test_conditions_and_names(self):
        r = evaluate("x = uniform(0, 10)\nP(x > 5 and x < 8)\nP(not x < 5)\nq = P(x < 2)\nq * 10", 20000, 3)
        self.assertAlmostEqual(r.probabilities[0].p, 0.3, delta=0.02)
        self.assertAlmostEqual(r.probabilities[1].p, 0.5, delta=0.02)
        self.assertAlmostEqual(r["q"].p, 0.2, delta=0.02)
        self.assertAlmostEqual(r.quantities[-1].stats.median, r["q"].p * 10)

    def test_certain_and_impossible_still_have_error_bar(self):
        r = evaluate("P(1 > 2)\nP(1 < 2)", 1000, 0)
        self.assertEqual([p.p for p in r.probabilities], [0.0, 1.0])
        self.assertTrue(all(p.se > 0 for p in r.probabilities))

    def test_p_needs_a_condition(self):
        with self.assertRaises(EvalError):
            evaluate("P(normal(5, 1))")

    def test_mean_median_summaries(self):
        r = evaluate("x = normal(7, 1)\nm = mean(x)\nP(x > m)", 20000, 0)
        self.assertAlmostEqual(r["m"].stats.median, 7, delta=0.05)
        self.assertAlmostEqual(r.probabilities[0].p, 0.5, delta=0.02)


class Determinism(unittest.TestCase):
    TEXT = "a = 1 to 10\nb = normal(5, 2)\nc = a * b\nP(c > 20)"

    def test_same_seed_same_result(self):
        r1, r2 = evaluate(self.TEXT, 1000, 7), evaluate(self.TEXT, 1000, 7)
        self.assertEqual(r1["c"].samples, r2["c"].samples)
        self.assertEqual(render(r1), render(r2))

    def test_different_seed_differs(self):
        self.assertNotEqual(evaluate(self.TEXT, 1000, 1)["c"].samples, evaluate(self.TEXT, 1000, 2)["c"].samples)


class Sensitivity(unittest.TestCase):
    def test_dominant_input_ranks_first_with_right_sign(self):
        r = evaluate("big = 1 to 100\nsmall = 9 to 11\nnoise = 1 to 2\nout = big * small / noise^0.01", 5000, 0)
        names = [s.name for s in r.sensitivity]
        self.assertEqual(r.target, "out")
        self.assertEqual(names[0], "big")
        self.assertGreater(r.sensitivity[0].rank_corr, 0.9)
        self.assertAlmostEqual(sum(s.share for s in r.sensitivity), 1.0)

    def test_negative_driver(self):
        r = evaluate("a = 1 to 10\nb = 10 - a", 3000, 0)
        self.assertLess(r.sensitivity[0].rank_corr, -0.99)

    def test_point_values_are_not_inputs(self):
        r = evaluate("k = 5\nx = 1 to 2\ny = x * k", 500, 0)
        self.assertEqual([s.name for s in r.sensitivity], ["x"])

    def test_probability_target(self):
        r = evaluate("x = normal(0, 1)\nnoise = normal(0, 1)\nP(x > 0.5)", 5000, 0)
        self.assertEqual(r.sensitivity[0].name, "x")


class Errors(unittest.TestCase):
    def parse_error(self, text):
        with self.assertRaises(ParseError) as ctx:
            evaluate(text)
        return ctx.exception

    def test_line_and_column(self):
        e = self.parse_error("a = 1\n\n# note\nb = 2 +\n")
        self.assertEqual((e.line, e.col), (4, 8))
        self.assertTrue(str(e).startswith("line 4, col 8:"))

    def test_assorted_parse_errors(self):
        cases = {
            "x = (1 + 2": "')'",
            "x = 3 $ 4": "unexpected character",
            "x = 5kg": "suffix",
            "x = foo(1)": "unknown function",
            "x = normal(1)": "argument",
            "x = a = 3": "==",
            "x = 1 < 2 < 3": "chained",
            "to = 3": "reserved",
            "x = 1 2": "unexpected",
            "x =": "expected a value",
        }
        for text, fragment in cases.items():
            e = self.parse_error("ok = 1\n" + text)
            self.assertEqual(e.line, 2, text)
            self.assertIn(fragment, str(e), text)

    def test_eval_errors_carry_line(self):
        with self.assertRaises(EvalError) as ctx:
            evaluate("a = 1\nb = a + nope")
        self.assertEqual(ctx.exception.line, 2)
        self.assertIn("nope", str(ctx.exception))
        with self.assertRaises(EvalError) as ctx:
            evaluate("a = 1\na = 2")
        self.assertEqual(ctx.exception.line, 2)
        with self.assertRaises(EvalError) as ctx:
            evaluate("\n\nx = 1 / 0")
        self.assertEqual(ctx.exception.line, 3)

    def test_undefined_samples_become_nan_and_are_counted(self):
        q = evaluate("x = sqrt(normal(0, 1))", 2000, 0)["x"]
        self.assertGreater(q.invalid, 700)
        self.assertLess(q.invalid, 1300)
        self.assertTrue(q.stats.p5 >= 0)

    def test_no_eval_of_python(self):
        for evil in ("__import__('os').system('true')", "x.__class__", "[1]"):
            with self.assertRaises(FermiErrorBase):
                evaluate("x = 1\ny = " + evil)


FermiErrorBase = fermi.FermiError


class Rendering(unittest.TestCase):
    def test_render_contents_and_color_flag(self):
        r = evaluate("a = 2 to 3\nb = a * 10\nP(b > 25)", 2000, 0)
        plain = render(r, color=False)
        self.assertNotIn("\033", plain)
        self.assertIn("median", plain)
        self.assertIn("P(b > 25)", plain)
        self.assertIn("MC std error", plain)
        self.assertIn("What drives", plain)
        self.assertIn("\033[", render(r, color=True))
        self.assertTrue(any(c in plain for c in "▁▂▃▄▅▆▇█"))
        ascii_out = render(r, color=False, ascii=True)
        self.assertFalse(any(c in ascii_out for c in "▁▂▃▄▅▆▇█"))

    def test_number_format(self):
        self.assertEqual(fermi.fmt_num(2_700_000), "2.7M")
        self.assertEqual(fermi.fmt_num(999_900), "1M")
        self.assertEqual(fermi.fmt_num(0.0575), "0.0575")
        self.assertEqual(fermi.fmt_num(-3400), "-3.4k")


class Examples(unittest.TestCase):
    def test_every_example_runs_and_is_marked_illustrative(self):
        files = fermi.list_estimates()
        self.assertGreaterEqual(len(files), 4)
        for path in files:
            with self.subTest(path.name):
                text = path.read_text()
                self.assertIn("illustrative", text.lower())
                r = fermi.evaluate_file(path, 2000, 0)
                self.assertTrue(r.items)
                render(r, color=False)

    def test_piano_tuners_is_in_a_sane_range(self):
        r = fermi.evaluate_file(fermi.ESTIMATES_DIR / "piano_tuners.fermi", 10000, 0)
        self.assertTrue(50 < r["tuners"].stats.median < 250)


if __name__ == "__main__":
    unittest.main()
