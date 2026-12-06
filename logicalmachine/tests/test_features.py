"""Learning, random selection, tabling, interventions on multi-valued choices, budgets."""

from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

from logicalmachine import World
from logicalmachine.learn import learn, learned_clauses, parse_examples

ROOT = Path(__file__).resolve().parent.parent


class TestLearning(unittest.TestCase):
    def test_coin_is_the_frequency(self):
        w = World.from_text("t(0.5)::heads.")
        ex = parse_examples("\n---\n".join(["heads."] * 7 + ["not heads."] * 3))
        learn(w, ex)
        self.assertAlmostEqual(w.p("heads"), 0.7, places=9)
        self.assertEqual(learned_clauses(w), ["0.7::heads."])

    def test_hidden_cause_is_recovered(self):
        # patients.txt was sampled from examples/learning/truth.lm; flu is never observed
        w = World.load(ROOT / "examples/learning/model.lm")
        ex = parse_examples((ROOT / "examples/learning/patients.txt").read_text())
        res = learn(w, ex, iterations=2000)
        self.assertTrue(res.converged)
        truth = World.load(ROOT / "examples/learning/truth.lm")
        for q in ("flu", "fever | flu", "cough | not flu", "fatigue | flu"):
            self.assertAlmostEqual(w.p(q), truth.p(q), delta=0.04, msg=q)
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(res.log_likelihood, res.log_likelihood[1:])),
                        "EM never decreases the likelihood")

    def test_evidence_syntax(self):
        ex = parse_examples("evidence(a, true).\nevidence(b, false).\n---\nnot c.\n\\+ d.")
        self.assertEqual([[(str(t), v) for t, v in e] for e in ex], [[("a", True), ("b", False)], [("c", False), ("d", False)]])

    def test_needs_learnable_parameters(self):
        with self.assertRaises(ValueError):
            learn(World.from_text("0.5::a."), parse_examples("a."))


class TestSelect(unittest.TestCase):
    PROG = """
    die(D, V) :- select_uniform(D, [1,2,3,4,5,6], V).
    sum(S) :- die(a, X), die(b, Y), S is X + Y.
    loaded(V) :- select_weighted(loaded, [1, 1, 1, 1, 1, 5], [1,2,3,4,5,6], V).
    """

    def test_dice(self):
        w = World.from_text(self.PROG)
        self.assertAlmostEqual(w.p("sum(7)"), 1 / 6, places=12)
        self.assertAlmostEqual(w.p("die(a, 6) | sum(10)"), 1 / 3, places=12)
        self.assertAlmostEqual(w.p("loaded(6)"), 0.5, places=12)

    def test_same_id_is_the_same_choice(self):
        w = World.from_text(self.PROG)
        self.assertAlmostEqual(w.p("(die(a, 3), die(a, 4))"), 0.0, places=12)

    def test_sampling_agrees(self):
        w = World.from_text(self.PROG)
        est = w.ask("sample P(sum(7))", samples=20000, seed=3).estimate
        self.assertLess(abs(est.p - 1 / 6), 4 * est.stderr)

    def test_birthday_falls_back_to_sampling(self):
        w = World.from_text("""
        :- table days/1.
        days(Ds) :- numlist(1, 365, Ds).
        person(P) :- between(1, 23, P).
        bday(P, D) :- person(P), days(Ds), select_uniform(bday(P), Ds, D).
        shared :- person(A), person(B), A < B, bday(A, D), bday(B, D).
        """, exact_time_budget=1.0, sample_time_budget=3.0)
        est = w.ask("P(shared)", seed=0).estimate
        exact = 1 - math.prod((365 - i) / 365 for i in range(23))
        self.assertEqual(est.method, "sampling")
        self.assertIn("switched to sampling", est.note)
        self.assertLess(abs(est.p - exact), 4 * est.stderr + 0.01)


class TestTabling(unittest.TestCase):
    def test_tabled_predicate_is_memoized(self):
        w = World.from_text("""
        :- table fib/2.
        fib(0, 0). fib(1, 1).
        fib(N, F) :- N > 1, A is N - 1, B is N - 2, fib(A, FA), fib(B, FB), F is FA + FB.
        """)
        self.assertEqual([s["F"] for s in w.solve("fib(200, F)")], [280571172992510140037611932413038677189525])


class TestInterventions(unittest.TestCase):
    def test_do_one_option_sets_the_whole_choice(self):
        w = World.from_text("0.2::a; 0.3::b; 0.5::c.")
        self.assertEqual(w.p("b | do(a)"), 0.0)
        self.assertEqual(w.p("a | do(a)"), 1.0)
        self.assertAlmostEqual(w.p("b | do(not a)"), 0.3, places=12)

    def test_markov_chain_intervention(self):
        w = World.from_text("""
        0.5::w(0, sun); 0.5::w(0, rain).
        0.8::w(T, sun); 0.2::w(T, rain) :- between(1, 3, T), P is T - 1, w(P, sun).
        0.4::w(T, sun); 0.6::w(T, rain) :- between(1, 3, T), P is T - 1, w(P, rain).
        """)
        self.assertAlmostEqual(w.p("w(2, rain) | do(w(1, sun))"), 0.2, places=12)
        self.assertAlmostEqual(w.p("w(0, rain) | do(w(1, sun))"), 0.5, places=12)


class TestCli(unittest.TestCase):
    def run_cli(self, *args) -> str:
        r = subprocess.run([sys.executable, "-m", "logicalmachine", "--no-color", *args],
                           capture_output=True, text=True, cwd=ROOT, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def test_ask(self):
        out = self.run_cli("ask", "-w", "alarm", "P(burglary | calls(john), calls(mary))")
        self.assertIn("0.2842", out)

    def test_run_problog_style(self):
        out = self.run_cli("run", "logicalmachine/worlds/alarm.lm")
        self.assertIn("burglary:", out)

    def test_learn(self):
        out = self.run_cli("learn", "examples/learning/model.lm", "examples/learning/patients.txt")
        self.assertIn("::flu.", out)

    def test_worlds_and_tour(self):
        self.assertIn("commute", self.run_cli("worlds"))
        self.assertIn("P(", self.run_cli("tour", "sprinkler"))

    def test_english(self):
        out = self.run_cli("ask", "-w", "sprinkler", "how likely is it that the grass is wet?")
        self.assertIn("I read that as", out)


class TestEnglishRegressions(unittest.TestCase):
    def test_who_question_with_condition(self):
        from logicalmachine import nl
        w = World.load("alarm")
        for text, want in [
            ("who calls if there is a burglary?", "P(calls(P) | burglary)"),
            ("which person calls?", "P(calls(P))"),
        ]:
            self.assertEqual(nl.translate(text, w).question.notation(), want, text)


if __name__ == "__main__":
    unittest.main()
