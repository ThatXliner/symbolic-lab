"""BDD operations checked against truth tables on random formulas."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from logicalmachine.bdd import BDD, FALSE, TRUE, BudgetExceeded


def rand_formula(rng, nvars, depth):
    """A random formula as nested tuples: ("v", i) | ("not", f) | ("and"|"or", f, g)."""
    if depth == 0 or rng.random() < 0.25:
        return ("v", rng.randrange(nvars))
    op = rng.choice(["and", "or", "not"])
    if op == "not":
        return ("not", rand_formula(rng, nvars, depth - 1))
    return (op, rand_formula(rng, nvars, depth - 1), rand_formula(rng, nvars, depth - 1))


def truth(f, env) -> bool:
    tag = f[0]
    if tag == "v":
        return env[f[1]]
    if tag == "not":
        return not truth(f[1], env)
    if tag == "and":
        return truth(f[1], env) and truth(f[2], env)
    return truth(f[1], env) or truth(f[2], env)


def build(bdd, f, nodes):
    tag = f[0]
    if tag == "v":
        return bdd.var_node(nodes[f[1]])
    if tag == "not":
        return bdd.neg(build(bdd, f[1], nodes))
    a, b = build(bdd, f[1], nodes), build(bdd, f[2], nodes)
    return bdd.conj(a, b) if tag == "and" else bdd.disj(a, b)


def brute(f, probs, extra=None):
    """(P(f), most probable satisfying assignment and its probability)."""
    total = 0.0
    best = (0.0, None)
    for env in itertools.product([False, True], repeat=len(probs)):
        if extra and not all(env[v] == val for v, val in extra.items()):
            continue
        w = math.prod(p if x else 1 - p for x, p in zip(env, probs))
        if truth(f, env):
            total += w
            if w > best[0]:
                best = (w, env)
    return total, best


class RandomFormulas(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(2024)

    def fresh(self, nvars):
        bdd = BDD()
        probs = [round(self.rng.uniform(0.01, 0.99), 3) for _ in range(nvars)]
        nodes = [bdd.new_var(p) for p in probs]
        return bdd, probs, nodes

    def test_wmc_matches_truth_table(self):
        for i in range(300):
            nvars = self.rng.randint(1, 8)
            bdd, probs, nodes = self.fresh(nvars)
            f = rand_formula(self.rng, nvars, 6)
            u = build(bdd, f, nodes)
            with self.subTest(i=i, f=f):
                self.assertAlmostEqual(bdd.wmc(u), brute(f, probs)[0], delta=1e-12)

    def test_canonical(self):
        """Equivalent formulas get the same node; tautologies and contradictions collapse."""
        for i in range(200):
            nvars = self.rng.randint(1, 6)
            bdd, probs, nodes = self.fresh(nvars)
            f = rand_formula(self.rng, nvars, 5)
            u = build(bdd, f, nodes)
            with self.subTest(i=i):
                self.assertEqual(bdd.neg(bdd.neg(u)), u)
                self.assertEqual(bdd.disj(u, bdd.neg(u)), TRUE)
                self.assertEqual(bdd.conj(u, bdd.neg(u)), FALSE)
                g = ("not", ("or", ("not", f), ("not", f)))  # De Morgan of f AND f
                self.assertEqual(build(bdd, g, nodes), u)

    def test_restrict(self):
        for i in range(150):
            nvars = self.rng.randint(1, 7)
            bdd, probs, nodes = self.fresh(nvars)
            f = rand_formula(self.rng, nvars, 5)
            u = build(bdd, f, nodes)
            v = self.rng.randrange(nvars)
            val = self.rng.random() < 0.5
            r = bdd.restrict(u, nodes[v], val)
            conditioned = list(probs)
            conditioned[v] = 1.0 if val else 0.0
            with self.subTest(i=i):
                self.assertAlmostEqual(bdd.wmc(r), brute(f, conditioned)[0], delta=1e-12)
                self.assertNotIn(nodes[v], bdd.support(r))

    def test_most_probable(self):
        for i in range(200):
            nvars = self.rng.randint(1, 7)
            bdd, probs, nodes = self.fresh(nvars)
            f = rand_formula(self.rng, nvars, 5)
            u = build(bdd, f, nodes)
            _, (best_w, best_env) = brute(f, probs)
            got = bdd.most_probable(u)
            with self.subTest(i=i, f=f):
                if best_env is None:
                    self.assertIsNone(got)
                    continue
                p, assign = got
                self.assertAlmostEqual(p, best_w, delta=1e-12)
                env = tuple(assign[nodes[k]] for k in range(nvars))
                self.assertTrue(truth(f, env), "returned assignment must satisfy the formula")
                w = math.prod(q if x else 1 - q for x, q in zip(env, probs))
                self.assertAlmostEqual(w, best_w, delta=1e-12)

    def test_support_and_size(self):
        bdd, probs, nodes = self.fresh(4)
        a, b, c = (bdd.var_node(n) for n in nodes[:3])
        u = bdd.disj(bdd.conj(a, b), bdd.conj(a, bdd.neg(b)))  # == a
        self.assertEqual(u, a)
        self.assertEqual(bdd.support(u), {nodes[0]})
        self.assertEqual(bdd.size(TRUE), 1)
        self.assertEqual(bdd.size(a), 3)
        self.assertEqual(bdd.support(bdd.conj(a, c)), {nodes[0], nodes[2]})


class EdgeCases(unittest.TestCase):
    def test_constants(self):
        bdd = BDD()
        self.assertEqual(bdd.wmc(TRUE), 1.0)
        self.assertEqual(bdd.wmc(FALSE), 0.0)
        self.assertEqual(bdd.neg(TRUE), FALSE)
        self.assertEqual(bdd.conj_all([]), TRUE)
        self.assertEqual(bdd.disj_all([]), FALSE)
        self.assertIsNone(bdd.most_probable(FALSE))
        self.assertEqual(bdd.most_probable(TRUE)[0], 1.0)

    def test_extreme_weights(self):
        bdd = BDD()
        x = bdd.var_node(bdd.new_var(1.0))
        y = bdd.var_node(bdd.new_var(0.0))
        self.assertEqual(bdd.wmc(x), 1.0)
        self.assertEqual(bdd.wmc(y), 0.0)
        self.assertEqual(bdd.wmc(bdd.conj(x, y)), 0.0)
        self.assertIsNone(bdd.most_probable(bdd.conj(x, y)))
        p, assign = bdd.most_probable(bdd.disj(x, y))
        self.assertEqual(p, 1.0)

    def test_deep_chain_wmc(self):
        """WMC is iterative, so a long chain does not overflow the Python stack."""
        bdd = BDD()
        n = 5000
        nodes = [bdd.new_var(0.999) for _ in range(n)]
        u = TRUE
        for v in reversed(nodes):
            u = bdd.mk(v, FALSE, u)
        self.assertAlmostEqual(bdd.wmc(u), 0.999 ** n, delta=1e-12)
        p, _ = bdd.most_probable(u)
        self.assertAlmostEqual(p, 0.999 ** n, delta=1e-12)

    def test_budget(self):
        bdd = BDD(max_nodes=50)
        nodes = [bdd.new_var(0.5) for _ in range(40)]
        with self.assertRaises(BudgetExceeded):
            u = FALSE
            # x0 x20 + x1 x21 + ... : exponential under the natural order
            for i in range(20):
                u = bdd.disj(u, bdd.conj(bdd.var_node(nodes[i]), bdd.var_node(nodes[i + 20])))


if __name__ == "__main__":
    unittest.main()
