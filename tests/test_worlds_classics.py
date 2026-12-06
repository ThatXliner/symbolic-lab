"""Bundled classic world packs, checked against answers derived independently.

Each expected number comes from a closed form or from brute-force enumeration
written here in plain Python, never from the engine itself.
"""

import itertools
import unittest
from fractions import Fraction as F
from math import prod

from logicalmachine import World
from logicalmachine.world import WORLDS_DIR

EXACT = 1e-9
PACKS = ["alarm", "sprinkler", "puzzles", "medical", "simpson", "genetics", "smokers"]


def worlds(variables):
    """Every joint assignment of independent variables, with its weight.

    ``variables`` maps a name to a probability (a Bernoulli variable) or to a
    dict {value: probability} (a categorical one).
    """
    names = list(variables)
    domains = []
    for n in names:
        v = variables[n]
        domains.append(list(v.items()) if isinstance(v, dict) else [(True, v), (False, 1 - v)])
    for combo in itertools.product(*domains):
        yield {n: val for n, (val, _) in zip(names, combo)}, prod(p for _, p in combo)


def conditional(variables, query, evidence=lambda u: True):
    """P(query | evidence), both functions of the noise assignment."""
    num = den = 0.0
    for u, w in worlds(variables):
        if evidence(u):
            den += w
            if query(u):
                num += w
    return num / den


def load(name):
    return World.load(WORLDS_DIR / f"{name}.lm")


def header(name):
    lines = (WORLDS_DIR / f"{name}.lm").read_text().splitlines()
    out = {"title": [], "about": [], "try": []}
    for line in lines:
        if not line.startswith("%%"):
            break
        key, _, value = line[2:].strip().partition(":")
        out[key.strip()].append(value.strip())
    return out


class PackConventions(unittest.TestCase):
    def test_headers_and_try_lines_run(self):
        for name in PACKS:
            with self.subTest(pack=name):
                h = header(name)
                self.assertEqual(len(h["title"]), 1)
                self.assertEqual(len(h["about"]), 1)
                self.assertTrue(3 <= len(h["try"]) <= 6, h["try"])
                w = load(name)
                for q in h["try"]:
                    ans = w.ask(q)
                    if ans.distribution is not None:
                        self.assertTrue(ans.distribution, q)
                        self.assertTrue(all(0 <= e.p <= 1 for _, e in ans.distribution), q)
                    else:
                        self.assertTrue(0 <= ans.p <= 1, q)

    def test_describe_facts_exist(self):
        for name in PACKS:
            with self.subTest(pack=name):
                self.assertGreaterEqual(len(load(name).descriptions()), 3)

    def test_declared_queries_run(self):
        for name in PACKS:
            with self.subTest(pack=name):
                for _, est in load(name).queries():
                    self.assertEqual(est.method, "exact")


class Alarm(unittest.TestCase):
    NOISE = {
        "b": 0.001, "e": 0.002,
        "a_be": 0.95, "a_b": 0.94, "a_e": 0.29, "a_none": 0.001,
        "j_a": 0.90, "j_na": 0.05, "m_a": 0.70, "m_na": 0.01,
    }

    @staticmethod
    def network(u, burglary=None):
        b = u["b"] if burglary is None else burglary
        e = u["e"]
        a = (u["a_be"] if b and e else u["a_b"] if b else u["a_e"] if e else u["a_none"])
        j = u["j_a"] if a else u["j_na"]
        m = u["m_a"] if a else u["m_na"]
        return {"b": b, "e": e, "a": a, "j": j, "m": m}

    def setUp(self):
        self.w = load("alarm")

    def test_burglary_given_both_call(self):
        # Russell & Norvig's worked answer is 0.284; the exact sum over E, A:
        # P(b,j,m)  = 0.001 * sum_e P(e) sum_a P(a|b,e) P(j|a) P(m|a)
        # P(~b,j,m) = 0.999 * ...    ratio 0.00059224 / (0.00059224 + 0.0014919)
        r = lambda u: self.network(u)
        expected = conditional(self.NOISE, lambda u: r(u)["b"], lambda u: r(u)["j"] and r(u)["m"])
        got = self.w.p("burglary | calls(john), calls(mary)")
        self.assertAlmostEqual(got, expected, delta=EXACT)
        self.assertAlmostEqual(got, 0.284, delta=5e-4)

    def test_earthquake_explains_away(self):
        r = lambda u: self.network(u)
        expected = conditional(self.NOISE, lambda u: r(u)["b"], lambda u: r(u)["j"] and r(u)["m"] and u["e"])
        self.assertAlmostEqual(self.w.p("burglary | calls(john), calls(mary), earthquake"), expected, delta=EXACT)

    def test_do_alarm_cuts_the_causes(self):
        # Forcing the alarm: Mary calls with P(m | a) = 0.7, and the alarm
        # no longer says anything about burglary.
        self.assertAlmostEqual(self.w.p("calls(mary) | do(alarm)"), 0.7, delta=EXACT)
        self.assertAlmostEqual(self.w.p("burglary | do(alarm)"), 0.001, delta=EXACT)

    def test_counterfactual_no_burglary(self):
        # Twin network: same noise, burglary forced false in the second copy.
        expected = conditional(
            self.NOISE,
            lambda u: self.network(u, burglary=False)["j"],
            lambda u: self.network(u)["b"] and self.network(u)["j"],
        )
        self.assertAlmostEqual(self.w.p("calls(john) @ not burglary | burglary, calls(john)"), expected, delta=EXACT)

    def test_call_distribution(self):
        # P(a | b) = 0.002*0.95 + 0.998*0.94 = 0.94002
        pa = 0.002 * 0.95 + 0.998 * 0.94
        dist = {str(a): e.p for a, e in self.w.ask("P(calls(P) | burglary)").distribution}
        self.assertAlmostEqual(dist["calls(john)"], pa * 0.9 + (1 - pa) * 0.05, delta=EXACT)
        self.assertAlmostEqual(dist["calls(mary)"], pa * 0.7 + (1 - pa) * 0.01, delta=EXACT)


class Sprinkler(unittest.TestCase):
    def setUp(self):
        self.w = load("sprinkler")

    def test_textbook_posteriors(self):
        # Murphy: P(S | W) = 0.2781 / 0.6471 = 0.4298, P(R | W) = 0.4581 / 0.6471 = 0.7079.
        # P(W) = sum_c P(c) sum_s,r P(s|c) P(r|c) P(w|s,r)
        #      = 0.5 * (0.1*0.8*0.99 + 0.1*0.2*0.9 + 0.9*0.8*0.9 + 0)
        #      + 0.5 * (0.5*0.2*0.99 + 0.5*0.8*0.9 + 0.5*0.2*0.9 + 0) = 0.6471
        pw = 0.5 * (0.1 * 0.8 * 0.99 + 0.1 * 0.2 * 0.9 + 0.9 * 0.8 * 0.9) + 0.5 * (
            0.5 * 0.2 * 0.99 + 0.5 * 0.8 * 0.9 + 0.5 * 0.2 * 0.9)
        psw = 0.5 * (0.1 * 0.8 * 0.99 + 0.1 * 0.2 * 0.9) + 0.5 * (0.5 * 0.2 * 0.99 + 0.5 * 0.8 * 0.9)
        prw = 0.5 * (0.1 * 0.8 * 0.99 + 0.9 * 0.8 * 0.9) + 0.5 * (0.5 * 0.2 * 0.99 + 0.5 * 0.2 * 0.9)
        self.assertAlmostEqual(pw, 0.6471, delta=EXACT)
        self.assertAlmostEqual(self.w.p("sprinkler | wet_grass"), psw / pw, delta=EXACT)
        self.assertAlmostEqual(self.w.p("rain | wet_grass"), prw / pw, delta=EXACT)

    def test_seeing_is_not_doing(self):
        # P(r | s) = P(s, r) / P(s) = (0.5*0.1*0.8 + 0.5*0.5*0.2) / (0.5*0.1 + 0.5*0.5) = 0.09 / 0.3
        self.assertAlmostEqual(self.w.p("rain | sprinkler"), 0.3, delta=EXACT)
        # Intervening leaves rain at its prior 0.5*0.8 + 0.5*0.2.
        self.assertAlmostEqual(self.w.p("rain | do(sprinkler)"), 0.5, delta=EXACT)
        # P(w | do(~s)) = P(r) * 0.9
        self.assertAlmostEqual(self.w.p("wet_grass | do(not sprinkler)"), 0.45, delta=EXACT)

    def test_counterfactual_sprinkler_off(self):
        # Given s and w: P(r | s) = 0.3 and P(w | s) = 0.9 + 0.1 * 0.3 * 0.9 = 0.927.
        # Had s been off, w needs r and the rain coin: 0.3 * 0.9 = 0.27 (w held anyway).
        self.assertAlmostEqual(self.w.p("wet_grass @ not sprinkler | wet_grass, sprinkler"), 0.27 / 0.927,
                               delta=EXACT)


class Puzzles(unittest.TestCase):
    def setUp(self):
        self.w = load("puzzles")

    def test_monty_hall(self):
        self.assertAlmostEqual(self.w.p("win_by_switching"), 2 / 3, delta=EXACT)
        self.assertAlmostEqual(self.w.p("win_by_staying"), 1 / 3, delta=EXACT)
        # Host opens 3: P(prize 2, opens 3) = 1/3 * 1, P(prize 1, opens 3) = 1/3 * 1/2.
        self.assertAlmostEqual(self.w.p("prize(2) | opens(3)"), (1 / 3) / (1 / 3 + 1 / 6), delta=EXACT)
        dist = {str(a): e.p for a, e in self.w.ask("P(prize(D) | opens(3))").distribution}
        self.assertEqual(set(dist), {"prize(1)", "prize(2)"})

    def test_monty_fall(self):
        # Random opening of door 3 that shows no prize: prize 1 and 2 stay equally likely.
        self.assertAlmostEqual(self.w.p("prize(2) | falls_open(3), fall_safe(3)"), 1 / 2, delta=EXACT)

    def test_two_dice(self):
        self.assertAlmostEqual(self.w.p("sum(7)"), 6 / 36, delta=EXACT)
        dist = {str(a): e.p for a, e in self.w.ask("P(sum(S))").distribution}
        for s in range(2, 13):
            self.assertAlmostEqual(dist[f"sum({s})"], (6 - abs(s - 7)) / 36, delta=EXACT)
        self.assertAlmostEqual(sum(dist.values()), 1.0, delta=EXACT)
        # sum 10 from (4,6), (5,5), (6,4): red shows 6 in one of three.
        self.assertAlmostEqual(self.w.p("face(red, 6) | sum(10)"), 1 / 3, delta=EXACT)
        self.assertAlmostEqual(self.w.p("doubles"), 1 / 6, delta=EXACT)

    def test_boy_or_girl(self):
        # BB, BG, GB, GG equally likely.
        self.assertAlmostEqual(self.w.p("both_boys | some_child_is_a(boy)"), 1 / 3, delta=EXACT)
        self.assertAlmostEqual(self.w.p("both_boys | sex(older, boy)"), 1 / 2, delta=EXACT)
        self.assertAlmostEqual(self.w.p("both_boys | met_child_is(boy)"), 1 / 2, delta=EXACT)
        # Tuesday boy: 14 sex-day types per child, 196 pairs. At least one Tuesday boy:
        # 14 + 14 - 1 = 27 pairs, of which both boys: 7 + 7 - 1 = 13.
        self.assertAlmostEqual(self.w.p("both_boys | some_child_is(boy, tuesday)"), 13 / 27, delta=EXACT)

    def test_birthday_months(self):
        def closed_form(n, d=12):
            return 1 - prod(F(d - i, d) for i in range(n))
        self.assertAlmostEqual(self.w.p("shared_among_four"), float(closed_form(4)), delta=EXACT)
        self.assertAlmostEqual(self.w.p("shared_birth_month"), float(closed_form(5)), delta=EXACT)
        self.assertLess(self.w.p("shared_among_four"), 0.5)
        self.assertGreater(self.w.p("shared_birth_month"), 0.5)


class Medical(unittest.TestCase):
    PRIOR = {"flu": 0.05, "cold": 0.10, "covid": 0.03}
    CAUSES = {
        ("flu", "fever"): 0.90, ("flu", "cough"): 0.70, ("flu", "fatigue"): 0.80,
        ("cold", "fever"): 0.10, ("cold", "cough"): 0.60, ("cold", "fatigue"): 0.30,
        ("covid", "fever"): 0.60, ("covid", "cough"): 0.70, ("covid", "fatigue"): 0.70,
    }
    LEAK = {"fever": 0.02, "cough": 0.05, "fatigue": 0.10}

    def setUp(self):
        self.w = load("medical")

    def test_base_rate(self):
        # 0.01*0.8 / (0.01*0.8 + 0.99*0.096) = 0.008 / 0.10304
        self.assertAlmostEqual(self.w.p("has_condition | positive(test1)"), 0.008 / 0.10304, delta=EXACT)
        self.assertAlmostEqual(self.w.p("has_condition | positive(test1)"), 0.078, delta=5e-4)
        # Two independent positives: 0.01*0.64 / (0.01*0.64 + 0.99*0.096**2)
        two = 0.0064 / (0.0064 + 0.99 * 0.096 ** 2)
        self.assertAlmostEqual(self.w.p("has_condition | positive(test1), positive(test2)"), two, delta=EXACT)

    def noise(self):
        v = {f"ill_{d}": p for d, p in self.PRIOR.items()}
        v.update({f"link_{d}_{s}": p for (d, s), p in self.CAUSES.items()})
        v.update({f"leak_{s}": p for s, p in self.LEAK.items()})
        return v

    def symptom(self, u, s):
        return u[f"leak_{s}"] or any(u[f"ill_{d}"] and u[f"link_{d}_{s}"] for d in self.PRIOR)

    def test_diagnosis_by_enumeration(self):
        ev = lambda u: self.symptom(u, "fever") and self.symptom(u, "cough")
        dist = {str(a): e.p for a, e in self.w.ask("P(ill(D) | symptom(fever), symptom(cough))").distribution}
        for d in self.PRIOR:
            expected = conditional(self.noise(), lambda u: u[f"ill_{d}"], ev)
            self.assertAlmostEqual(dist[f"ill({d})"], expected, delta=EXACT)
        ev2 = lambda u: ev(u) and not self.symptom(u, "fatigue")
        expected = conditional(self.noise(), lambda u: u["ill_flu"], ev2)
        got = self.w.p("ill(flu) | symptom(fever), symptom(cough), not symptom(fatigue)")
        self.assertAlmostEqual(got, expected, delta=EXACT)

    def test_do_illness_noisy_or(self):
        # do(ill(cold)): fever = 1 - (1-0.1)(1-0.02)(1 - 0.05*0.9)(1 - 0.03*0.6)
        fever = 1 - (1 - 0.10) * (1 - 0.02) * (1 - 0.05 * 0.90) * (1 - 0.03 * 0.60)
        self.assertAlmostEqual(self.w.p("symptom(fever) | do(ill(cold))"), fever, delta=EXACT)


class Simpson(unittest.TestCase):
    def setUp(self):
        self.w = load("simpson")

    def test_observational_reverses(self):
        self.assertAlmostEqual(self.w.p("recovers | takes(a)"), 273 / 350, delta=EXACT)
        self.assertAlmostEqual(self.w.p("recovers | takes(b)"), 289 / 350, delta=EXACT)
        self.assertAlmostEqual(self.w.p("recovers | takes(a), large_stones"), 192 / 263, delta=EXACT)
        self.assertAlmostEqual(self.w.p("recovers | takes(b), not large_stones"), 234 / 270, delta=EXACT)

    def test_do_matches_backdoor_adjustment(self):
        # P(r | do(T)) = sum_s P(r | T, s) P(s), with P(small) = 357/700, P(large) = 343/700.
        small, large = 357 / 700, 343 / 700
        do_a = 81 / 87 * small + 192 / 263 * large
        do_b = 234 / 270 * small + 55 / 80 * large
        for q in ("recovers | do(takes(a))", "recovers | do(not takes(b))"):
            self.assertAlmostEqual(self.w.p(q), do_a, delta=EXACT)
        for q in ("recovers | do(takes(b))", "recovers | do(not takes(a))"):
            self.assertAlmostEqual(self.w.p(q), do_b, delta=EXACT)
        self.assertGreater(do_a, do_b)
        self.assertLess(273 / 350, 289 / 350)


class Genetics(unittest.TestCase):
    Q = 0.02

    def setUp(self):
        self.w = load("genetics")

    def test_carrier_parents(self):
        ev = "carrier(alice), carrier(bob)"
        self.assertAlmostEqual(self.w.p(f"affected(carol) | {ev}"), 1 / 4, delta=EXACT)
        self.assertAlmostEqual(self.w.p(f"carrier(carol) | {ev}"), 1 / 2, delta=EXACT)
        self.assertAlmostEqual(self.w.p(f"carrier(dave) | {ev}, not affected(dave)"), 2 / 3, delta=EXACT)
        self.assertAlmostEqual(
            self.w.p(f"affected(frank) | {ev}, not affected(dave), carrier(erin)"), 2 / 3 * 1 / 4, delta=EXACT)

    def test_population_priors(self):
        q = self.Q
        self.assertAlmostEqual(self.w.p("carrier(alice)"), 2 * q * (1 - q), delta=EXACT)
        # A child of two founders: each passed copy is r with probability q.
        self.assertAlmostEqual(self.w.p("affected(carol)"), q * q, delta=EXACT)
        # Affected child: alice carrier passes r half the time, homozygous always,
        # so posterior odds 2q(1-q)*1/2 : q^2 = (1-q) : q.
        self.assertAlmostEqual(self.w.p("carrier(alice) | affected(carol)"), 1 - q, delta=EXACT)

    def test_grandchild_by_enumeration(self):
        q = self.Q
        allele = {"r": q, "d": 1 - q}
        noise = {f"{p}_{s}": allele for p in ("alice", "bob", "erin") for s in ("mum", "dad")}
        noise.update({f"pass_{c}_{s}": 0.5 for c in ("carol", "dave", "frank") for s in ("mum", "dad")})
        parents = {"carol": ("alice", "bob"), "dave": ("alice", "bob"), "frank": ("erin", "dave")}

        def genotype(u, x):
            if x not in parents:
                return u[f"{x}_mum"], u[f"{x}_dad"]
            out = []
            for side, parent in zip(("mum", "dad"), parents[x]):
                g = genotype(u, parent)
                out.append(g[0] if u[f"pass_{x}_{side}"] else g[1])
            return tuple(out)

        affected = lambda u, x: genotype(u, x) == ("r", "r")
        expected = conditional(noise, lambda u: affected(u, "frank"), lambda u: affected(u, "carol"))
        self.assertAlmostEqual(self.w.p("affected(frank) | affected(carol)"), expected, delta=EXACT)


class Smokers(unittest.TestCase):
    PEOPLE = ["ann", "bob", "cal", "dee", "eli"]
    FRIENDS = [("ann", "bob"), ("bob", "ann"), ("bob", "cal"), ("cal", "bob"), ("dee", "bob"), ("eli", "cal")]

    def setUp(self):
        self.w = load("smokers")

    def noise(self):
        v = {f"stress_{x}": 0.3 for x in self.PEOPLE}
        v.update({f"infl_{y}_{x}": 0.2 for x, y in self.FRIENDS})
        v.update({f"asthma_{x}": 0.4 for x in self.PEOPLE})
        return v

    def smokers(self, u, stress_off=()):
        # Least fixed point: start from the stressed, spread along active influence.
        s = {x for x in self.PEOPLE if u[f"stress_{x}"] and x not in stress_off}
        changed = True
        while changed:
            changed = False
            for x, y in self.FRIENDS:
                if y in s and x not in s and u[f"infl_{y}_{x}"]:
                    s.add(x)
                    changed = True
        return s

    def test_marginals_and_conditionals(self):
        for x in self.PEOPLE:
            expected = conditional(self.noise(), lambda u: x in self.smokers(u))
            self.assertAlmostEqual(self.w.p(f"smokes({x})"), expected, delta=EXACT)
        expected = conditional(self.noise(), lambda u: "ann" in self.smokers(u), lambda u: "cal" in self.smokers(u))
        self.assertAlmostEqual(self.w.p("smokes(ann) | smokes(cal)"), expected, delta=EXACT)

    def test_asthma_distribution(self):
        dee_asthma = lambda u: "dee" in self.smokers(u) and u["asthma_dee"]
        dist = {str(a): e.p for a, e in self.w.ask("P(smokes(X) | asthma(dee))").distribution}
        self.assertAlmostEqual(dist["smokes(dee)"], 1.0, delta=EXACT)
        for x in ("ann", "bob"):
            expected = conditional(self.noise(), lambda u: x in self.smokers(u), dee_asthma)
            self.assertAlmostEqual(dist[f"smokes({x})"], expected, delta=EXACT)

    def test_do_smoking(self):
        # Forcing bob to smoke: ann smokes from stress or bob's influence, 1 - 0.7*0.8.
        self.assertAlmostEqual(self.w.p("smokes(ann) | do(smokes(bob))"), 1 - 0.7 * 0.8, delta=EXACT)

    def test_counterfactual_no_stress(self):
        ev = lambda u: {"ann", "bob"} <= self.smokers(u)
        expected = conditional(self.noise(), lambda u: "ann" in self.smokers(u, stress_off={"bob"}), ev)
        got = self.w.p("smokes(ann) @ not stress(bob) | smokes(ann), smokes(bob)")
        self.assertAlmostEqual(got, expected, delta=EXACT)


if __name__ == "__main__":
    unittest.main()
