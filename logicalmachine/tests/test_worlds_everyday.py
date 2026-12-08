"""Independent checks for the everyday world packs.

Every number the engine gives here is recomputed in plain Python without the
engine: by hand algebra, matrix powers, a dynamic program, or brute-force
enumeration over the random choices (see `enumerate_worlds`).

Timings measured on the author's laptop (Apple silicon, Python 3.13):
every `%% try:` question answers in under ~1.1 s, except
`P(good_day | weather(clear))` in town.lm, which exceeds the BDD budget by
design and takes about 12 s: roughly 3 s building the BDD before giving up,
then adaptive sampling until the engine's 10 s sampling budget runs out (each
sampled world costs about 3 ms). The test below asks for 1,500 samples.
"""

from __future__ import annotations

import itertools
import math
import random
import re
import time
import unittest
from functools import lru_cache
from pathlib import Path

from logicalmachine import World

WORLDS = Path(__file__).resolve().parent.parent / "logicalmachine" / "worlds"
PACKS = ["commute", "epidemic", "reliability", "weather", "deploy", "town"]


@lru_cache(maxsize=None)
def load(name: str) -> World:
    return World.load(WORLDS / f"{name}.lm")


# --------------------------------------------------------------------------
# brute force: enumerate every world a model can see


class _Run:
    def __init__(self, forced, stack):
        self.forced = forced
        self.stack = stack
        self.trail: list[int] = []
        self.memo: dict = {}
        self.p = 1.0

    def choose(self, key, options):
        """Pick one value of a named random choice; options are (value, prob)."""
        if key in self.memo:
            return self.memo[key]
        options = [(v, p) for v, p in options if p > 0]
        i = len(self.trail)
        if i < len(self.forced):
            idx = self.forced[i]
        else:
            idx = 0
            for j in range(1, len(options)):
                self.stack.append(tuple(self.trail) + (j,))
        self.trail.append(idx)
        value, p = options[idx]
        self.p *= p
        self.memo[key] = value
        return value

    def flip(self, key, p) -> bool:
        return self.choose(key, [(True, p), (False, 1.0 - p)])


def enumerate_worlds(model):
    """Yield (result, probability) for every world, branching each named
    random choice only when the model first reads it. Choices the model never
    reads are summed out, so the leaves stay few."""
    stack = [()]
    while stack:
        run = _Run(stack.pop(), stack)
        result = model(run)
        yield result, run.p


def prob(model, query, given=lambda r: True) -> float:
    num = den = 0.0
    for r, p in enumerate_worlds(model):
        if given(r):
            den += p
            if query(r):
                num += p
    return num / den


def noisy_or(*ps) -> float:
    out = 1.0
    for p in ps:
        out *= 1.0 - p
    return 1.0 - out


# --------------------------------------------------------------------------
# headers and words


class TestPackConventions(unittest.TestCase):
    def test_headers_and_descriptions(self):
        for name in PACKS:
            with self.subTest(pack=name):
                lines = (WORLDS / f"{name}.lm").read_text().splitlines()
                self.assertTrue(lines[0].startswith("%% title: "))
                self.assertTrue(lines[1].startswith("%% about: "))
                tries = [l for l in lines if l.startswith("%% try: ")]
                self.assertTrue(3 <= len(tries) <= 6, len(tries))
                self.assertGreaterEqual(len(load(name).descriptions()), 8)

    def test_try_questions_answer_quickly(self):
        slow = {("town", "P(good_day | weather(clear))")}
        for name in PACKS:
            w = load(name)
            for line in (WORLDS / f"{name}.lm").read_text().splitlines():
                if not line.startswith("%% try: "):
                    continue
                q = line[len("%% try: "):]
                if (name, q) in slow:
                    continue
                with self.subTest(pack=name, question=q):
                    t = time.perf_counter()
                    ans = w.ask(q)
                    elapsed = time.perf_counter() - t
                    if ans.distribution is not None:
                        self.assertTrue(ans.distribution)
                    else:
                        self.assertTrue(0.0 <= ans.p <= 1.0)
                        self.assertEqual(ans.estimate.method, "exact")
                    self.assertLess(elapsed, 3.0, f"{q} took {elapsed:.2f}s")


# --------------------------------------------------------------------------
# commute


def commute(run, do_leave_early=None, cf_leave_early=None):
    """The commute story in plain Python. Each noisy-or is collapsed to a
    single coin with its closed-form probability, except the three causes of
    `late`, which stay separate so counterfactuals can share them."""
    rain = run.flip("rain", 0.25)
    forecast = run.flip("forecast", 0.85 if rain else 0.15)
    bed_late = run.flip("bed_late", 0.3)
    alarm = run.flip("alarm", 0.9)
    overslept = run.flip("overslept", noisy_or(0.03, 0.2 * bed_late, 0.5 * (not alarm)))
    meeting = run.flip("meeting", 0.3)
    p_early = 0.0 if overslept else noisy_or(0.6 * meeting, 0.4 * forecast, 0.1)
    if rain:
        mode = run.choose("mode", [("car", 0.5), ("train", 0.45), ("bike", 0.05)])
    else:
        mode = run.choose("mode", [("car", 0.3), ("train", 0.4), ("bike", 0.3)])
    p_held = {
        "car": noisy_or(0.15, 0.5 * rain, 0.04),
        "train": noisy_or(0.08, 0.25 * rain, 0.03),
        "bike": noisy_or(0.5 * rain, 0.02),
    }[mode]
    held = run.flip("held_up", p_held)

    def late_if(early):
        a = overslept and not early and run.flip("late_os", 0.9)
        b = held and not early and run.flip("late_08", 0.8)
        c = held and early and run.flip("late_02", 0.2)
        d = run.flip("late_bg", 0.03)
        return bool(a or b or c or d)

    early = run.flip("leave_early", p_early) if do_leave_early is None else do_leave_early
    late = late_if(early)
    out = dict(rain=rain, forecast=forecast, alarm=alarm, bed_late=bed_late, overslept=overslept,
               leave_early=early, mode=mode, late=late, in_trouble=late and meeting)
    if cf_leave_early is not None:
        out["late_cf"] = late_if(cf_leave_early)
    return out


class TestCommute(unittest.TestCase):
    def setUp(self):
        self.w = load("commute")

    def test_forecast(self):
        expected = prob(commute, lambda r: r["late"], lambda r: r["forecast"])
        self.assertAlmostEqual(self.w.p("late | forecast(rain)"), expected, places=9)
        self.assertAlmostEqual(expected, 0.284807, places=6)
        self.assertAlmostEqual(self.w.p("late"), prob(commute, lambda r: r["late"]), places=9)

    def test_intervention_differs_from_observation(self):
        do = prob(lambda run: commute(run, do_leave_early=True), lambda r: r["late"])
        seen = prob(commute, lambda r: r["late"], lambda r: r["leave_early"])
        self.assertAlmostEqual(self.w.p("late | do(leave_early)"), do, places=9)
        self.assertAlmostEqual(self.w.p("late | leave_early"), seen, places=9)
        # leaving early is partly caused by a rainy forecast, so seeing it is worse news than forcing it
        self.assertGreater(seen, do + 0.005)

    def test_counterfactual_left_early(self):
        expected = prob(lambda run: commute(run, cf_leave_early=True),
                        lambda r: r["late_cf"], lambda r: r["late"] and r["rain"])
        self.assertAlmostEqual(self.w.p("late @ leave_early | late, rain"), expected, places=9)
        self.assertAlmostEqual(expected, 0.327258, places=6)

    def test_mode_distribution(self):
        ans = self.w.ask("P(take(Mode) | forecast(rain))")
        got = {str(a.args[0]): e.p for a, e in ans.distribution}
        for mode in ("car", "train", "bike"):
            expected = prob(commute, lambda r: r["mode"] == mode, lambda r: r["forecast"])
            self.assertAlmostEqual(got[mode], expected, places=9)
        self.assertAlmostEqual(sum(got.values()), 1.0, places=9)

    def test_trouble_without_alarm(self):
        expected = prob(commute, lambda r: r["in_trouble"], lambda r: not r["alarm"])
        self.assertAlmostEqual(self.w.p("in_trouble | not set_alarm"), expected, places=9)

    def test_why_reads_naturally(self):
        exp = self.w.explain("why P(late | forecast(rain), went_to_bed_late)")
        expected = prob(commute, lambda r: r["late"], lambda r: r["forecast"] and r["bed_late"])
        self.assertAlmostEqual(exp.estimate.p, expected, places=9)
        self.assertEqual(exp.proof.text, "late")
        self.assertTrue(exp.levers)

    def test_why_in_plain_words_averages_over_every_world(self):
        # The likeliest single world has me driving; the plain-words lines must
        # not read as if driving were the reason. They quote chances given what
        # was observed, and name oversleeping, the factor that matters most.
        exp = self.w.explain("why P(late | forecast(rain), went_to_bed_late)")
        given = lambda r: r["forecast"] and r["bed_late"]
        rain = prob(commute, lambda r: r["rain"], given)
        on = prob(commute, lambda r: r["late"], lambda r: given(r) and r["overslept"])
        off = prob(commute, lambda r: r["late"], lambda r: given(r) and not r["overslept"])
        text = "\n".join(exp.reasons)
        self.assertIn(f"the chance that it rains goes from 25% to {round(rain * 100)}%", text)
        self.assertIn("If I oversleep (now", exp.reasons[3])
        self.assertIn(f"is {round(on * 100)}%; if not, {round(off * 100)}%", exp.reasons[3])
        self.assertNotIn("drive", text)


# --------------------------------------------------------------------------
# weather


STATES = ["sunny", "cloudy", "rainy"]
START = [0.5, 0.3, 0.2]
T = [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.4, 0.4]]


def vecmat(v, m):
    return [sum(v[i] * m[i][j] for i in range(len(v))) for j in range(len(m[0]))]


def matpow(m, k):
    n = len(m)
    out = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(k):
        out = [vecmat(row, m) for row in out]
    return out


class TestWeather(unittest.TestCase):
    def setUp(self):
        self.w = load("weather")

    def test_marginals_are_matrix_powers(self):
        for d in range(7):
            dist = vecmat(START, matpow(T, d))
            for k, s in enumerate(STATES):
                self.assertAlmostEqual(self.w.p(f"weather({d}, {s})"), dist[k], places=9)

    def test_forecast_from_a_rainy_monday(self):
        ans = self.w.ask("P(weather(6, W) | weather(0, rainy))")
        got = {str(a.args[1]): e.p for a, e in ans.distribution}
        row = matpow(T, 6)[2]
        for k, s in enumerate(STATES):
            self.assertAlmostEqual(got[s], row[k], places=9)

    def test_smoothing_backwards(self):
        t2, t4 = matpow(T, 2), matpow(T, 4)
        s, r = 0, 2
        expected = t2[s][r] * t2[r][s] / t4[s][s]
        self.assertAlmostEqual(self.w.p("weather(2, rainy) | weather(4, sunny), weather(0, sunny)"), expected, places=9)

    def test_weekend_and_dry_week(self):
        self.assertAlmostEqual(self.w.p("weekend_washout | weather(4, rainy)"), 0.4 * 0.4, places=9)
        dry = [START[0], START[1]]
        for _ in range(6):
            dry = [dry[0] * T[0][0] + dry[1] * T[1][0], dry[0] * T[0][1] + dry[1] * T[1][1]]
        self.assertAlmostEqual(self.w.p("dry_week"), sum(dry), places=9)

    def test_why_picnic(self):
        exp = self.w.explain("why P(picnic_day(5) | weather(3, rainy))")
        self.assertAlmostEqual(exp.estimate.p, matpow(T, 2)[2][0], places=9)


# --------------------------------------------------------------------------
# deploy


def deploy(run, do_skip=None, cf_rollback=None):
    flaky = run.flip("flaky", 0.3)
    tired = run.flip("tired", 0.4)
    migration = run.flip("migration", 0.25)
    bug = run.flip("bug", 0.08) or (flaky and run.flip("bug_flaky", 0.25)) or (tired and run.flip("bug_tired", 0.2))
    breaks = migration and run.flip("breaks", 0.3)
    if do_skip is None:
        skip = run.flip("skip", 0.05) or (flaky and run.flip("skip_flaky", 0.4)) or (tired and run.flip("skip_tired", 0.3))
    else:
        skip = do_skip
    incident = (bug and run.flip("visible", 0.6)) or breaks

    def ruined(rollback_works):
        long_outage = incident and (not rollback_works or breaks)
        return bool((long_outage and not skip) or run.flip("unrelated", 0.02))

    out = dict(flaky=flaky, tired=tired, migration=migration, skip=skip, incident=bool(incident),
               ruined=ruined(run.flip("rollback", 0.85)))
    if cf_rollback is not None:
        out["ruined_cf"] = ruined(cf_rollback)
    return out


class TestDeploy(unittest.TestCase):
    def setUp(self):
        self.w = load("deploy")

    def test_weekend(self):
        self.assertAlmostEqual(self.w.p("weekend_ruined"), prob(deploy, lambda r: r["ruined"]), places=9)
        self.assertAlmostEqual(self.w.p("weekend_ruined | do(skip_friday_deploy)"), 0.02, places=12)

    def test_incident_given_worries(self):
        expected = prob(deploy, lambda r: r["incident"], lambda r: r["flaky"] and r["tired"])
        self.assertAlmostEqual(self.w.p("incident | tests_flaky, reviewer_tired"), expected, places=9)

    def test_skipping_is_confounded(self):
        seen = prob(deploy, lambda r: r["incident"], lambda r: r["skip"])
        base = prob(deploy, lambda r: r["incident"])
        self.assertAlmostEqual(self.w.p("incident | skip_friday_deploy"), seen, places=9)
        self.assertAlmostEqual(self.w.p("incident | do(skip_friday_deploy)"), base, places=9)
        self.assertGreater(seen, base)
        self.assertAlmostEqual(self.w.p("skip_friday_deploy | incident"),
                               prob(deploy, lambda r: r["skip"], lambda r: r["incident"]), places=9)

    def test_counterfactual_rollback(self):
        expected = prob(lambda run: deploy(run, cf_rollback=True), lambda r: r["ruined_cf"], lambda r: r["ruined"])
        self.assertAlmostEqual(self.w.p("weekend_ruined @ rollback_works | weekend_ruined"), expected, places=9)

    def test_why_migration(self):
        exp = self.w.explain("why P(weekend_ruined | has_migration)")
        expected = prob(deploy, lambda r: r["ruined"], lambda r: r["migration"])
        self.assertAlmostEqual(exp.estimate.p, expected, places=9)
        self.assertIn("migration_breaks", exp.levers[0].group.describe())


# --------------------------------------------------------------------------
# reliability


WEAR = {"reactor_core": 0.02, "coolant_a": 0.3, "coolant_b": 0.3, "battery_bank": 0.4,
        "shield_gen_1": 0.12, "shield_gen_2": 0.12, "shield_gen_3": 0.12,
        "scrubber_1": 0.1, "scrubber_2": 0.1}
REPAIRABLE = {"coolant_a", "coolant_b", "shield_gen_1", "shield_gen_2", "shield_gen_3", "scrubber_1", "scrubber_2"}


def starship(run, repaired=(), cf_fit=None):
    def mission(fit):
        def failed(c):
            if c in repaired or not run.flip(("wear", c), WEAR[c]):
                return False
            return not (c in REPAIRABLE and fit and run.flip(("repair", c), 0.5))

        contamination = run.flip("contamination", 0.03)
        cooling_lost = (failed("coolant_a") or contamination) and (failed("coolant_b") or contamination)
        power_lost = (failed("reactor_core") or cooling_lost) and failed("battery_bank")
        gens = [failed(g) for g in ("shield_gen_1", "shield_gen_2", "shield_gen_3")]
        shields_down = sum(gens) >= 2 or power_lost
        storm = run.flip("storm", 0.3)
        hull = (storm and shields_down and run.flip("hull_07", 0.7)) or run.flip("hull_bg", 0.005)
        life = (failed("scrubber_1") and failed("scrubber_2")) or power_lost
        nav = (not fit and run.flip("nav_unfit", 0.15)) or run.flip("nav_bg", 0.005)
        return dict(fails=bool(hull or life or nav), cooling_lost=bool(cooling_lost),
                    contamination=contamination, power_lost=bool(power_lost), storm=storm)

    fit = run.flip("fit", 0.9)
    out = mission(fit)
    out["fit"] = fit
    if cf_fit is not None:
        out["fails_cf"] = mission(cf_fit)["fails"]
    return out


class TestReliability(unittest.TestCase):
    def setUp(self):
        self.w = load("reliability")

    def test_closed_forms(self):
        q_fit, q_unfit = 0.3 * 0.5, 0.3
        cooling = 0.03 + 0.97 * (0.9 * q_fit ** 2 + 0.1 * q_unfit ** 2)
        self.assertAlmostEqual(self.w.p("failed(coolant_a)"), 0.3 * (1 - 0.9 * 0.5), places=12)
        self.assertAlmostEqual(self.w.p("cooling_lost"), cooling, places=12)
        self.assertAlmostEqual(self.w.p("coolant_contamination | cooling_lost"), 0.03 / cooling, places=12)
        # two truly independent loops would fail together far less often
        independent = (0.3 * (1 - 0.45)) ** 2
        self.assertGreater(cooling, 2 * independent)
        q_gen = 0.12 * (1 - 0.45)
        two_of_three_no_power_loss = 3 * q_gen ** 2 * (1 - q_gen) + q_gen ** 3
        self.assertGreater(self.w.p("shields_down"), two_of_three_no_power_loss * 0.9)

    def test_mission(self):
        expected = prob(starship, lambda r: r["fails"])
        self.assertAlmostEqual(self.w.p("mission_fails"), expected, places=9)
        self.assertAlmostEqual(expected, 0.060096, places=6)
        self.assertAlmostEqual(self.w.p("mission_fails | meteor_storm"),
                               prob(starship, lambda r: r["fails"], lambda r: r["storm"]), places=9)

    def test_repair_intervention(self):
        expected = prob(lambda run: starship(run, repaired={"coolant_b"}), lambda r: r["fails"])
        self.assertAlmostEqual(self.w.p("mission_fails | do(repair(coolant_b))"), expected, places=9)

    def test_counterfactual_fit_crew(self):
        expected = prob(lambda run: starship(run, cf_fit=True), lambda r: r["fails_cf"],
                        lambda r: r["fails"] and not r["fit"])
        self.assertAlmostEqual(self.w.p("mission_fails @ crew_fit | mission_fails, not crew_fit"), expected, places=9)

    def test_failed_component_distribution(self):
        ans = self.w.ask("P(failed(C) | power_lost)")
        got = {str(a.args[0]): e.p for a, e in ans.distribution}
        self.assertAlmostEqual(got["battery_bank"], 1.0, places=12)
        self.assertEqual(len(got), 9)


# --------------------------------------------------------------------------
# epidemic

PEOPLE = ["alex", "bob", "cara", "dana", "eli", "fay"]
LINKS = [("alex", "bob"), ("alex", "cara"), ("bob", "cara"), ("bob", "dana"),
         ("cara", "eli"), ("dana", "eli"), ("eli", "fay")]
CONTACTS = {p: sorted({b for a, b in LINKS if a == p} | {a for a, b in LINKS if b == p}) for p in PEOPLE}


def sir_dp(patient_zero: str, days: int, vaccinated_bob: bool = False) -> dict:
    """Exact distribution of everyone's S/I/R state on `days`, by dynamic
    programming over (protected people, states). Returns {states: p}."""
    p_protect = {p: 0.3 * 0.9 for p in PEOPLE}
    if vaccinated_bob:
        p_protect["bob"] = 0.9
    dist: dict = {}
    for prot in itertools.product([False, True], repeat=len(PEOPLE)):
        w = math.prod(p_protect[p] if v else 1 - p_protect[p] for p, v in zip(PEOPLE, prot))
        states = tuple("I" if p == patient_zero else "S" for p in PEOPLE)
        dist[(prot, states)] = dist.get((prot, states), 0.0) + w
    for _ in range(days):
        nxt: dict = {}
        for (prot, states), w in dist.items():
            per_person = []
            for i, p in enumerate(PEOPLE):
                s = states[i]
                if s == "S":
                    k = sum(states[PEOPLE.index(q)] == "I" for q in CONTACTS[p])
                    catch = 0.0 if prot[i] else 1 - 0.6 ** k
                    per_person.append([("I", catch), ("S", 1 - catch)])
                elif s == "I":
                    per_person.append([("R", 0.3), ("I", 0.7)])
                else:
                    per_person.append([("R", 1.0)])
            for combo in itertools.product(*per_person):
                pr = math.prod(x[1] for x in combo)
                if pr:
                    key = (prot, tuple(x[0] for x in combo))
                    nxt[key] = nxt.get(key, 0.0) + w * pr
        dist = nxt
    out: dict = {}
    for (_, states), w in dist.items():
        out[states] = out.get(states, 0.0) + w
    return out


def p_caught(dist, person) -> float:
    i = PEOPLE.index(person)
    return sum(w for s, w in dist.items() if s[i] != "S")


def outbreak(run, days, vaccinated=None):
    """The epidemic coin by coin; `vaccinated` forces some people's vaccination."""
    vaccinated = vaccinated or {}
    zero = run.choose("zero", [(p, 1 / 6) for p in PEOPLE])
    state = {p: "I" if p == zero else "S" for p in PEOPLE}
    history = [dict(state)]

    def protected(p):
        v = vaccinated[p] if p in vaccinated else run.flip(("vaccinated", p), 0.3)
        return v and run.flip(("takes", p), 0.9)

    for t in range(1, days + 1):
        new = {}
        for p in PEOPLE:
            if state[p] == "S":
                hit = any(state[q] == "I" and run.flip(("exposed", q, p, t), 0.4) and not protected(p)
                          for q in CONTACTS[p])
                new[p] = "I" if hit else "S"
            elif state[p] == "I":
                new[p] = "R" if run.flip(("recovers", p, t), 0.3) else "I"
            else:
                new[p] = "R"
        state = new
        history.append(dict(state))
    return history


class TestEpidemic(unittest.TestCase):
    def setUp(self):
        self.w = load("epidemic")

    def test_spread_from_alex(self):
        self.assertAlmostEqual(self.w.p("infected(dana, 4) | infected(alex, 0)"),
                               p_caught(sir_dp("alex", 4), "dana"), places=9)

    def test_vaccinating_bob(self):
        got = self.w.p("infected(dana, 4) | infected(alex, 0), do(vaccinated(bob))")
        self.assertAlmostEqual(got, p_caught(sir_dp("alex", 4, vaccinated_bob=True), "dana"), places=9)
        self.assertLess(got, self.w.p("infected(dana, 4) | infected(alex, 0)") / 2)

    def test_who_started_it(self):
        ans = self.w.ask("P(patient_zero(P) | infected(fay, 2))")
        got = {str(a.args[0]): e.p for a, e in ans.distribution}
        joint = {z: p_caught(sir_dp(z, 2), "fay") / 6 for z in PEOPLE}
        total = sum(joint.values())
        for z in PEOPLE:
            self.assertAlmostEqual(got.get(z, 0.0), joint[z] / total, places=9)

    def test_everyone_from_cara(self):
        ans = self.w.ask("P(infected(P, 4) | infected(cara, 0))")
        got = {str(a.args[0]): e.p for a, e in ans.distribution}
        dist = sir_dp("cara", 4)
        for p in PEOPLE:
            self.assertAlmostEqual(got[p], p_caught(dist, p), places=9)

    def test_coin_level_model_agrees_with_dp(self):
        expected = prob(lambda run: outbreak(run, 2), lambda h: h[2]["eli"] != "S", lambda h: h[0]["alex"] == "I")
        self.assertAlmostEqual(expected, p_caught(sir_dp("alex", 2), "eli"), places=12)
        self.assertAlmostEqual(self.w.p("infected(eli, 2) | infected(alex, 0)"), expected, places=9)

    def test_counterfactual_vaccine(self):
        def twin(run):
            return outbreak(run, 2), outbreak(run, 2, vaccinated={"bob": True})

        expected = prob(twin, lambda h: h[1][2]["dana"] != "S",
                        lambda h: h[0][0]["alex"] == "I" and h[0][2]["dana"] != "S")
        got = self.w.p("infected(dana, 2) @ vaccinated(bob) | infected(alex, 0), infected(dana, 2)")
        self.assertAlmostEqual(got, expected, places=9)


# --------------------------------------------------------------------------
# town

DISTRICTS = ["industrial", "harbor", "station", "old_town", "market", "park", "university",
             "hospital_hill", "riverside", "suburbs"]
POWER_LINES = [("industrial", "harbor"), ("industrial", "station"), ("harbor", "old_town"),
               ("station", "old_town"), ("station", "market"), ("old_town", "market"),
               ("market", "park"), ("park", "university"), ("university", "hospital_hill"),
               ("market", "hospital_hill"), ("hospital_hill", "riverside"), ("riverside", "suburbs"),
               ("suburbs", "university"), ("old_town", "riverside")]
ROADS = [("suburbs", "riverside"), ("suburbs", "university"), ("riverside", "old_town"),
         ("riverside", "hospital_hill"), ("university", "park"), ("university", "hospital_hill"),
         ("park", "market"), ("hospital_hill", "market"), ("market", "old_town"), ("market", "station"),
         ("old_town", "station"), ("old_town", "harbor"), ("harbor", "industrial"), ("station", "industrial")]
WEATHER = {"clear": 0.6, "rain": 0.2, "storm": 0.12, "heat": 0.08}
CENTRAL = {"station", "old_town", "market"}
NEAR_PARK = {"park", "market", "university"}
CATCHMENT = ["hospital_hill", "riverside", "university", "market"]


def reach(start, edges, allowed=None) -> set:
    adj: dict = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if allowed is not None and start not in allowed:
        return set()
    seen, todo = {start}, [start]
    while todo:
        for y in adj.get(todo.pop(), ()):
            if y not in seen and (allowed is None or y in allowed):
                seen.add(y)
                todo.append(y)
    return seen


@lru_cache(maxsize=None)
def grid_configs():
    """For every up/down pattern of the 14 power lines: the districts each source reaches."""
    out = []
    for bits in itertools.product([True, False], repeat=len(POWER_LINES)):
        up = [l for l, b in zip(POWER_LINES, bits) if b]
        out.append((bits, frozenset(reach("industrial", up)), frozenset(reach("suburbs", up))))
    return out


def dark_distribution(weather: str) -> dict:
    """Exact distribution of the set of dark districts, given the weather."""
    p_down = noisy_or(0.02, 0.25 * (weather == "storm"))
    p_trip = noisy_or(0.03, 0.35 * (weather == "heat"))
    p_solar = 0.0 if weather == "storm" else 0.9
    out: dict = {}
    for bits, from_plant, from_solar in grid_configs():
        n_up = sum(bits)
        w = (1 - p_down) ** n_up * p_down ** (len(bits) - n_up)
        for plant, pp in ((True, 1 - p_trip), (False, p_trip)):
            for solar, ps in ((True, p_solar), (False, 1 - p_solar)):
                if pp * ps == 0:
                    continue
                lit = (from_plant if plant else frozenset()) | (from_solar if solar else frozenset())
                dark = frozenset(DISTRICTS) - lit
                out[dark] = out.get(dark, 0.0) + w * pp * ps
    return out


def town_day(rng: random.Random) -> dict:
    """One full random day of the town, simulated directly."""
    weather = rng.choices(list(WEATHER), weights=list(WEATHER.values()))[0]
    storm, heat, wet = weather == "storm", weather == "heat", weather in ("rain", "storm")
    up = [l for l in POWER_LINES if rng.random() >= noisy_or(0.02, 0.25 * storm)]
    plant = rng.random() >= noisy_or(0.03, 0.35 * heat)
    solar = not storm and rng.random() < 0.9
    lit = (reach("industrial", up) if plant else set()) | (reach("suburbs", up) if solar else set())
    dark = set(DISTRICTS) - lit
    blackout = {"old_town", "market", "station"} <= dark
    festival = not storm and rng.random() >= 0.03
    crowd = festival and rng.random() < {"clear": 0.85, "heat": 0.6, "rain": 0.3, "storm": 0.0}[weather]
    backup = rng.random() < 0.8
    cross, trouble = {}, {}
    for period in ("morning", "midday", "evening"):
        rush = period != "midday"
        jam = {}
        for d in DISTRICTS:
            jam[d] = (rng.random() < 0.08 or (d in CENTRAL and rush and rng.random() < 0.35)
                      or (wet and rng.random() < 0.3) or (d in dark and rng.random() < 0.7)
                      or (period == "evening" and d in NEAR_PARK and crowd and rng.random() < 0.6))
        patients = 0
        for d in CATCHMENT:
            patients += (jam[d] and rng.random() < 0.25) or (wet and rng.random() < 0.03)
        if period == "evening":
            patients += crowd and heat and rng.random() < 0.8
        if period == "midday":
            patients += heat and rng.random() < 0.5
        patients += storm and rng.random() < 0.5
        trouble[period] = patients >= 2 or ("hospital_hill" in dark and not backup)
        free = {d for d in DISTRICTS if not jam[d]}
        cross[period] = "station" in reach("suburbs", ROADS, free)
    good = all(cross.values()) and not blackout and not any(trouble.values())
    return dict(weather=weather, cross=cross, good=good)


class TestTown(unittest.TestCase):
    def setUp(self):
        self.w = load("town")

    def test_hospital_power_in_a_storm(self):
        expected = sum(p for dark, p in dark_distribution("storm").items() if "hospital_hill" in dark)
        self.assertAlmostEqual(self.w.p("dark(hospital_hill) | weather(storm)"), expected, places=9)

    def test_what_weather_darkened_old_town(self):
        joint = {w: pw * sum(p for dark, p in dark_distribution(w).items() if "old_town" in dark)
                 for w, pw in WEATHER.items()}
        total = sum(joint.values())
        ans = self.w.ask("P(weather(W) | dark(old_town))")
        got = {str(a.args[0]): e.p for a, e in ans.distribution}
        for w in WEATHER:
            self.assertAlmostEqual(got[w], joint[w] / total, places=9)

    def test_hospital_in_a_heat_wave_without_festival(self):
        # no festival, no wet roads, no storm: evening patients are road accidents in the catchment
        expected = 0.0
        for dark, p in dark_distribution("heat").items():
            acc = [0.25 * noisy_or(0.08, 0.35 * (d in CENTRAL), 0.7 * (d in dark)) for d in CATCHMENT]
            none = math.prod(1 - a for a in acc)
            one = sum(acc[i] * math.prod(1 - a for j, a in enumerate(acc) if j != i) for i in range(len(acc)))
            over = 1 - none - one
            expected += p * (over + (1 - over) * 0.2 * ("hospital_hill" in dark))
        got = self.w.p("hospital_in_trouble(evening) | weather(heat), do(festival_cancelled)")
        self.assertAlmostEqual(got, expected, places=9)

    def test_festival_crowd(self):
        expected = 0.97 * (0.6 * 0.85 + 0.08 * 0.6 + 0.2 * 0.3)
        self.assertAlmostEqual(self.w.p("big_crowd"), expected, places=12)

    def test_whole_town_simulation_agrees(self):
        rng = random.Random(7)
        days = [town_day(rng) for _ in range(20_000)]
        cross = sum(d["cross"]["evening"] for d in days) / len(days)
        exact = self.w.p("can_cross_town(evening)")
        self.assertLess(abs(cross - exact), 4 * math.sqrt(exact * (1 - exact) / len(days)))

        clear = [d for d in days if d["weather"] == "clear"]
        mine = sum(d["good"] for d in clear) / len(clear)
        ans = self.w.ask("P(good_day | weather(clear))", samples=1500, seed=11)
        self.assertEqual(ans.estimate.method, "sampling")
        self.assertTrue(ans.estimate.note)  # says why it is not exact
        stderr = math.hypot(ans.estimate.stderr, math.sqrt(mine * (1 - mine) / len(clear)))
        self.assertLess(abs(ans.p - mine), 4 * stderr)


if __name__ == "__main__":
    unittest.main()
