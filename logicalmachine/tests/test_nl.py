import unittest

from logicalmachine.nl import translate
from logicalmachine.world import WORLDS_DIR, World

ALARM = """
0.01::burglary.  0.02::earthquake.
0.9::alarm :- burglary.  0.3::alarm :- earthquake.
person(john). person(mary).
0.8::calls(P) :- person(P), alarm.
describe(burglary, "there is a burglary").
describe(earthquake, "there is an earthquake").
describe(alarm, "the alarm goes off").
describe(alarm, "the alarm rings").
describe(calls(P), "P calls").
"""

SPRINKLER = """
0.5::cloudy.
0.1::sprinkler :- cloudy.  0.5::sprinkler :- \\+ cloudy.
0.8::rain :- cloudy.  0.2::rain :- \\+ cloudy.
0.9::wet_grass :- sprinkler.  0.9::wet_grass :- rain.
describe(cloudy, "it is cloudy").
describe(sprinkler, "the sprinkler is on").
describe(rain, "it rains").
describe(wet_grass, "the grass is wet").
"""

COMMUTE = """
0.25::rain.
0.85::forecast(rain) :- rain.
0.9::set_alarm.
0.5::overslept :- \\+ set_alarm.
0.3::leave_early.
0.5::take(car); 0.5::take(train).
0.4::late :- overslept, \\+ leave_early.
0.2::late :- take(train).
describe(rain, "it rains").
describe(forecast(rain), "the forecast says rain").
describe(set_alarm, "i set an alarm").
describe(overslept, "i oversleep").
describe(leave_early, "i leave early").
describe(late, "i am late").
describe(take(car), "i take the car").
describe(take(train), "i take the train").
"""

EPIDEMIC = """
person(alice). person(bob). person(carol).
knows(alice, bob). knows(bob, carol).
0.1::infected(P, 0) :- person(P).
0.4::infected(Q, T) :- between(1, 5, T), T1 is T - 1, knows(P, Q), infected(P, T1).
0.3::vaccinated(P) :- person(P).
0.5::meets(P, Q) :- knows(P, Q).
describe(infected(P, T), "P is infected on day T").
describe(vaccinated(P), "P is vaccinated").
describe(meets(P, Q), "P meets Q").
"""

AMBIGUOUS = """
0.5::red_light.  0.5::red_flag.
describe(red_light, "the light is red").
describe(red_flag, "the flag is red").
"""


class Case(unittest.TestCase):
    world_text = ""

    @classmethod
    def setUpClass(cls):
        cls.world = World.from_text(cls.world_text)

    def reads(self, text: str, notation: str):
        t = translate(text, self.world)
        self.assertIsNotNone(t, text)
        self.assertIsNone(t.problem, f"{text!r}: {t.problem}")
        self.assertEqual(t.notation(), notation, f"{text!r}\n{t}")
        return t

    def unreadable(self, text: str, *fragments: str):
        t = translate(text, self.world)
        self.assertIsNotNone(t, text)
        self.assertIsNone(t.question, f"{text!r} read as {t.notation()}")
        for f in fragments:
            self.assertIn(f, t.problem)
        return t


class TestProbability(Case):
    world_text = ALARM

    def test_chance_that(self):
        self.reads("What's the chance that there is a burglary?", "P(burglary)")

    def test_probability_of(self):
        self.reads("probability of an earthquake", "P(earthquake)")

    def test_likelihood(self):
        self.reads("what is the likelihood the alarm goes off", "P(alarm)")

    def test_odds(self):
        self.reads("what are the odds of a burglary", "P(burglary)")

    def test_how_likely(self):
        self.reads("How likely is a burglary?", "P(burglary)")

    def test_how_likely_is_it_that(self):
        self.reads("how likely is it that the alarm rings", "P(alarm)")

    def test_will(self):
        self.reads("will mary call?", "P(calls(mary))")

    def test_is_x_likely(self):
        self.reads("is an earthquake likely?", "P(earthquake)")

    def test_bare(self):
        self.reads("burglary?", "P(burglary)")

    def test_tense_and_stemming(self):
        self.reads("did the alarm go off?", "P(alarm)")
        self.reads("did john call", "P(calls(john))")

    def test_fuzzy_token(self):
        self.reads("what are the odds of a quake", "P(earthquake)")

    def test_conjunction_target(self):
        self.reads("will john and mary call", "P((calls(john), calls(mary)))")

    def test_negated_target(self):
        self.reads("what's the chance the alarm doesn't ring", "P(not alarm)")


class TestConditioning(Case):
    world_text = ALARM

    def test_given(self):
        self.reads("what's the chance of a burglary given the alarm rings",
                   "P(burglary | alarm)")

    def test_if_and(self):
        self.reads("how likely is a burglary if john calls and mary calls",
                   "P(burglary | calls(john), calls(mary))")

    def test_shared_verb(self):
        self.reads("is there a burglary given that john and mary called?",
                   "P(burglary | calls(john), calls(mary))")

    def test_when(self):
        self.reads("will mary call when there is an earthquake", "P(calls(mary) | earthquake)")

    def test_assuming(self):
        self.reads("will john call assuming there is no burglary", "P(calls(john) | not burglary)")

    def test_statements_before_question(self):
        self.reads("John called. Mary called too. Was there a burglary?",
                   "P(burglary | calls(john), calls(mary))")

    def test_leading_condition(self):
        self.reads("If the alarm rings, will john call?", "P(calls(john) | alarm)")

    def test_negations(self):
        self.reads("will the alarm ring if there isn't an earthquake", "P(alarm | not earthquake)")
        self.reads("will the alarm ring if there was never a burglary", "P(alarm | not burglary)")
        self.reads("will mary call if john didn't call", "P(calls(mary) | not calls(john))")

    def test_unless(self):
        self.reads("will the alarm ring unless there is a burglary", "P(alarm | not burglary)")


class TestSprinkler(Case):
    world_text = SPRINKLER

    def test_doesnt_rain(self):
        self.reads("will the grass be wet if it doesn't rain", "P(wet_grass | not rain)")

    def test_without(self):
        self.reads("is the grass wet without rain", "P(wet_grass | not rain)")

    def test_raining_stem(self):
        self.reads("what's the chance it is raining given the grass is wet", "P(rain | wet_grass)")

    def test_antonym(self):
        self.reads("is the grass dry if the sprinkler is off", "P(not wet_grass | not sprinkler)")


class TestInterventions(Case):
    world_text = SPRINKLER

    def test_make(self):
        self.reads("what is the chance it rains if we make the grass wet", "P(rain | do(wet_grass))")

    def test_force(self):
        self.reads("will it rain if I force the sprinkler on", "P(rain | do(sprinkler))")

    def test_turn_on(self):
        self.reads("what if we turn on the sprinkler, will it rain?", "P(rain | do(sprinkler))")

    def test_prevent(self):
        self.reads("is the grass wet if we prevent the rain", "P(wet_grass | do(not rain))")

    def test_make_sure_not(self):
        self.reads("will the grass be wet if we make sure it doesn't rain", "P(wet_grass | do(not rain))")

    def test_suppose_we_set(self):
        self.reads("Suppose we set the sprinkler on. What's the probability that it rains?",
                   "P(rain | do(sprinkler))")

    def test_mixed(self):
        self.reads("will the grass be wet given it is cloudy and we turn off the sprinkler",
                   "P(wet_grass | do(not sprinkler), cloudy)")


class TestCommute(Case):
    world_text = COMMUTE

    def test_forecast(self):
        self.reads("will I be late if the forecast says rain?", "P(late | forecast(rain))")

    def test_what_if_i(self):
        self.reads("what if I leave early, will I be late?", "P(late | do(leave_early))")

    def test_observed_leave_early(self):
        self.reads("will I be late if I leave early", "P(late | leave_early)")

    def test_verb_in_phrase_is_not_an_intervention(self):
        self.reads("I set an alarm. will I oversleep?", "P(overslept | set_alarm)")

    def test_constant_in_phrase(self):
        self.reads("will I take the train", "P(take(train))")

    def test_which_lifts_ground_phrases(self):
        self.reads("which one do I take if it rains?", "P(take(X) | rain)")


class TestCounterfactuals(Case):
    world_text = SPRINKLER

    def test_statements_then_would(self):
        self.reads("The grass is wet and the sprinkler was on. Would the grass have been wet if the sprinkler hadn't been on?",
                   "P(wet_grass @ not sprinkler | wet_grass, sprinkler)")

    def test_had_first(self):
        self.reads("had the sprinkler not been on, would the grass be wet?",
                   "P(wet_grass @ not sprinkler | wet_grass, sprinkler)")

    def test_still_false(self):
        self.reads("would the grass still be wet if the sprinkler had been false",
                   "P(wet_grass @ not sprinkler | wet_grass, sprinkler)")

    def test_had_been_off(self):
        self.reads("would the grass still be wet if the sprinkler had been off",
                   "P(wet_grass @ not sprinkler | wet_grass, sprinkler)")

    def test_if_hadnt_leading(self):
        self.reads("if it hadn't rained, would the grass have been wet?",
                   "P(wet_grass @ not rain | wet_grass, rain)")

    def test_without(self):
        self.reads("would the grass have been wet without the rain",
                   "P(wet_grass @ not rain | wet_grass, rain)")

    def test_positive_antecedent(self):
        self.reads("It didn't rain. Would the grass have been wet if it had rained?",
                   "P(wet_grass @ rain | not rain, wet_grass)")


class TestWhy(Case):
    world_text = SPRINKLER

    def test_why(self):
        self.reads("why is the grass wet?", "why P(wet_grass)")

    def test_explain_given(self):
        self.reads("explain the grass is wet given it is cloudy", "why P(wet_grass | cloudy)")

    def test_explain_why(self):
        self.reads("explain why it rains", "why P(rain)")

    def test_statement_then_why(self):
        self.reads("The grass is wet. Why?", "why P(wet_grass)")


class TestTemplates(Case):
    world_text = EPIDEMIC

    def test_who(self):
        t = self.reads("who is likely to be infected on day 3?", "P(infected(P, 3))")
        self.assertIn("P", t.question.varnames)

    def test_which_person(self):
        self.reads("which person is vaccinated?", "P(vaccinated(P))")

    def test_who_object_slot(self):
        self.reads("who meets carol", "P(meets(P, carol))")

    def test_two_slots_in_order(self):
        self.reads("does alice meet bob", "P(meets(alice, bob))")
        self.reads("will bob meet alice", "P(meets(bob, alice))")

    def test_number_word(self):
        self.reads("is bob infected on day three", "P(infected(bob, 3))")

    def test_slots_in_conditions(self):
        self.reads("will carol be infected on day 2 if alice is infected on day 0",
                   "P(infected(carol, 2) | infected(alice, 0))")

    def test_what_if_we_verb(self):
        self.reads("what if we vaccinate alice, is bob infected on day 2",
                   "P(infected(bob, 2) | do(vaccinated(alice)))")

    def test_prevent_with_slot(self):
        self.reads("is bob infected on day 2 if we prevent bob from being vaccinated",
                   "P(infected(bob, 2) | do(not vaccinated(bob)))")

    def test_unknown_constant(self):
        self.unreadable("is dave infected on day 2", "dave")

    def test_open_slot_in_evidence(self):
        self.unreadable("is bob vaccinated given someone is infected on day 1", "unspecified")


GENETICS = """
person(alice). person(bob). person(carol).
0.1::carrier(P) :- person(P).
0.5::affected(carol) :- carrier(alice), carrier(bob).
describe(carrier(X), "X is a carrier").
describe(affected(X), "X is affected").
"""

MEDICAL = """
disease(flu). disease(cold).
0.1::ill(D) :- disease(D).
0.8::symptom(fever) :- ill(flu).  0.6::symptom(cough) :- ill(cold).
0.3::symptom(fatigue) :- ill(flu).
0.4::recovers :- takes(a).  0.5::takes(a); 0.5::takes(b).
describe(ill(D), "the patient has D").
describe(symptom(S), "the patient has a S").
describe(takes(a), "the patient takes treatment a").
describe(takes(b), "the patient takes treatment b").
describe(recovers, "the patient recovers").
"""


class TestEntities(Case):
    world_text = GENETICS

    def test_shared_predicate(self):
        self.reads("if alice and bob are carriers, what's the chance carol is affected",
                   "P(affected(carol) | carrier(alice), carrier(bob))")

    def test_lone_name_is_ambiguous(self):
        self.unreadable("is alice likely", "ambiguous")


class TestBareEntities(Case):
    world_text = MEDICAL

    def test_bare_constants(self):
        self.reads("what is the probability of flu given fever and cough",
                   "P(ill(flu) | symptom(fever), symptom(cough))")

    def test_articles_and_negation(self):
        self.reads("does the patient have the flu if they have a fever and a cough but no fatigue",
                   "P(ill(flu) | symptom(fever), symptom(cough), not symptom(fatigue))")

    def test_letter_label(self):
        self.reads("does the patient recover if they take treatment b", "P(recovers | takes(b))")


class TestProblems(Case):
    world_text = ALARM

    def test_nothing_matches(self):
        self.unreadable("will it snow tomorrow", "snow")

    def test_closest_candidates(self):
        t = self.unreadable("will the house alarm explode")
        self.assertIn("closest", t.problem)

    def test_what_if_without_question(self):
        self.unreadable("What if we prevent the burglary?", "not what to estimate")

    def test_empty(self):
        self.assertIsNone(translate("   ", self.world))

    def test_str_shows_reading(self):
        t = translate("will mary call if the alarm rings", self.world)
        text = str(t)
        self.assertIn("I read that as: P(calls(mary) | alarm)", text)
        self.assertIn('phrase "P calls"', text)


class TestAmbiguity(Case):
    world_text = AMBIGUOUS

    def test_tie_between_atoms(self):
        t = self.unreadable("is it red", "ambiguous")
        self.assertEqual(len(t.candidates), 2)

    def test_disambiguated(self):
        self.reads("is the light red", "P(red_light)")


class TestNotation(Case):
    world_text = ALARM

    def test_passthrough(self):
        t = self.reads("P(burglary | calls(john), do(not earthquake))",
                       "P(burglary | do(not earthquake), calls(john))")
        self.assertEqual(t.pattern, "notation")

    def test_bare_bar(self):
        self.reads("burglary | alarm", "P(burglary | alarm)")

    def test_why_notation(self):
        self.reads("why P(alarm | burglary)", "why P(alarm | burglary)")


class TestNameFallback(Case):
    world_text = "0.3::power_outage.  0.9::dark :- power_outage."

    def test_predicate_names_without_describe(self):
        self.reads("is there a power outage if it is dark?", "P(power_outage | dark)")


def bundled(name: str):
    path = WORLDS_DIR / f"{name}.lm"
    return unittest.skipUnless(path.exists(), f"{path} not present")


class BundledCase(Case):
    name = ""

    @classmethod
    def setUpClass(cls):
        cls.world = World.load(WORLDS_DIR / f"{cls.name}.lm")


@bundled("alarm")
class TestBundledAlarm(BundledCase):
    name = "alarm"

    def test_try_lines(self):
        self.reads("John and Mary both called. What's the chance there was a burglary?",
                   "P(burglary | calls(john), calls(mary))")
        self.reads("who will call if there is a burglary?", "P(calls(P) | burglary)")
        self.reads("will mary phone if we make the alarm go off", "P(calls(mary) | do(alarm))")
        self.reads("why would mary call?", "why P(calls(mary))")


@bundled("sprinkler")
class TestBundledSprinkler(BundledCase):
    name = "sprinkler"

    def test_try_lines(self):
        self.reads("did it rain, given the grass is wet?", "P(rain | wet_grass)")
        self.reads("will it rain if we turn on the sprinkler", "P(rain | do(sprinkler))")
        self.reads("The grass is wet and the sprinkler ran. Would the grass be wet had the sprinkler been off?",
                   "P(wet_grass @ not sprinkler | wet_grass, sprinkler)")


@bundled("commute")
class TestBundledCommute(BundledCase):
    name = "commute"

    def test_try_lines(self):
        self.reads("will I be late if the forecast says rain?", "P(late | forecast(rain))")
        self.reads("what if I leave early, will I be late?", "P(late | do(leave_early))")
        self.reads("how will I travel if rain is forecast?", "P(take(M) | forecast(rain))")
        self.reads("am I in trouble if I don't set an alarm", "P(in_trouble | not set_alarm)")


if __name__ == "__main__":
    unittest.main()
