"""What the `frame` reader makes of plain English, on a world small enough to read at a glance."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reader import Context, WorldInfo  # noqa: E402
from reader.frame import read  # noqa: E402

INFO = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": a, "probabilistic": True}
                   for n, a in [("rain", 0), ("late", 0), ("set_alarm", 0), ("take", 1)]],
    "domains": {"take/1/0": ["bike", "car", "train"]},
    "atoms": ["rain", "late", "set_alarm", "take(bike)", "take(car)", "take(train)"],
    "describe": [],
})


def readings(text: str) -> list[str]:
    return read(text, Context(INFO)).readings


def test_bare_probability():
    assert readings("How likely is it that I am late?") == ["P(late)"]
    assert readings("late?") == ["P(late)"]


def test_a_condition_about_the_world_is_an_observation():
    assert readings("If it rains, will I be late?") == ["P(late | rain)"]
    assert readings("It is raining. What are the odds I'm late?") == ["P(late | rain)"]
    assert readings("how likely am i to be late when it rains") == ["P(late | rain)"]


def test_negation():
    assert readings("Given that it does not rain, how likely am I to be late?") == ["P(late | not rain)"]


def test_a_hypothetical_choice_is_an_intervention():
    assert readings("What if I take the car, will I be late?") == ["P(late | do(take(car)))"]
    assert readings("Suppose I make sure it rains. Will I be late?") == ["P(late | do(rain))"]


def test_if_i_act_is_read_both_ways():
    assert readings("If I take the car, will I be late?") == ["P(late | do(take(car)))", "P(late | take(car))"]


def test_given_that_i_act_is_an_observation():
    assert readings("Given that I take the car, how likely am I to be late?") == ["P(late | take(car))"]


def test_counterfactual_keeps_the_stated_facts_as_evidence():
    assert readings("It rained and I was late. Had it not rained, would I have been late?") == [
        "P(late @ not rain | late, rain)"]
    assert readings("rain, late. no rain - still late?") == ["P(late @ not rain | late, rain)"]


def test_a_counterfactual_with_a_third_stated_fact_is_not_guessed_at():
    assert readings("It rained, I set the alarm, and I was late. Had it not rained, would I have been late?") == []


def test_a_stated_fact_said_again_in_its_good_state_is_the_premise_undone():
    trains = WorldInfo.from_dict({
        "predicates": [{"name": n, "arity": a, "probabilistic": True}
                       for n, a in [("train_delayed", 0), ("in_trouble", 0), ("take", 1)]],
        "domains": {"take/1/0": ["car", "train"]},
        "atoms": ["train_delayed", "in_trouble", "take(car)", "take(train)"],
        "describe": [],
    })
    assert read("train delayed, i was in trouble. on time train - still trouble?", Context(trains)).readings == [
        "P(in_trouble @ not train_delayed | in_trouble, train_delayed)"]


def test_had_after_the_question_marks_the_counterfactual():
    assert readings("Given that rain fell and I was late, would I have been late had rain not fallen?") == [
        "P(late @ not rain | late, rain)"]


def test_which_asks_for_a_distribution():
    assert readings("If it rains, which do I take?") == ["P(take(X) | rain)"]


def test_how_do_i_get_there_asks_what_i_take():
    assert readings("How will I get to the office if it rains?") == ["P(take(X) | rain)"]
    assert readings("It is raining. Which way do I travel?") == ["P(take(X) | rain)"]


def test_the_asked_for_value_counts_against_a_stray_world_word():
    assert readings("If it rains, which do the people who are late take?") == ["P(take(X) | rain)"]


def test_why_asks_for_an_explanation():
    assert readings("Why would I be late if it rains?") == ["why P(late | rain)"]


def test_point_to_and_follow_from_name_the_condition():
    assert readings("Explain why being late would point to rain.") == ["why P(rain | late)"]
    assert readings("Explain why being late would follow from rain.") == ["why P(late | rain)"]


def test_unknown_words_are_not_guessed_at():
    assert readings("Will the stock market crash?") == []
    assert readings("If the bridge is closed, will I be late?") == []


OUTBREAK = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": 2, "probabilistic": True} for n in ("recovers", "recovered")],
    "domains": {"recovers/2/0": ["ann", "ben"], "recovers/2/1": ["1", "2"],
                "recovered/2/0": ["ann", "ben"], "recovered/2/1": ["1", "2"]},
    "atoms": [f"{p}({who}, {d})" for p in ("recovers", "recovered") for who in ("ann", "ben") for d in "12"],
    "describe": [],
})


def test_tense_and_aspect_pick_between_two_forms_of_one_verb():
    def read_outbreak(text):
        return read(text, Context(OUTBREAK)).readings
    assert read_outbreak("Ann recovered on day 2. Has Ben recovered by day 2?") == [
        "P(recovered(ben, 2) | recovers(ann, 2))"]
    assert read_outbreak("Is Ben recovering on day 1?") == ["P(recovers(ben, 1))"]


RELEASE = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": 0, "probabilistic": True} for n in ("tests_flaky", "weekend_ruined", "outage")],
    "domains": {},
    "atoms": ["tests_flaky", "weekend_ruined", "outage"],
    "describe": [],
})


def test_a_positive_word_can_deny_a_negative_predicate():
    def read_release(text):
        return read(text, Context(RELEASE)).readings
    assert read_release("The tests are reliable. Is there an outage?") == ["P(outage | not tests_flaky)"]
    assert read_release("My weekend turned out fine. Was there an outage?") == ["P(outage | not weekend_ruined)"]


ALARM = WorldInfo.from_dict({
    "predicates": [{"name": "alarm", "arity": 0, "probabilistic": True},
                   {"name": "power_lost", "arity": 0, "probabilistic": True},
                   {"name": "calls", "arity": 1, "probabilistic": True}],
    "domains": {"calls/1/0": ["john", "mary"]},
    "atoms": ["alarm", "power_lost", "calls(john)", "calls(mary)"],
    "describe": [],
})


def test_a_silent_alarm_or_kept_power_is_a_denial():
    def read_alarm(text):
        return read(text, Context(ALARM)).readings
    assert read_alarm("Suppose the alarm is forced to stay silent. Does Mary call?") == [
        "P(calls(mary) | do(not alarm))"]
    assert read_alarm("We kept our power. Does John call?") == ["P(calls(john) | not power_lost)"]


GRID = WorldInfo.from_dict({
    "predicates": [{"name": "powered", "arity": 1, "probabilistic": True}],
    "domains": {"powered/1/0": ["north", "south"]},
    "atoms": ["powered(north)", "powered(south)"],
    "describe": [],
})


def test_losing_something_denies_it():
    def read_grid(text):
        return read(text, Context(GRID)).readings
    assert read_grid("If the north loses power, is the south powered?") == ["P(powered(south) | not powered(north))"]
    assert read_grid("Which district loses power?") == []


LOOPS = WorldInfo.from_dict({
    "predicates": [{"name": "leaks", "arity": 1, "probabilistic": True}],
    "domains": {"leaks/1/0": ["pump_a", "pump_b"]},
    "atoms": ["leaks(pump_a)", "leaks(pump_b)"],
    "describe": [],
})


def test_an_ordinal_names_a_lettered_constant():
    assert read("The first pump leaks. Does the second pump leak?", Context(LOOPS)).readings == [
        "P(leaks(pump_b) | leaks(pump_a))"]




PATIENT_ZERO = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": a, "probabilistic": True}
                   for n, a in [("patient_zero", 1), ("recovers", 2)]],
    "domains": {"patient_zero/1/0": ["ann", "bob"], "recovers/2/0": ["ann", "bob"], "recovers/2/1": ["0", "6"]},
    "atoms": ["patient_zero(ann)", "patient_zero(bob)", "recovers(ann, 0)", "recovers(ann, 6)",
              "recovers(bob, 0)", "recovers(bob, 6)"],
    "describe": [],
})


NEIGHBOURS = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": a, "probabilistic": True}
                   for n, a in [("alarm", 0), ("earthquake", 0), ("calls", 1)]],
    "domains": {"calls/1/0": ["john", "mary"], "neighbour/1/0": ["john", "mary"]},
    "atoms": ["alarm", "earthquake", "calls(john)", "calls(mary)"],
    "describe": [],
})


def test_which_asks_for_a_value_even_when_the_question_names_another_atom():
    assert read("No earthquake. Which neighbour will phone me about the alarm?", Context(NEIGHBOURS)).readings == [
        "P(calls(X) | not earthquake)"]


KIDS = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": a, "probabilistic": True}
                   for n, a in [("both_boys", 0), ("some_child_is_a", 1), ("child", 1), ("met_child_is", 1)]],
    "domains": {"some_child_is_a/1/0": ["boy", "girl"], "child/1/0": ["older", "younger"],
                "met_child_is/1/0": ["boy", "girl"]},
    "atoms": ["both_boys", "some_child_is_a(boy)", "some_child_is_a(girl)", "child(older)", "child(younger)",
              "met_child_is(boy)", "met_child_is(girl)"],
    "describe": [],
})


def test_an_irregular_plural_names_its_singular():
    assert read("How likely is it that one of the children is a boy?", Context(KIDS)).readings == [
        "P(some_child_is_a(boy))"]


def test_a_number_word_inside_a_name_is_part_of_the_name():
    assert read("If Ann does not recover on day 6, who was patient zero?", Context(PATIENT_ZERO)).readings == [
        "P(patient_zero(X) | not recovers(ann, 6))"]


def test_a_verb_names_its_able_adjective():
    roads = WorldInfo.from_dict({
        "predicates": [{"name": n, "arity": a, "probabilistic": True} for n, a in [("storm", 0), ("reachable", 1), ("jam", 1)]],
        "domains": {"reachable/1/0": ["harbor", "park"], "jam/1/0": ["harbor", "park"]},
        "atoms": ["storm", "reachable(harbor)", "reachable(park)", "jam(harbor)", "jam(park)"],
        "describe": [],
    })
    assert read("If there is a storm, can I reach the harbor?", Context(roads)).readings == [
        "P(reachable(harbor) | storm)"]




GARDEN = WorldInfo.from_dict({
    "predicates": [{"name": n, "arity": 0, "probabilistic": True} for n in ("rain", "wet_grass")],
    "domains": {}, "atoms": ["rain", "wet_grass"], "describe": [],
})


def test_a_preventing_verb_after_we_is_an_intervention_only():
    assert read("is the grass wet if we prevent the rain", Context(GARDEN)).readings == ["P(wet_grass | do(not rain))"]
