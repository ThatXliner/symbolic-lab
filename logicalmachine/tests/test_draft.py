import unittest

from logicalmachine import draft

GOOD = """\
```prolog
%% title: Will it rain?
%% try: P(wet)
%% try: P(rain | wet)
%% try: P(wet | do(sprinkler))
0.3::rain.
0.4::sprinkler.
0.9::wet :- rain.
0.8::wet :- sprinkler.
```
"""

BROKEN = """\
```prolog
%% title: Will it rain?
%% try: P(wet)
%% try: P(rain | wet)
%% try: P(wet | soaked)
0.3::rain.
0.9::wet :- rain
```
"""


class FakeModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, system, messages):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)


class DraftTest(unittest.TestCase):
    def test_clean_draft_is_accepted_in_one_round(self):
        model = FakeModel(GOOD)
        result = draft.draft("rain", model)
        self.assertTrue(result.check.ok)
        self.assertEqual(result.rounds, 1)
        self.assertEqual(dict(result.check.answers)["P(rain | wet)"], "0.5552")  # 0.3·(1 − 0.1·0.2) / (1 − 0.73·0.68)

    def test_engine_errors_go_back_to_the_model(self):
        model = FakeModel(BROKEN, GOOD)
        result = draft.draft("rain", model)
        self.assertEqual(result.rounds, 2)
        self.assertTrue(result.check.ok)
        followup = model.calls[1][-1]["content"]
        self.assertIn("does not load", followup)

    def test_unknown_predicates_and_trivial_answers_are_problems(self):
        c = draft.check("%% title: t\n%% try: P(a)\n%% try: P(b)\n%% try: P(a | zz)\n0.5::a.\nb.\n")
        self.assertEqual(len(c.problems), 2)
        self.assertTrue(any("exactly 1" in p for p in c.problems))
        self.assertTrue(any("zz/0" in p for p in c.problems))

    def test_gives_up_after_the_round_limit(self):
        model = FakeModel(BROKEN, BROKEN)
        result = draft.draft("rain", model, rounds=2)
        self.assertFalse(result.check.ok)
        self.assertEqual(len(model.calls), 2)

    def test_system_prompt_includes_example_worlds(self):
        self.assertIn("Will I be late to work tomorrow?", draft.system_prompt())


if __name__ == "__main__":
    unittest.main()
