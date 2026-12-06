import unittest

from logicalmachine import World
from logicalmachine.cli import Session
from logicalmachine.nl import translate
from logicalmachine.render import Style


def session(choose=None):
    lines = []
    s = Session(Style(False), out=lambda x: None, choose=choose)
    s.load("commute")
    s.out = lines.append
    return s, lines


class ObservingOrActing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World.load("commute")

    def read(self, text):
        return translate(text, self.world)

    def test_if_i_do_something_has_both_readings(self):
        tr = self.read("will I be late if I take the car?")
        self.assertEqual(tr.notation(), "P(late | take(car))")
        self.assertEqual(tr.as_action.notation(), "P(late | do(take(car)))")

    def test_markers_settle_the_reading(self):
        self.assertIsNone(self.read("given that I take the car, will I be late?").as_action)
        self.assertIsNone(self.read("will I be late given that I take the car?").as_action)
        self.assertEqual(self.read("what if I take the car, will I be late?").notation(), "P(late | do(take(car)))")
        self.assertEqual(self.read("will I be late if I make sure I leave early?").notation(), "P(late | do(leave_early))")

    def test_events_nobody_chooses_are_not_ambiguous(self):
        self.assertIsNone(self.read("will I be late if it rains?").as_action)


class Asking(unittest.TestCase):
    def test_asks_when_the_readings_disagree_and_answers_the_choice(self):
        prompts = []
        s, lines = session(choose=lambda p: (prompts.append(p), "2")[1])
        s.ask("will I be late if I take the car?", timing=False)
        self.assertEqual(len(prompts), 1)
        answers = [l for l in lines if l.startswith("P(")]
        self.assertEqual(len(answers), 1)
        self.assertTrue(answers[0].startswith("P(late | do(take(car))) = 0.2824"))

    def test_without_anyone_to_ask_it_shows_both_answers(self):
        s, lines = session()
        s.ask("will I be late if I take the car?", timing=False)
        answers = [l.split(" = ")[0] for l in lines if l.startswith("P(")]
        self.assertEqual(answers, ["P(late | take(car))", "P(late | do(take(car)))"])

    def test_does_not_ask_when_both_readings_agree(self):
        prompts = []
        s, lines = session(choose=lambda p: (prompts.append(p), "1")[1])
        s.ask("what are the odds I am late if I set an alarm?", timing=False)
        self.assertEqual(prompts, [])
        self.assertTrue(any("same answer" in l for l in lines))


if __name__ == "__main__":
    unittest.main()
