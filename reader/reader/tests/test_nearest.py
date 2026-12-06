from reader import Context, WorldInfo
from reader import nearest

INFO = WorldInfo(
    predicates=(
        {"name": "rain", "arity": 0, "probabilistic": True},
        {"name": "late", "arity": 0, "probabilistic": True},
        {"name": "set_alarm", "arity": 0, "probabilistic": True},
        {"name": "take", "arity": 1, "probabilistic": True},
    ),
    domains={"take/1/0": ["bike", "car", "train"]},
    atoms=("rain", "late", "set_alarm", "take(bike)", "take(car)", "take(train)"),
)
CTX = Context(INFO)


def read(text):
    return nearest.read(text, CTX).readings


def test_plain_probability():
    assert read("how likely is it that I set an alarm?") == ["P(set_alarm)"]


def test_observation_with_if():
    assert read("how likely is it that I am late if it rains?") == ["P(late | rain)"]


def test_negated_evidence():
    assert read("given that I did not set an alarm, how likely is it that I am late?") == ["P(late | not set_alarm)"]


def test_intervention():
    assert read("what if we force it to rain, will I be late?") == ["P(late | do(rain))"]


def test_distribution():
    assert read("given that it rains, which way will I take?") == ["P(take(X) | rain)"]


def test_counterfactual():
    got = read("It rained and I was late. Had it not rained, would I still have been late?")
    assert got == ["P(late @ not rain | late, rain)"]


def test_abstains_on_unrelated_text():
    assert read("what is the capital of france") == []
