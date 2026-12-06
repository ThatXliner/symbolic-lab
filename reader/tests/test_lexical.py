"""The shared word layer: normalizing chat English, stemming, and synonyms."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reader.lexical import normalize, related, stem  # noqa: E402


def test_ill_is_an_adjective_after_a_linking_word_and_i_will_before_a_verb():
    assert normalize("the patient is ill with covid") == "the patient is ill with covid"
    assert normalize("she fell ill") == "she fell ill"
    assert normalize("is the boss ill?") == "is the boss ill"
    assert normalize("how likely is it ill take the car") == "how likely is it i will take the car"


def test_stem_knows_irregular_verbs():
    assert [stem(w) for w in ("wore", "rang", "broke", "fell", "went", "stolen")] == [
        "wear", "ring", "break", "fall", "go", "steal"]



def test_stem_leaves_dictionary_words_that_only_look_comparative():
    assert [stem(w) for w in ("trigger", "corner", "summer", "hotter", "jammed")] == [
        "trigger", "corner", "summer", "hot", "jam"]



def test_a_machine_that_dies_fails():
    assert "fail" in related("die")



def test_everyday_stand_ins_wordnet_misses_are_related():
    assert "wet" in related("damp")
    assert "accident" in related("crash")
    assert "burglary" in related("rob")
    assert "late" in related("tardy")
    assert "stress" in related("pressure")
    assert "rain" not in related("wet")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
