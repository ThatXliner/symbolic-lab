# Brief for candidate reader builders

## Goal

The user wants logicalmachine's English reader to be as natural and flexible as pybot, with no model weights, and chosen by benchmark score rather than by taste. Several candidate readers compete on one benchmark. You build one of them. Its score, not its elegance, decides whether it ships.

## The task

A reader turns an English question about a world into logicalmachine's question notation:

- `P(late)`, `P(late | rain, not set_alarm)` for observations, `P(late | do(take(car)))` for interventions, `P(late @ not rain | late, rain)` for counterfactuals, `P(take(X) | rain)` for distributions over a variable, and `why P(late | rain)` for explanations.
- Reading rules, which define the answer key: plain conditions about the world are observations. An agent acting or a hypothetical choice ("what if I", "if I make sure", "suppose I", "should I") is `do()`. "If I X" with a person as subject and nothing else to settle it is genuinely ambiguous, so return both the observe and the `do()` readings. "Given that I X" is an observation. "had / would have / if only" is a counterfactual whose evidence is exactly the facts the sentence states. See `reader/bench/WRITERS.md` for the full rules the test data was written under.

## Interface

Write a module with one function, and nothing it needs outside the `reader` package and the Python standard library:

```python
from reader import Context, Reading

def read(text: str, ctx: Context) -> Reading: ...
```

- `ctx.info` is a `reader.WorldInfo`: the world's predicates, argument domains, askable ground atoms, and `describe` phrases, which are empty in the no-describe condition. Use only `ctx.info`. `ctx.world` exists only for the baseline adapter, and your reader must not touch it.
- Return `Reading(readings=[...])` with notation strings: none to abstain, one normally, two for a genuinely ambiguous observe-or-act sentence. Fill `trace` with a few lines explaining the reading, `unknown` with words you could not place, and `closest` with near-miss readings when you abstain.
- `reader/reader/lexical.py` is a shared layer you may use: normalization, chat-speak, stemming, WordNet synonyms and antonyms, typo repair, and a per-world lexicon from predicate names. Do not edit it. If you need a change there, describe it in your report.

## Scoring

```bash
cd /Users/me/Developer/mine/logicalmachine/reader
python3 bench/score.py --reader <your name> --details --misses 30
```

A correct reading scores +1, abstaining 0, one of two ambiguous readings +0.5, and a wrong reading −1. A silently wrong reading costs more than an honest "I can't read that", so abstain when unsure. The number that matters most is the `dev no-describe` score, because the real use is a world nobody wrote phrases for. `dev describe` matters too.

The baseline (today's `logicalmachine/nl.py`) is registered as `baseline`. Beat it.

## Rules

- Tune only on the dev split, which is the default. Never pass `--split test`. Never open `bench/data/w4/` or the data files for the test worlds (sourdough, dinner, garden, hiking, sprint). Those are held out, and peeking would make the race meaningless.
- No hard-coded vocabulary for a particular world, such as "pours means rain in commute". Everything world-specific must come from `ctx.info`. General English knowledge (question words, intervention verbs, chat-speak) is fine.
- Stay at or under a few milliseconds per question.
- Write only your own module and an optional `reader/tests/test_<name>.py`. Other agents are working in this checkout at the same time. Do not run git commands that change state.
- The writers are still adding data, so rerun the score near the end.

## Report

In under 300 words: your final `dev` scores (describe and no-describe) with the per-kind lines, how your reader works, the three biggest remaining failure classes with one example each, and any change to `lexical.py` you think would help, with the evidence.
