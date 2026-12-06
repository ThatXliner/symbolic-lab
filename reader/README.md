# reader

How well can rules alone read English questions about a world they have never seen?

`reader` turns questions like "am i gonna be late when it pours?" into logicalmachine's notation, `P(late | rain)`. It has no trained model and no dependencies, it works offline, and it runs in the browser playground. logicalmachine uses it for every English question.

Nothing about its design was chosen up front. Three readers competed on a benchmark of 4,836 English paraphrases, and the one that scored best ships. Every number below comes from `python3 bench/score.py`.

## Where it stands

The headline number is the test split: five worlds that no reader was tuned on, with their `describe` facts removed, so the reader has only the world's own predicate names to go on. A correct reading scores +1, an honest "I can't read that" 0, and a wrong reading −1.

| Reader | Test score | Correct | Wrong |
| --- | --- | --- | --- |
| Before this package: logicalmachine's old `nl.py` | +0.141 | 27.1% | 13.1% |
| **`frame`, the winner, as shipped** | **+0.394** | **51.5%** | **12.1%** |
| Reference, not shipped: Claude translating | +0.894 | 94.7% | 5.3% |
| Reference, not shipped: a small embedding model | −0.524 | 23.7% | 76.1% |

On new worlds the reader gets about half of all questions right, nearly twice the old reader's rate. A language model gets 95%, so rules alone cost about half the questions today. The embedding model was worse than either: a sentence embedding blurs which atom is the target and which is the condition, which is most of this task. [RESULTS.md](RESULTS.md) has every candidate's numbers, by split and by question kind.

## How the winner works

`frame` (`reader/frame.py`) is a chart parser over a small grammar of question structure.

1. **Normalize.** Expand contractions and chat-speak, and tag marker words: question words, condition words (if, given, when), intervention verbs (make sure, prevent), and counterfactual words (had, would have).
2. **Parse.** A memoized top-down chart parser labels the sentence's spans as the target, conditions with their mode (observed, acted on, or ambiguous), and stated facts.
3. **Ground.** Each span is matched to one of the world's atoms. The matcher uses predicate-name words, constants, stems, an irregular-verb table, WordNet synonyms, a hand-written table of everyday paraphrases, and antonyms for polarity. The parse whose spans ground best wins.
4. **Abstain.** If a span grounds to nothing, the reader says so and lists the words it didn't know, rather than guessing.

The shared English layer (`reader/lexical.py`) is available to any reader. It holds tokenizing, stemming, typo repair toward the world's own words, and WordNet distilled from Open English WordNet (CC-BY 4.0, 1.5 MB gzipped, attribution in `reader/data/WORDNET_LICENSE`).

## The benchmark

`bench/` builds and scores the test data.

- **Questions.** `make_menu.py` draws about 24 questions per world across 18 worlds, mixing plain probabilities, observations, `do()`, counterfactuals, distributions, and `why`. Each is checked to run and to give an answer strictly between 0 and 1. Eleven whose observe form had no answer are excluded (`excluded.json`).
- **Paraphrases.** Four agents on three model families each wrote three paraphrases of every question, under the reading rules in `WRITERS.md`. One writer is held out of tuning entirely. Claude wrote test data, but never runs when a question is read.
- **Splits.** `dev` is the bundled worlds that agents may study. `val-worlds` is three bundled worlds whose misses agents never see. `holdout-writer` is the held-out writer's style. `test` is the five worlds no reader was tuned on, including four drafted fresh with `lm draft`. `legacy` holds the 78 cases of logicalmachine's old English tests, imported by `import_legacy.py`.

```bash
python3 bench/score.py --reader frame --details --misses 20
```

## The improvement loop

Round 1 followed pybot's method. Three agents each attacked one failure class in their own git worktree, and a change was kept only if the score rose with no regressions. It raised dev from +0.666 to +0.718, and it overfit: the test split moved from +0.401 to +0.394. The agents studied dev misses and added vocabulary those worlds use. The keep rule in [LOOP.md](LOOP.md) now also requires that held-out validation worlds not fall. Round 1 used about 628,000 tokens over 16 minutes. Whether to run more rounds, and how many agents, is your call. The fresh-world split is the number to watch.

## Known gaps

From the legacy split, on which the new reader gets 82.1% against the old reader's 96.2%:

- A `why` with no condition ("why is the grass wet?") is not read.
- "unless" is ignored.
- A two-part target ("will john and mary call") reads only the first part.
- "turn on" after "we" or "I" gives both readings instead of `do()` only.

The benchmark never asked these shapes, so the readers never learned them. Adding them to the question menus is the cheapest next step.

## Layout

| Path | What it is |
| --- | --- |
| `reader/frame.py` | The winning reader |
| `reader/lexical.py`, `reader/data/` | The shared English layer and its tables |
| `reader/nearest.py` | Candidate C, nearest generated question (lost) |
| `bench/` | The benchmark, the scorer, the baselines, and the references |
| `tests/` | Behavior tests: `python3 -c` over their `test_` functions (pytest-style) |
| `tools/build_wordnet.py` | Rebuilds the WordNet table from an Open English WordNet release |
