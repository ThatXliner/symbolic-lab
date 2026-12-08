# Numbers benchmark

Which way of writing a world's numbers predicts real outcomes best: a guess, a count, a derivation, or a fit to data? This benchmark decides the policy choices in [docs/NUMBERS_PLAN.md](../../docs/NUMBERS_PLAN.md), section 5, before each feature is built.

Track B, the track that judges sources, uses only real recorded outcomes. A simulator is someone's assumed world, so beating it shows only that a method recovers what was written into it. Tracks A and C, which test the machinery (whether an 80% range holds 80% of the time, and whether it stays honest when the model is wrong), will use simulators, and arrive with ranges in build step 4.

## Track B, real outcomes

**Rain.** NOAA GHCN-Daily records for 15 US stations, 1991-2024, public domain (`fetch_ghcn.py` rebuilds `data/ghcn/`). Each day is a row of three observed atoms: `winter`, `rain_yesterday`, and `rain` (at least 0.3 mm). The world in `tasks.py` has seven numbers, and nine questions are asked of it, including two that reason backwards, such as `P(rain_yesterday | rain)`.

- Methods see training years 1991-2015 and are scored on 2016-2024.
- Splits are by station: dev (5), val (4), test (6), in `splits.json`. Agents read dev results only.
- Budgets are 0, 20, 200, or all training days.
- Guesses were written before anyone looked at the data, by an agent with no tools (`guesses/BRIEF.md`).

```bash
python3 bench/numbers/score.py                  # every method on dev, about 30 s
python3 bench/numbers/score.py --split val
```

`score.py`'s docstring defines the metrics. Results are in [RESULTS.md](RESULTS.md).
