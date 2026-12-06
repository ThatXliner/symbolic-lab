# Brief for improvement-loop agents

## Goal

The user wants logicalmachine's English reader to be as natural and flexible as pybot, with no model weights. Pybot got there with a measured loop: agents propose changes, and a change is kept only if the benchmark score rises with no regressions. You are one agent in that loop. Read `reader/BUILDERS.md` for the task, the interface, and the reading rules, and `reader/RESULTS.md` for where things stand.

The current best reader is `frame` (`reader/reader/frame.py`), on top of the shared layer `reader/reader/lexical.py`.

## Acceptance rule

The coordinator re-measures every change on its own and keeps it only if all of these hold:

- `dev` no-describe score rises.
- `dev` describe score does not fall by more than 0.005.
- `holdout-writer` no-describe score does not fall. This catches tuning to the dev writers' style.
- `val-worlds` no-describe score does not fall. This catches tuning to the dev worlds' vocabulary, which round 1 did: it gained 0.052 on dev and lost 0.007 on the test worlds. Look at its total line only, never its misses.
- The `dev` no-describe wrong rate does not rise by more than 0.3 points.

Measure with:

```bash
python3 bench/score.py --reader frame --split dev --details --misses 40
python3 bench/score.py --reader frame --split val-worlds --split holdout-writer
```

`val-worlds` and `holdout-writer` are guards. Look at their total lines only. Do not read their misses, the files in `bench/data/w4/`, or the data for the validation worlds (deploy, genetics, weather), and never pass `--split test`.

## Rules

- Generality first. A rule or table entry must be general English that would help on a world you have never seen. Never write anything keyed to a specific world's atom names. A synonym table of everyday English (damp/wet, pour/rain, crash/accident) is fine; "showers means `rain` in commute" is not.
- Make small, separate commits in your worktree, one idea per commit, each with its before-and-after numbers in the message. The coordinator may keep some and drop others.
- Keep `frame` under a few milliseconds per question, keep the 10 behavior tests in `reader/tests/test_frame.py` passing (run its test functions directly; pytest isn't installed), and add a test for each new behavior.
- Edit only `reader/reader/frame.py`, `reader/reader/lexical.py`, new data files under `reader/reader/data/`, and `reader/tests/`. Do not run `git push`.

## Report

In under 250 words: each commit's hash with its before-and-after numbers on the four lines of the acceptance rule, the ideas you tried that failed, and the failure class you would attack next.
