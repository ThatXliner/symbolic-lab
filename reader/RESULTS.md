# Benchmark results

Scores from `python3 bench/score.py`. A correct reading scores +1, abstaining 0, one of two ambiguous readings +0.5, and a wrong reading −1. "No describe" means the world's `describe/2` facts were removed, which is the case that matters for a world nobody wrote phrases for. The test split is five worlds no reader was tuned on, and it is run rarely.

## Round 0: the candidates

| Reader | Dev, describe | Dev, no describe | Held-out writer, no describe | Wrong, dev no describe | ms/question |
| --- | --- | --- | --- | --- | --- |
| Baseline, today's `nl.py` | +0.142 | +0.135 | +0.218 | 13.3% | 0.3 |
| A, `nl.py` behind a synonym and typo rewrite | +0.141 | +0.153 | +0.233 | 13.9% | 0.4 |
| **B, `frame`: chart parser to a question frame** | **+0.690** | **+0.666** | **+0.617** | **3.9%** | 0.3 |
| C, `nearest`: nearest generated question | +0.331 | +0.322 | +0.356 | 14.1% | 1.5 |
| B, falling back to C when B abstains | +0.676 | +0.655 | +0.602 | 8.6% | 0.8 |

B wins. The hybrid reads more questions correctly (73.9% against 70.4%) but more than doubles the wrong readings, so it scores lower.

Test split, no describe, measured once before the race: baseline +0.141 (27.1% correct, 13.1% wrong), A +0.151.

## Round 1: the improvement loop

Three agents, each in its own git worktree, attacked one failure class each: lexical gaps, near-duplicate atoms and negation, and the weakest question kinds. The coordinator re-measured every commit and kept those that raised dev with no regressions: 6 from the first agent, 5 of 6 from the second, 10 of 11 from the third.

| `frame` | Dev, no describe | Held-out writer, no describe | **Test, no describe** | Test, describe | Test wrong, no describe |
| --- | --- | --- | --- | --- | --- |
| Round 0 (`5ca5151`) | +0.666 | +0.617 | **+0.401** | +0.559 | 11.4% |
| Round 1 (`d974a3b`) | +0.718 | +0.667 | **+0.394** | +0.562 | 12.1% |

(Dev here is all 13 bundled worlds, as the round ran. Since then three of them are a separate `val-worlds` split, so later dev numbers are not comparable to this column.)

**Round 1 overfit.** It gained 0.052 on dev and lost 0.007 on worlds nobody tuned on. The guard was a held-out writer, which holds out a style, not a world. The agents studied dev misses and added vocabulary those worlds use, such as outage/downtime and flaky/unreliable. That helps every writer on the dev worlds and does nothing for a new world. The keep rule now also requires that a held-out set of dev worlds (`val-worlds`: deploy, genetics, weather) not fall. Those three were visible to rounds 0 and 1, so they score higher than the test worlds (+0.669 against +0.394). Fresh, never-seen validation worlds would make a cleaner guard.

**Cost of round 1.** Three agents ran in parallel for 16 minutes of wall time and used about 628,000 tokens between them (137k, 227k and 264k), plus the coordinator's merging. Parallel agents collided twice. One renamed a helper the others still called, and two defined test fixtures with the same names. The text merged cleanly both times and broke at run time, which the score and tests caught.

## Reference, not shipped

| Reader | Test, no describe | Correct | Wrong |
| --- | --- | --- | --- |
| Claude translator (Opus via the `claude` CLI, same world data and reading rules) | +0.894 | 94.7% | 5.3% |
| Small embedding model (bge-small-en-v1.5, 33M parameters), nearest rendering of generated questions | −0.524 | 23.7% | 76.1% |

The Claude line is what the no-weights rule costs: the gap between the best rule reader and a language model on worlds neither has seen. Some of Claude's misses look like benchmark noise (the `sprint` world has both `engineer_sick` and `cause(engineer_sick)`, which English barely separates), so its true accuracy is probably a little higher.

The embedding line says a small model used naively is worse than rules here. It never abstains, and a sentence embedding blurs exactly what this task turns on: which atom is the target and which the condition, and observing versus acting. It rates "will I be late if it pours" closer to "probability of rain given late" (0.711) than to "probability of late given rain" (0.688). It does not rule out using embeddings inside a rule reader, for instance to ground a parsed span to an atom, which has not been measured.
