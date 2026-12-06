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

## Reference, not shipped

| Reader | Test, no describe | Correct | Wrong |
| --- | --- | --- | --- |
| Claude translator (Opus via the `claude` CLI, same world data and reading rules) | +0.894 | 94.7% | 5.3% |
| Small embedding model (bge-small-en-v1.5, 33M parameters), nearest rendering of generated questions | −0.524 | 23.7% | 76.1% |

The Claude line is what the no-weights rule costs: the gap between the best rule reader and a language model on worlds neither has seen. Some of Claude's misses look like benchmark noise (the `sprint` world has both `engineer_sick` and `cause(engineer_sick)`, which English barely separates), so its true accuracy is probably a little higher.

The embedding line says a small model used naively is worse than rules here. It never abstains, and a sentence embedding blurs exactly what this task turns on: which atom is the target and which the condition, and observing versus acting. It rates "will I be late if it pours" closer to "probability of rain given late" (0.711) than to "probability of late given rain" (0.688). It does not rule out using embeddings inside a rule reader, for instance to ground a parsed span to an atom, which has not been measured.
