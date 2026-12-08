# symbolic-lab

How far can a machine get at reasoning and discovery with no neural network and no language model inside it?

This repository holds experiments on that question. Each one is a self-contained project with its own README, tests, and dependencies. The fields they belong to are knowledge representation and reasoning, and computational scientific discovery.

| Experiment | The question it asks | Status |
| --- | --- | --- |
| [`logicalmachine/`](logicalmachine/) | Can a program tell you how likely something is because it knows how the world fits together? Probabilistic logic with exact inference, `do()`, counterfactuals, and explanations, in pure Python. | Working. 294 tests. [Playground](https://thatxliner.github.io/symbolic-lab/playground.html) |
| [`reader/`](reader/) | How well can rules alone read English questions about a world they have never seen? Three readers competed on 4,836 paraphrases, and the winner ships. | Shipping in logicalmachine. Reads 51.5% of questions about unseen worlds correctly, against 27.1% before and 94.7% for a language model |
| [`discovery/`](discovery/) | Can a program come up with a scientific theory, not just fit a curve? Classical search over equations and axioms, guided by units, simplicity, and consistency, with no language model to leak the answer. | Two rungs working. It finds Kepler's third law from orbit tables, and Maxwell's displacement current by repairing the contradiction between Ampère's law and charge conservation. 28 tests. [Playground](https://thatxliner.github.io/symbolic-lab/discovery.html) |

The playground used to live at `thatxliner.github.io/logicalmachine/`. That address stopped working when this repository was renamed from `logicalmachine` to `symbolic-lab`. The GitHub repository URL still redirects.

## Layout

| Path | What it is |
| --- | --- |
| `logicalmachine/` | The probabilistic logic engine, with its own `pyproject.toml`, tests, docs, and tools |
| `discovery/` | The theory-discovery engine |
| `reader/` | The English reader, its benchmark, and its improvement loop |
| `docs/` | The GitHub Pages site: a landing page and the two playgrounds |

## License

MIT. See [LICENSE](LICENSE).
