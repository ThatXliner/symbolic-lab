<p align="center">
  <img src="assets/banner.svg" alt="logicalmachine: a world model with no weights" width="720">
</p>

# logicalmachine

Can a program tell you how likely something is without being trained on anything, simply because it knows how the world fits together?

In 1814 Laplace imagined an intellect that knew every force and every position, and for which "nothing would be uncertain". Science fiction kept the idea: the ship's computer that says "the odds of survival are 3,720 to 1". Real AI went two other ways. Symbolic AI (Prolog, expert systems, Cyc) wrote the world down as rules but treated it as certain. Machine learning got good at prediction, but it learns its world model from data, and nobody can read that model or argue with it.

`logicalmachine` takes the third road, the one Judea Pearl and the probabilistic logic programming community (ProbLog, PRISM, BLOG) mapped out. You write a small world model as logic, with a probability on each uncertain fact. The machine then answers four kinds of questions about it, exactly, and shows its work:

| Question | Notation | Example |
| --- | --- | --- |
| How likely is it? | `P(q)` | `P(late)` |
| What do I conclude from what I saw? | `P(q \| e)` | `P(late \| forecast(rain))` |
| What happens if I act? | `P(q \| do(x))` | `P(late \| do(leave_early))` |
| What would have happened otherwise? | `P(q @ x \| e)` | `P(late @ leave_early \| late, rain)` |

It is pure Python with no dependencies, no model weights, and no training. Every number traces back to a line you can read. The engine is about 6,800 lines of Python, and 13 worlds come with it.

## Try it

```bash
pip install -e .          # or run in place with: python3 -m logicalmachine
lm                        # interactive session
lm tour commute           # run a world's example questions
```

Here is a session with the bundled `sprinkler` world. Seeing the sprinkler on tells you something about the weather, because people run sprinklers on dry days. Turning it on yourself tells you nothing about the weather:

```text
?> P(rain | sprinkler)
P(rain | sprinkler) = 0.3000 (= 3/10)  ███████▏················  30.0%
?> P(rain | do(sprinkler))
P(rain | do(sprinkler)) = 0.5000 (= 1/2)  ████████████············  50.0%
?> P(wet_grass @ not sprinkler | wet_grass, sprinkler)
P(wet_grass @ not sprinkler | wet_grass, sprinkler) = 0.2913 (= 30/103)  ██████▉··········  29.1%
```

The last line is a counterfactual. The grass is wet and the sprinkler ran: had the sprinkler stayed off, would the grass still be wet? Only if it rained, and given what we saw, that has a 29% chance.

Ask `why` and the machine explains the number in plain words: what your observations changed, and what the answer turns on. It also shows the likeliest single version of events, the proof in that version, and the levers that move the answer most. (The output is trimmed here.)

```text
?> why P(late | forecast(rain), went_to_bed_late)
P(late | forecast(rain), went_to_bed_late) = 0.3808  █████████▏··············  38.1%
  less likely than not · about 3 in 8
  exact inference · 26 random choices · 89 BDD nodes

in plain words  (over every way things can go, not one story)
  Before what you told me, the chance that I am late was 24%.
  You told me the forecast says rain, so the chance that it rains goes from 25% to 65%.
  You told me I went to bed late, so the chance that I oversleep goes from 13% to 26%.
  If I oversleep (now 26% likely), the chance that I am late is 93%; if not, 19%.
  If I leave early (now 41% likely), the chance that I am late is 9.7%; if not, 58%.
  If something holds me up on the way (now 34% likely), the chance that I am late is 61%; if not, 26%.

the proof in that version  (each line holds because the lines indented under it hold; ⚄ is a chance that came through)
  late
  ├─ held_up
  │  ├─ take(car)
  │  │  ├─ rain
  │  │  │  └─ ⚄ rain  (25% chance)
  │  │  └─ ⚄ rain → take(car)  (50% chance)
  │  └─ traffic_jam
  │     ├─ rain  (shown above)
  │     └─ ⚄ rain → traffic_jam  (50% chance)
  ├─ not leave_early
  └─ ⚄ held_up, not leave_early → late  (80% chance)

levers  (what the answer becomes if you found out this one thing; bigger swing, more worth knowing)
  swing 0.69  overslept  (when went_to_bed_late)
      yes → 0.930   no → 0.244
  swing 0.57  overslept
      yes → 0.930   no → 0.364
```

The likeliest single version above has me driving, but that version is only 2.4% of the chance. The plain-words lines are the explanation to trust: they average over every version.

You can also ask in English. A rule-based reader with no trained model translates your question and shows its reading so that you can check it. It lives in [`reader/`](../reader/), where three competing designs were scored on 4,836 paraphrases and the best one won. It needs no phrases from the world's author: it reads the world's own predicate names, so "am i gonna be late when it pours?" and "probability of tardiness when it rains" both reach `P(late | rain)`.

```text
?> what's the chance I'm late if it rains?
I read that as: P(late | rain)
P(late | rain) = 0.3462  ████████▎···············  34.6%

?> who is likely to be infected on day 3?
I read that as: P(infected(P, 3))
  infected(cara, 3)  0.4942  █████████▉··········
  infected(eli, 3)   0.4817  █████████▋··········
  infected(bob, 3)   0.4759  █████████▌··········
```

To try it without installing anything, open the [playground](https://thatxliner.github.io/symbolic-lab/playground.html). It runs the same engine in your browser through Pyodide, and [`docs/playground.html`](../docs/playground.html) at the repository root works offline too. (The playground used to live at `thatxliner.github.io/logicalmachine/`; that address stopped working when the repository became `symbolic-lab`.)

## Write your own world

A world is a logic program. Facts and rules are ordinary Prolog. A number and `::` in front of a fact or rule makes it uncertain:

```prolog
0.1::burglary.
0.2::earthquake.
0.9::alarm :- burglary.          % a burglary sets off the alarm 90% of the time
0.3::alarm :- earthquake.

neighbour(john, 0.9).  neighbour(mary, 0.7).
P::calls(X) :- neighbour(X, P), alarm.   % probabilities can come from data
```

```text
$ lm ask -w alarm.lm "P(burglary | calls(john), calls(mary))"
```

The language is ProbLog's, so most ProbLog programs run unchanged, including `query/1` and `evidence/2` declarations (`lm run file.lm`). It adds `do()`, counterfactuals, explanations, and the English front end. [docs/LANGUAGE.md](docs/LANGUAGE.md) is the full reference.

## Let Claude write the world down

Writing the world down by hand is what sank Cyc. A language model is good at exactly that part: it knows roughly how sourdough, commutes, and supply chains work. It is bad at the part this engine is good at, which is getting the probabilities exactly right and staying consistent. `lm draft` splits the work that way:

```text
$ lm draft "Will my sourdough loaf rise properly overnight? Starter health, kitchen temperature, flour, hydration, and whether I remember to feed the starter."
drafting with claude-code; the engine checks each draft and sends problems back
  draft 1: loads, and all 7 example questions answer
wrote sourdough_loaf_rise_properly.lm  (138 lines)

?> P(rises_properly @ remembered_feed | not rises_properly, not remembered_feed)
P(rises_properly @ remembered_feed | not rises_properly, not remembered_feed) = 0.2349  █████▋··················  23.5%

?> P(proof(P) | kitchen(cold))
P(proof(P) | kitchen(cold))
  proof(under)  0.6675  █████████████▎······
  proof(right)  0.3188  ██████▍·············
  proof(over)   0.0138  ▎···················
```

The first question is a counterfactual: the loaf failed and I forgot to feed the starter, so would feeding it have saved the loaf? Only 23% of the time, according to this model. 

Claude writes the model as a commented, readable program, and the engine loads it and answers every example question. Any parse error, unknown predicate, or suspiciously certain answer goes back to Claude to fix, for up to three rounds. The result is a file you can read and argue with, not a number you have to trust. [`examples/drafted/sourdough.lm`](examples/drafted/sourdough.lm) is the world from the run above, unedited.

It uses the Anthropic API when you have credentials (`pip install "logicalmachine[draft]"` and set `ANTHROPIC_API_KEY`), and otherwise the `claude` command line if it is installed. The engine itself still has no dependencies.

## Learn the numbers from data

Write `t(_)` for a probability you don't know, and give `lm learn` some observations. Expectation maximization fits the numbers using the same exact inference, so it works even when a cause is never observed. In this bundled example, nobody is ever tested for flu, yet the fit recovers how common flu is from the way fever, cough, and fatigue co-occur:

```text
$ lm learn examples/learning/model.lm examples/learning/patients.txt
2000 examples · converged after 346 EM iterations · log-likelihood -4082.52 → -3398.82
0.2108::flu.                       % truth: 0.20
0.7769::fever :- flu.              % truth: 0.80
0.05348::fever :- \+ flu.          % truth: 0.05
...
```

## Estimate quantities, not just events

Some questions are about how much, not whether. `lm fermi` runs Fermi estimates with honest error bars, in the style of Guesstimate. Every input is a 90% interval, and the machine propagates uncertainty by Monte Carlo and tells you which input matters most:

```text
$ lm fermi piano_tuners
                                   median      mean     90% interval      distribution
piano_share                        0.0575    0.0612   [0.0339, 0.0999]    ▂▄▅▇████▇▆▅▅▄▃▃▂▂▁▁▁▁▁▁▁
tunings_per_year                    0.706     0.723      [0.499, 1]       ▂▃▄▅▆▇█████▇▆▅▅▄▃▂▂▂▁▁▁▁
tuners                                113       123      [57.7, 222]      ▃▅▇████▇▆▅▄▃▃▃▂▂▁▁▁▁▁▁▁▁
P(tuners > 100)                  = 61.2%  +/- 0.49% MC std error (6,122/10,000 draws)

What drives tuners  (Spearman rank correlation, share of squared correlation)
  piano_share       +0.79    66%  █████████████
  tunings_per_year  +0.50    26%  █████
  people_per_home   -0.28     8%  ██
```

(Some rows are trimmed here.)

## Bundled worlds

`lm worlds` lists them, and `lm tour <name>` runs each world's example questions. Every number in every world is checked in the tests against a closed form or a brute-force enumeration written independently of the engine. All probabilities in the everyday worlds are illustrative, not statistics.

| World | What it shows |
| --- | --- |
| `alarm` | Pearl's burglary network, with the Russell and Norvig numbers |
| `sprinkler` | Observing versus intervening, and a counterfactual |
| `puzzles` | Monty Hall (2/3), dice, the boy-born-on-Tuesday puzzle (13/27), a birthday problem |
| `medical` | The base-rate fallacy (a positive test means 7.8%), noisy-or diagnosis |
| `simpson` | Simpson's paradox on the 1986 kidney stone data: conditioning and `do()` disagree, and `do()` is right |
| `genetics` | Mendelian inheritance through a family tree |
| `smokers` | Friends influence friends, with cycles |
| `commute` | Will I be late tomorrow? The flagship everyday model |
| `epidemic` | An SIR outbreak on a contact network, day by day |
| `reliability` | A starship fault tree with redundancy and common-cause failures |
| `weather` | A Markov chain over a week |
| `deploy` | Shipping on a Friday |
| `town` | A day in a small town: power grid with loops, roads, a festival, a hospital. Too big for exact inference, so it shows the sampling fallback |

## How it works

The short version is in five steps. [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) walks through them with an example.

1. **Parse** the program with a full Prolog reader.
2. **Split** predicates into deterministic ones, which run as ordinary Prolog, and probabilistic ones, which depend on a random choice.
3. **Ground** the question: find every ground rule instance that could matter, treating each random choice as possibly true. Tabling handles recursion, including left recursion and cycles.
4. **Compile** each atom to a binary decision diagram (BDD) over the random choices, then compute the probability by weighted model counting. Conditioning is a ratio of two counts. `do()` cuts the rules of the intervened atom before grounding. A counterfactual grounds the factual world and the intervened world separately and makes them share the same random choices.
5. **Fall back** to Monte Carlo when the BDD gets too big. The sampler runs the program inside one sampled world at a time and draws a choice only when a proof touches it, so its cost per sample is the cost of a single proof.

## How far can this go?

Further than you might expect for small worlds, and not far at all for the real one. Inference is exact and fast for models with a few dozen interacting uncertainties, which covers most textbook problems and many real diagnostic and reliability models. Exact inference is #P-hard in general, so bigger models fall back to sampling, and the hardest ones to slow sampling. The deeper limit used to be that someone had to write the world down, which sank Cyc and the expert systems. A language model can now write a first draft of any small world in a minute (`lm draft`), and the engine can check that the draft runs. What nobody can check automatically is whether the numbers are true. A drafted model is a well-organized guess, and it is only as good as the knowledge behind it. The best use is to read the model and correct the numbers you know better.

[docs/LANDSCAPE.md](docs/LANDSCAPE.md) is the long answer. Its last section is the roadmap. Next on it is making every number show how well it is known, with ranges, source tags, and a list of the numbers worth pinning down, then keeping score on forecasts. It covers where this sits next to Prolog, Lean, Haskell, Bayesian networks, and LLMs, why it differs from how a language model "predicts", and what it would take to scale. `lm draft` is a small version of the most promising route: a language model writes the world model, and an engine like this one reasons with it.

## What is in this repository

| Path | What it is |
| --- | --- |
| `logicalmachine/parser.py`, `terms.py` | The Prolog reader and terms |
| `logicalmachine/engine.py`, `builtins.py` | The knowledge base, the Prolog solver, the grounder, tabling, and the built-ins |
| `logicalmachine/bdd.py`, `infer.py` | BDDs, weighted model counting, compilation, explanations |
| `logicalmachine/sampler.py` | Goal-directed Monte Carlo |
| `logicalmachine/world.py`, `question.py` | The `World` API and the question notation |
| `logicalmachine/learn.py` | Parameter learning by expectation maximization |
| `logicalmachine/nl.py`, `worldinfo.py` | The adapter to the English reader in `../reader/`, and the world data it reads |
| `logicalmachine/fermi.py` | Fermi estimation |
| `logicalmachine/draft.py` | `lm draft`: Claude writes a world, the engine checks it |
| `logicalmachine/cli.py`, `render.py` | The `lm` command and the terminal output |
| `logicalmachine/worlds/` | The 13 bundled worlds |
| `logicalmachine/estimates/` | Bundled Fermi estimates |
| `examples/learning/` | The flu learning example and its true model |
| `examples/drafted/` | A world written by `lm draft`, unedited |
| `tests/` | 294 tests, about 3.5 minutes: `python3 -m unittest discover -s tests` |
| `tools/` | Scripts that rebuild the playground (written to the repository root's `docs/`, which GitHub Pages serves) and the learning data, and `check_docs.py`, which reruns every example in the language reference |
| `docs/` | How it works, the language reference, the landscape essay, the playground |

## Use it from Python

```python
from logicalmachine import World

w = World.load("alarm")                      # a bundled world, or any .lm path
w.p("burglary | calls(john), calls(mary)")   # 0.2841718353643929
w.prob("calls(mary)", do={"alarm": True})    # 0.7
exp = w.explain("burglary | calls(mary)")    # story, proof, levers
list(w.solve("member(X, [a, b])"))           # [{'X': a}, {'X': b}]
```

## License

MIT. See [LICENSE](../LICENSE).
