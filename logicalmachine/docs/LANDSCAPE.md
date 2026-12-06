# Where a reasoning machine can and cannot go

Can a program tell you the probability of a situation the way the computers in science fiction do, by knowing how the world fits together rather than by having read a lot of text? If not for any situation, then for which ones, and how far could a project like `logicalmachine` get?

The short answer is that a machine that reasons from an explicit model works well, exactly, and auditably for small worlds that someone has written down with care. It cannot work for "any situation". Some of the reasons are physics, some are mathematics, and the biggest one is that writing the world down is the hard part. The most promising way forward splits the labor. A language model drafts the world model, and an engine like this one reasons with it.

## A perfect model still could not do it

In 1814 Pierre-Simon Laplace described an intellect that knew every force in nature and the position of every particle. For it, he wrote, nothing would be uncertain, and the future would be as present as the past. Laplace's demon is the purest version of the sci-fi computer. Three things kill it, and none of them is a shortage of computing power.

The first is chaos. In 1963 Edward Lorenz found that a small, fully deterministic model of convection turned a rounding difference in the fourth decimal place into a completely different forecast. In a chaotic system, measurement error grows exponentially with time. Better instruments buy a little more horizon, not a cure. Weather forecasts hit this wall at around two weeks, however large the supercomputer.

The second is quantum mechanics. On the standard reading, the outcome of a single measurement is not fixed by anything, known or unknown. Bell's theorem, and the experiments that test it, rule out the most natural rescue of determinism, local hidden variables. A demon with perfect information would still get probabilities at the bottom.

The third is that the predictor is part of the world it predicts. A computer that models the universe has to model itself modelling the universe. An announced prediction can change what it predicts. Tell traders a stock will rise tomorrow and it rises today. Self-reference of this kind belongs to the same family as the halting problem, and no hardware fixes it.

The useful version is a scaled-down one. Pick a small piece of the world, write down what you believe about how it works, put honest probabilities on the parts you are unsure of, and compute the consequences exactly. The number is only as good as the model, but you can read the model, argue with it, and fix it. That is what `logicalmachine` does.

## ML was built to check proofs, not to model the world

The idea that a language plus the right rules plus a model of the world would add up to AI is real. It belongs mostly to Lisp, though, and ML has a different origin.

**Lisp** came from John McCarthy in 1958, and it was built for AI. Lists made programs that manipulate symbols easy to write. McCarthy's 1959 paper "Programs with Common Sense" proposed the Advice Taker, a program that would hold facts about the world as logical sentences and deduce what to do. That paper is the clearest statement of the dream you describe.

**ML** came from Robin Milner's LCF theorem prover at Edinburgh in the 1970s. The name means Meta Language. It was the language for writing proof tactics, programs that search for proofs inside LCF's logic. Milner's key move was to make "theorem" an abstract type whose values only the logic's inference rules could construct. A tactic could be clever or buggy, and it still could not produce a false theorem, because the type checker would reject it. ML's type inference existed to make that guarantee cheap to use. ML was a tool for building trustworthy provers. Its descendants are Standard ML and OCaml, and the HOL, Isabelle, and Coq provers all inherit the LCF design.

**Prolog** came from Alain Colmerauer and Philippe Roussel in Marseille in 1972, building on Robert Kowalski's insight that logical rules can be read as a program. You state facts and rules, ask a question, and the machine searches for a proof. Of the three, Prolog is closest to your idea. Japan's Fifth Generation Computer Systems project in the 1980s bet a national research program on logic programming as the road to AI, and the bet did not pay off. `logicalmachine` is a Prolog at its core, with probabilities added.

## Lean and Coq establish truth, not likelihood

Lean, Coq (since renamed Rocq), and Isabelle are proof assistants. You state a mathematical claim and write a proof, and a small trusted kernel checks every step. Lean and Coq rest on dependent type theory, where types can mention values ("a list of length n"). Under the Curry-Howard correspondence, a proof of a proposition is a program whose type is that proposition. If the kernel accepts the proof, the claim follows from the axioms.

That is a different job from yours. A proof assistant answers "is this certainly true?" and has no notion of "how likely". It does not model a world with uncertain parts. You can formalise probability theory in Lean and prove Bayes' rule, but Lean will not tell you that your train is 34% likely to be late. A proof assistant could verify that an inference engine like this one computes correctly. It cannot be that engine.

Haskell is a lazy, pure functional language with a strong type system. It contains no reasoning engine and no world model. It is a good place to write one. The probability monad is a standard Haskell idiom in which a value of type `Dist a` is a distribution over `a`, and do-notation chains uncertain steps. Libraries such as monad-bayes build full probabilistic programming on that idea. You would still write the inference algorithm and the world model yourself, as `logicalmachine` does in Python.

## Symbolic AI treated the world as certain, and broke on it

The first generation of AI tried your idea directly, with logic and no probabilities. The Logic Theorist (Allen Newell, Herbert Simon, and Cliff Shaw, 1956) proved theorems from *Principia Mathematica*. Newell and Simon's General Problem Solver attacked any problem stated as states and operators, by repeatedly shrinking the difference between where it was and where it wanted to be. Terry Winograd's SHRDLU, around 1970, held an English conversation about a simulated table of blocks, and it worked because it had a complete model of that tiny world.

Each worked inside its domain, and none scaled out of it. Expert systems were the commercial version. MYCIN, built at Stanford by Edward Shortliffe in the 1970s, recommended antibiotics for blood infections from a few hundred if-then rules written with infectious disease doctors, and in a blinded evaluation it did about as well as the specialists. MYCIN also needed uncertainty, so it attached a "certainty factor" to each rule and combined them with ad hoc formulas. David Heckerman later showed that certainty factors agree with probability theory only under independence assumptions that real evidence breaks. Two symptoms with the same cause counted as two independent pieces of evidence. The numbers looked like confidence and did not behave like it.

Cyc was the largest bet. Doug Lenat started it in 1984 to hand-encode common sense, the millions of facts every adult knows. Decades and millions of assertions later, it is not the foundation it was meant to be.

The failures had shared causes, and they apply to anything built like `logicalmachine`.

- **The knowledge acquisition bottleneck.** Edward Feigenbaum's term. Experts cannot list what they know, interviews are slow, and the rules contradict each other.
- **The frame problem.** McCarthy and Patrick Hayes named it in 1969. After an action, how do you state everything that did not change? Painting a wall does not move the chairs, but a logic has to be told so.
- **The qualification problem.** McCarthy again. "Turn the key and the car starts" has endless exceptions, such as a dead battery, an empty tank, or a potato in the tailpipe. Pure logic has no way to say "usually".
- **Brittleness.** A rule system knows nothing outside its rules. One step outside the domain, it fails with full confidence.

Probability fixes the qualification problem and leaves the rest. "Turning the key starts the car with probability 0.97" folds every unlisted exception into one number. That is the strongest single reason to put probabilities into logic.

## Probability came back, with causes attached

In the 1980s Judea Pearl made probability practical for AI. A Bayesian network writes a joint distribution as a graph in which each variable depends directly on a few parents, which makes the model small enough to write and often fast to query. His 1988 book replaced certainty factors with coherent probability.

His later work matters more for your question. In *Causality* (2000) and *The Book of Why*, Pearl argued that probability alone cannot answer the questions people care about, and he arranged them on a ladder. Each rung needs strictly more knowledge than the one below.

1. **Association**, `P(y | x)`. What does seeing x tell me about y? Data can answer this.
2. **Intervention**, `P(y | do(x))`. What happens to y if I make x true? This needs a causal model, because data does not say which way the arrows point.
3. **Counterfactual**. Given what actually happened, what would have happened had x been different? This needs the mechanisms, not only the graph.

`logicalmachine` answers all three, and two bundled worlds show what each rung buys.

### Seeing and doing disagree in the Simpson world

The `simpson` world encodes a 1986 kidney stone study. Treatment A had the better recovery rate for small stones and for large stones, yet the worse rate overall. Ask by observation, and B looks better:

```text
$ python3 -m logicalmachine ask -w simpson "P(recovers | takes(a))"
P(recovers | takes(a)) = 0.7800 (= 39/50)
$ python3 -m logicalmachine ask -w simpson "P(recovers | not takes(a))"
P(recovers | not takes(a)) = 0.8257 (= 289/350)
```

Ask what happens if you assign the treatment yourself, and A wins:

```text
$ python3 -m logicalmachine ask -w simpson "P(recovers | do(takes(a)))"
P(recovers | do(takes(a))) = 0.8325
$ python3 -m logicalmachine ask -w simpson "P(recovers | do(takes(b)))"
P(recovers | do(takes(b))) = 0.7789
```

Doctors gave the invasive treatment A mostly to the hard, large-stone cases, so stone size drives both the treatment and the outcome. `do(takes(a))` cuts the rules that decide who gets A, and the engine then averages over stone sizes as they occur in the whole population. That is Pearl's backdoor adjustment, and nobody coded it as a special case.

The data alone could not pick the right answer. If the treatment caused the stone size instead, the observational number would be correct. Only the causal story written in `simpson.lm` decides. A model that has only seen data, however much, is stuck on rung one.

### The sprinkler counterfactual needs the mechanism

In the `sprinkler` world, clouds make rain likely and the sprinkler unlikely, and either can wet the grass. Seeing the sprinkler on hints at a clear sky, so `P(rain | sprinkler)` is 0.3. Turning it on yourself says nothing about the sky, so `P(rain | do(sprinkler))` stays at the prior, 0.5.

The counterfactual asks something neither rung can. The grass is wet and the sprinkler ran. Had the sprinkler been off, would the grass still be wet?

```text
$ python3 -m logicalmachine ask -w sprinkler "P(wet_grass @ not sprinkler | wet_grass, sprinkler)"
P(wet_grass @ not sprinkler | wet_grass, sprinkler) = 0.2913 (= 30/103)
```

The engine grounds two copies of the world, the factual one and one with the sprinkler forced off, and makes them share the same random choices. The evidence updates the shared choices, and the engine evaluates the counterfactual copy under those updated beliefs. This is Pearl's twin-network method.

A comment in `sprinkler.lm` shows why this rung needs more than the one below it. Wet grass is a noisy-or with a separate "did it work" coin for each cause. A program with the same probability table and different mechanisms would agree on every rung-one and rung-two question and give a different counterfactual.

### Probabilistic logic programming is the family this belongs to

Bayesian networks have a fixed set of variables. Logic has variables that range over objects, as in "anyone who is friends with a smoker". Several lines of work joined the two. Taisuke Sato's distribution semantics (1995), implemented in PRISM, gave a precise meaning to a logic program with probabilistic facts. Each probabilistic fact is an independent coin, each outcome of all the coins selects one ordinary program, and a query's probability is the total weight of the programs that prove it. David Poole's Independent Choice Logic is a close relative. ProbLog (Luc De Raedt, Angelika Kimmig, and Hannu Toivonen, 2007) made this practical by compiling a query's proofs into a binary decision diagram (BDD) and counting weighted models on it. BLOG, from Stuart Russell's group, handled worlds where you do not know how many objects exist. Markov logic networks (Matthew Richardson and Pedro Domingos, 2006) put weights on first-order formulas as soft constraints, which gives an undirected model and no causal direction.

A parallel line built probabilistic programming languages, where any program with random choices defines a distribution. Church (2008) was a probabilistic Lisp for modelling cognition. Stan became the standard tool for Bayesian statistics. Pyro put probabilistic programming on top of PyTorch. Gen, from Vikash Mansinghka's lab at MIT, lets you program the inference itself. These handle continuous quantities and large models far better than the logic-based systems, and they are weaker at relational structure, exact answers, and explanations.

`logicalmachine` sits in the ProbLog branch. It uses ProbLog's language and method, so most ProbLog programs run unchanged. It adds `do()`, counterfactuals, `why` explanations (the likeliest story, a proof tree, and the uncertain facts that move the answer most), parameter learning by expectation maximization, a rule-based English reader, and a separate Fermi estimator.

## An LLM predicts text, not your world

A large language model also outputs probabilities, a distribution over the next token at each step. That sounds similar and is not.

An LLM's probability is about text. Ask it the odds that your flight is delayed, and it produces the kind of answer people write about flight delays. That answer can be good, because the training data holds a lot of compressed knowledge about flights and weather. But no explicit model of your flight sits behind it, and nothing makes related answers consistent. Ask for P(A) and then P(not A), and the two need not sum to one. Reword the question and the number can move.

There is also no causal structure you can point to. Whatever causal knowledge an LLM has lives implicitly in its weights. It cannot run `do()`. It writes what people tend to write about interventions, which is often right and sometimes Simpson's paradox in reverse.

The fair way to see an LLM is as an enormous compressed prior over how the world gets described. It is very good at what symbolic AI could never do, producing plausible knowledge about almost anything on demand. It is bad at what `simpson.lm` does well, computing a specific, checkable answer from stated assumptions. Those weaknesses are complementary, and that is the basis for the most promising next step below.

## Decision models consume probabilities, and forecasters produce them by hand

William Stanley Jevons, one of the founders of marginalism in the 1870s, modelled choice as weighing the marginal pleasure and pain of each option. John von Neumann, Oskar Morgenstern, and later Leonard Savage turned that into expected utility theory. You assign probabilities to outcomes and a utility to each, then pick the action with the highest weighted sum. Decision models take the probabilities as given. `logicalmachine` produces them, and `P(q | do(x))` is exactly the input a decision model needs for each action x.

Humans produce such probabilities for real. Philip Tetlock found that experts forecasting political events often did little better than simple baselines, but that a small group of "superforecasters" in the Good Judgment Project were consistently well calibrated. Their method is an informal version of a reasoning engine. They break a question into parts, start from a base rate, update in small steps, and keep score. Prediction markets pool many such estimates through prices.

The most useful technique from that literature is reference class forecasting, which grew out of Daniel Kahneman and Amos Tversky's work and which Bent Flyvbjerg applied to megaprojects. Before you trust a detailed model of your project, the "inside view", ask how similar projects usually turn out, the "outside view". Detailed models run overconfident because they leave out the many unlisted ways things go wrong. That is the qualification problem in a forecaster's vocabulary. A world model in `logicalmachine` is an inside view, and its numbers deserve the same suspicion.

## The hard limits

**Exact inference is #P-hard.** Computing a query's exact probability in a general Bayesian network or probabilistic logic program is as hard as counting the satisfying assignments of a Boolean formula, which is harder than NP. Approximating it to guaranteed relative accuracy is NP-hard too. BDDs make many real models easy because real models have structure, but no algorithm makes all of them easy. The bundled `town` world shows the edge. Five of its six tour questions compile exactly, the largest to a 2,834-node BDD in about a second. `P(good_day | weather(clear))` passes the engine's limit of 1,500,000 BDD nodes, so the engine switches to Monte Carlo and says so, reporting `0.109 ±0.018` from the 1,155 of 1,922 samples that matched the evidence. One day in a ten-district town already sits at the edge of exact reasoning.

**The modeling bottleneck is the real limit.** Someone must decide which variables exist, how they connect, and what numbers go on the links. `lm learn` fits the numbers from data, even for a cause that is never observed. The bundled flu example recovers a 20% flu rate as 0.21 from symptoms alone. But it fits parameters to a structure a human wrote, and writing that structure for any situation is the task that sank Cyc.

**Every model is misspecified.** A model answers "what if the world were like this?" When the world is not like this, the answer is exact and wrong. Worse are the unknown unknowns. A model cannot give probability to a possibility it has no symbol for. That is why the sci-fi computer's "3,720 to 1" is fiction. The real odds include "something none of us thought of", and that term is often the largest.

**A probability is only useful if it is calibrated.** A forecaster is calibrated if the events they call 70% likely happen about 70% of the time, which you check by keeping score over many forecasts with a measure such as the Brier score. The engine's arithmetic can be checked, and the README states that every bundled world is tested against independent computations. A world model's calibration cannot be checked without a record of questions that resolved.

**"The probability of any situation" has no single meaning.** To a frequentist, a probability is a long-run frequency, so the chance that one particular election goes a certain way barely makes sense. To a subjectivist, following Frank Ramsey and Bruno de Finetti, a probability is a coherent degree of belief, and anything you can bet on has one. `logicalmachine` is subjectivist. Its numbers are the beliefs a world model implies. Both camps run into the reference class problem, which Alan Hájek argues is everyone's problem. Your chance of a disease depends on whether you count yourself among adults, adults your age, or smokers your age with your symptoms. Each class gives a different number, and none is privileged. A world model makes that choice visible in its rules, which is better than hiding it, and it does not make the choice go away.

## Next steps, ranked by payoff

The modeling bottleneck binds hardest, so the steps that attack it rank first.

1. **Let a language model draft world models, and let the engine reason with them.** This step is built as `lm draft`, described in the README. You describe a situation in English. An LLM writes a `.lm` program, including `describe/2` facts so the existing English reader can parse your follow-up questions. The engine answers exactly and explains itself with `why`, and you read and edit the model. Each side covers the other's weakness. The LLM supplies the broad, approximate knowledge that symbolic AI never managed to collect by hand. The engine supplies consistency, since P(A) and P(not A) sum to one by construction. It also supplies explicit causal structure that `do()` and counterfactuals can use, and an audit trail in which every number traces to a line someone can dispute. A wrong assumption becomes a one-line edit instead of a prompt rewrite. Lionel Wong, Gabriel Grand, and colleagues proposed this pattern in 2023 with Church as the target language. The risk is that an LLM's mistakes look more trustworthy once written down as code, which is why steps 2 and 3 rank next.
2. **Make every number show how well it is known.** An answer is only as good as the probabilities written into the model, and today a guessed 0.3 looks exactly like a measured one. Four changes would make the guessing visible:
   - **Ranges, not points.** Let a fact carry a distribution over its probability, such as `beta(3, 7)::x`. The engine then reports "34%, plausibly 22 to 47%" by sampling the parameters and rerunning exact inference.
   - **Source tags.** Mark each number as measured, published, learned, or guessed. The output then reports what share of the answer's variance rests on guesses.
   - **A to-do list from `why`.** The levers that `why` already computes, turned around, say which two or three numbers dominate the answer and are worth pinning down.
   - **Data in place of guesses.** `lm learn` already fits probabilities to observations. Any table of real cases can replace a guessed number, and its source tag changes to learned.
3. **Keep score.** Keep a forecast log: record forecasts from worlds, record how the questions resolved, and report Brier scores and calibration curves. Without a score, nobody can tell whether drafted world models are any good.
4. **Tie the Fermi engine into the logic.** `fermi.py` imports nothing from the inference engine today. Let a rule's probability come from a Fermi estimate, and let a threshold on an estimated quantity, such as `P(tuners > 100)`, become a fact the logic can use. That gives the logic its first contact with quantities and reuses existing Monte Carlo code.
5. **Continuous variables.** Real questions involve amounts, durations, and prices. Hybrid ProbLog and distributional clauses showed how to add continuous random variables to probabilistic logic. Exact inference mostly does not survive this, so sampling carries the load. The current sampler discards samples that contradict the evidence, 767 of 1,922 in the `town` example, so it needs importance weighting first.
6. **Structure learning.** Learn rules, not only numbers. Inductive logic programming, from Stephen Muggleton's work to ProbFOIL for probabilistic rules, searches for clauses that explain data. Expect less than the name suggests. Observational data usually cannot settle causal direction, as the Simpson world shows, so a learned structure is a draft for a human or an LLM to check.
7. **Lifted inference.** When a model says the same thing about many interchangeable objects, lifted inference reasons about the group once instead of grounding every pair. The `smokers` world is the textbook case. It ranks last because it is a large effort that pays off only at a scale this project has not reached.

With all seven done, I expect a tool that gives good, auditable answers for situations that fit on a page or two of rules. Examples are a diagnosis, a fault tree, a project risk, or a policy question with a few confounders. It would say where its model ends. It would not be the ship's computer, because the world does not fit on a page, and the part that does not fit is the part that surprises you.

## Reading list

- Pierre-Simon Laplace, *A Philosophical Essay on Probabilities* (1814). The demon is in the opening pages, and the rest is an early case for probability as reasoning under ignorance.
- John McCarthy and Patrick J. Hayes, "Some Philosophical Problems from the Standpoint of Artificial Intelligence" (1969). It introduces the frame problem and states plainly what logic-based AI was trying to do.
- Judea Pearl, *Probabilistic Reasoning in Intelligent Systems* (1988). Bayesian networks and the case for coherent probability.
- Judea Pearl, *Causality* (2000), or for a gentler start, Pearl and Dana Mackenzie, *The Book of Why* (2018). The ladder, `do()`, and counterfactuals.
- Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*. The standard textbook. Its history and probabilistic reasoning chapters cover most of this essay in more depth.
- Daphne Koller and Nir Friedman, *Probabilistic Graphical Models* (2009). The reference for inference algorithms and their complexity.
- Luc De Raedt, Angelika Kimmig, and Hannu Toivonen, "ProbLog: A Probabilistic Prolog and Its Application in Link Discovery" (2007). The design `logicalmachine` follows.
- Noah D. Goodman, Joshua B. Tenenbaum, and contributors, *Probabilistic Models of Cognition* (probmods.org). A free interactive book on probabilistic programming as a model of human thought.
- Lionel Wong, Gabriel Grand, and colleagues, "From Word Models to World Models" (2023). The LLM-drafts-the-model idea, worked out with Church.
- Philip E. Tetlock and Dan Gardner, *Superforecasting* (2015). How the best human forecasters work and keep score.
- Daniel Kahneman, *Thinking, Fast and Slow* (2011). Inside and outside views, base-rate neglect, and the planning fallacy.
- Alan Hájek, "The Reference Class Problem Is Your Problem Too". Why no theory of probability escapes the choice of reference class.
