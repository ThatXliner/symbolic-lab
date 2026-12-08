# How logicalmachine turns logic into probabilities

This page follows one question through the engine, from source text to a number, and explains each step's design. The question uses a five-line world:

```prolog
0.1::burglary.
0.2::earthquake.
0.9::alarm :- burglary.
0.3::alarm :- earthquake.
0.7::calls(john) :- alarm.
```

The question is `P(burglary | calls(john))`: John called, so how likely is a burglary? The answer is 0.6266. The rest of this page shows where that number comes from.

## What a probabilistic program means

Each annotated clause is a coin with a fixed bias. `0.9::alarm :- burglary` means: flip a coin that lands heads with probability 0.9, and if it lands heads and `burglary` is true, then `alarm` is true. The five coins are independent.

Fix the outcome of every coin and you get an ordinary logic program, a *possible world*. Its meaning is its least model: the set of atoms you can derive. The probability of a question is the total weight of the worlds where the question is true. This is Sato's *distribution semantics* (1995), the foundation of PRISM and ProbLog.

With five coins there are 32 worlds, so the engine could enumerate them. Real models have hundreds of coins, and enumeration stops being an option at around 30. The engine instead builds a compact formula that says which coin outcomes make the question true, then counts the formula's weight directly.

## Step 1: parse the program

`parser.py` is a full Prolog reader with the standard operator table. It adds ProbLog's `::` operator at priority 999, so `0.3::a ; 0.5::b :- body` parses as an annotated disjunction with a body. `engine.py` stores each clause as either a plain `Rule` or a `ProbClause`. A probabilistic fact is a `ProbClause` with one head and the body `true`.

## Step 2: split deterministic from probabilistic predicates

Most of a world model is plain logic: lists, arithmetic, tables of facts, graph walks. Running all of it through the probabilistic machinery would waste effort. `KnowledgeBase.probabilistic_preds` computes, once, which predicates depend on a coin. Those are the predicates with a probabilistic clause, plus every predicate that calls one, directly or through other predicates. Everything else is deterministic and runs on `Engine.solve`, an ordinary Prolog solver with cut, if-then-else, `findall/3`, and the usual built-ins.

An intervention changes this split. `do(alarm)` makes `alarm` a fixed fact, so the engine recomputes the set for each set of interventions and caches each result.

## Step 3: ground the question

`Grounder` finds every ground instance of every rule that could affect the question. It runs a top-down proof search, like Prolog, with three differences:

- **Coins never fail.** Proving the body of `0.9::alarm :- burglary` succeeds and records the literal "coin 2 landed heads". The grounder collects possibilities. It does not decide them.
- **Each answer becomes a ground rule.** The proof of `alarm` through `burglary` adds the rule `alarm :- burglary, coin2` to a `GroundProgram`. Deterministic subgoals vanish, because they are true in every world.
- **Tabling stops loops.** A ground goal that is already being proved further up the stack succeeds at once, and the grounder records it as a literal. The next step resolves such cycles properly. A non-ground call that recurses into itself, as in left recursion, reruns until its answer set stops growing.

For our question, the grounder produces this ground program. `cN` is coin N:

```text
calls(john) :- alarm, c4          c4: 0.7::calls(john)
alarm       :- burglary, c2       c2: 0.9::alarm
alarm       :- earthquake, c3     c3: 0.3::alarm
burglary    :- c0                 c0: 0.1::burglary
earthquake  :- c1                 c1: 0.2::earthquake
```

Negation works the same way. `\+ g` adds a negative literal for `g`, and `g` gets grounded too. A negated conjunction gets an auxiliary atom so that it can be negated as a unit.

## Step 4: compile each atom to a BDD

A binary decision diagram (BDD) is a graph that represents a Boolean formula. Each node tests one variable and has two exits. Two facts make BDDs the right tool here:

- With a fixed variable order, the reduced diagram is unique, so equivalent formulas become the same node. Checking whether two formulas are equal is a pointer comparison.
- Counting the weight of satisfying assignments takes one pass over the nodes, linear in the size of the diagram.

`Compiler.atoms` walks the ground program in dependency order. It uses Tarjan's algorithm, so every atom comes after the atoms it depends on. For each atom, the formula is the disjunction over its rules of the conjunction of the rule's literals. A group of atoms that depend on each other (a cycle, such as reachability in a graph with loops) starts at false and is recomputed until nothing changes. That loop computes the least model, which is exactly the semantics in the first section. A negative literal inside such a cycle would make the meaning ambiguous, so the engine rejects it with a "negation through recursion" error.

Here is the BDD for the evidence `calls(john)`:

```text
node 17: if c0 then 16 else 13        (burglary?)
node 16: if c1 then 15 else 14        (earthquake?)
node 15: if c2 then 11 else 12
node 14: if c2 then 11 else FALSE
node 13: if c1 then 12 else FALSE
node 12: if c3 then 11 else FALSE
node 11: if c4 then TRUE else FALSE   (john picks up the phone?)
```

Seven nodes stand in for 32 worlds. Node 11 is shared by every path that reaches "the alarm rang", which is the reason BDDs stay small for models with structure.

Annotated disjunctions such as `0.2::a ; 0.5::b ; 0.3::c` become a chain of binary variables. Option *i* is "the first *i* − 1 variables are false and variable *i* is true", and each variable's probability is conditioned on the earlier ones failing. The probabilities still come out right, and the mutual exclusion is built into the encoding.

## Step 5: count

`BDD.wmc` computes the probability of a formula bottom-up: a node's value is `(1 − p) · value(low) + p · value(high)`. Each variable's two branch weights sum to one, so a variable that a path skips contributes a factor of one, and no correction is needed.

Conditioning is a ratio:

```text
P(burglary | calls(john)) = P(burglary ∧ calls(john)) / P(calls(john))
                          = 0.06342 / 0.10122
                          = 0.6266
```

If the evidence has probability zero, the engine raises `InconsistentEvidence` instead of dividing by zero.

## Interventions and counterfactuals

Pearl's `do(x)` asks what happens if you *make* `x` true, which is a different question from what you can conclude if you *observe* it. In the logic, the difference is simple. `do(alarm)` deletes every rule for `alarm` and adds the fact `alarm`. Its causes stay as they were, so observing the alarm tells you about burglaries, and forcing the alarm does not:

```text
P(burglary | alarm)     = 0.6266
P(burglary | do(alarm)) = 0.1
```

`Grounder` applies an intervention while it grounds. A goal that matches an intervened atom takes the fixed value, and the grounder skips the atom's clauses. When the intervened atom is one option of an annotated disjunction, the intervention sets the whole choice, so the other options can no longer be chosen. They can still be true through other rules. An annotated disjunction models one variable with several values, and intervening on a variable fixes its value.

A counterfactual such as `P(alarm @ not burglary | alarm, burglary)` asks: the alarm rang and there was a burglary, so would it have rung without the burglary? Pearl answers with a *twin network*. One copy of the world holds the facts, a second copy holds the intervention, and both copies share the same background randomness. The engine builds the twin network by grounding the question twice, once without the intervention and once with it. The two grounders share the dictionary of coins, so the coin "an earthquake sets off the alarm" is the same BDD variable in both worlds. The evidence is compiled in the factual world and the query in the counterfactual one, then the ratio is taken as before. The answer here is 0.0662: the alarm would have rung only if an earthquake had also struck and set it off.

## Explanations

`why P(q | e)` reuses the same BDD for four outputs:

- **The most likely story.** A max-product pass over the BDD of `q ∧ e` finds the most probable assignment of the coins. The engine lists the coins that mattered in that world, meaning the coins whose clause condition held there. It also reports how much of the answer the story covers: P(story | q, e).
- **The answer in plain words.** The likeliest story can be a poor explanation: it may hold only 2% of the chance, and it treats what you observed as luck. So the plain-words lines average over all worlds instead, using the same BDD. For each observation, the engine finds the hidden atom whose chance it moves most and reports that chance before and after. Then, for each atom in the bodies of the query's rules, it reports the answer if that atom turned out true and if it turned out false, largest gap first. Sentences use the world's `describe/2` phrases.
- **The proof.** In that world, the engine evaluates the ground program and records the round in which each atom became true. It then builds a proof tree that always steps to atoms derived earlier, so the tree cannot loop.
- **The levers.** For each coin in the formula, the engine conditions on heads and on tails and reports the answer in both cases. A large swing means this uncertainty is worth resolving, for example by buying a better forecast. A small swing means it does not matter.

## When exact inference is too expensive

Exact inference is #P-hard in general, and some models have no small BDD under any variable order. Two budgets protect the user. One is a time limit on grounding and compilation (8 seconds by default). The other is a node limit on the BDD (1.5 million nodes). When `auto` mode exceeds either budget, the engine switches to sampling and says so in the output.

The sampler in `sampler.py` does not reuse the ground program, because grounding itself can be the expensive part. It runs the program inside one sampled world at a time. Proofs proceed as in Prolog, and the sampler draws a coin the first time a proof touches it, then keeps that outcome for the rest of the sample. One sample costs one proof, however many worlds exist. A query in the town world that defeats the BDD costs about 3 milliseconds per sample. Rejection sampling handles evidence. The sampler keeps going until the standard error is below 0.004 or the time budget (6 seconds) runs out, and the output shows the 95% interval.

Loop checking in a sampled world mirrors the grounder's: a goal that calls itself fails on that branch, a failure that depended on such a cut is not memoized, and a non-ground call that recursed into itself reruns until its answers stop growing. Counterfactual sampling shares the dictionary of drawn coins between the two worlds of each sample.

## Learning

`lm learn` fits the probabilities written as `t(_)`. Each example is a partial observation of one world. Expectation maximization alternates two steps:

1. **E step.** For each example and each learnable coin, compute the posterior probability of heads given the example. This is the same conditional query as before, answered exactly with the example's BDD.
2. **M step.** Set each learnable probability to the average posterior over all its groundings in all examples.

The BDDs depend only on the structure of the program, not on the numbers, so the engine compiles each distinct example once and updates only the variable weights between iterations. Identical examples are compiled once and weighted by their count. With 2,000 patients and only 8 distinct symptom patterns, the flu example converges in 0.15 seconds.

## Further reading

- Taisuke Sato, "A Statistical Learning Method for Logic Programs with Distribution Semantics" (1995) defines the semantics in the first section.
- Luc De Raedt, Angelika Kimmig, and Hannu Toivonen, "ProbLog: A Probabilistic Prolog and Its Application in Link Discovery" (2007) introduces BDD-based inference for it.
- Daan Fierens and others, "Inference and learning in probabilistic logic programs using weighted Boolean formulas" (2015) describes ProbLog2, which grounds, compiles, and counts the way this engine does.
- Randal Bryant, "Graph-Based Algorithms for Boolean Function Manipulation" (1986) introduces reduced ordered BDDs.
- Judea Pearl, *Causality* (2000, second edition 2009) covers `do()` and twin-network counterfactuals.
