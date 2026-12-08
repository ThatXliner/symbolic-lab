# Results

## Step 0 baselines, 2026-12-08

Rain, seed 0. Bands are fitted on dev, so dev band rows are in-sample.

**dev** (5 stations, 45 answers each)

| Method | Days | Log loss | Skill | IS80 | Cover | Abs err |
| --- | --- | --- | --- | --- | --- | --- |
| guess | 0 | 0.8583 | +0.076 | 0.632 | 0.00 | 0.0632 |
| guess + band ±0.60 | 0 | 0.8583 | +0.076 | 0.254 | 0.80 | 0.0632 |
| learn (ML) | 20 | 1.3293 | −0.431 | 1.667 | 0.00 | 0.1667 |
| learn + band ±1.25 | 20 | 1.3293 | −0.431 | 1.108 | 0.73 | 0.1667 |
| learn (ML) | 200 | 0.8563 | +0.078 | 0.514 | 0.00 | 0.0514 |
| learn + band ±0.35 | 200 | 0.8563 | +0.078 | 0.256 | 0.80 | 0.0514 |
| learn (ML) | all | 0.8360 | +0.100 | 0.126 | 0.00 | 0.0126 |
| learn + band ±0.10 | all | 0.8360 | +0.100 | 0.050 | 0.73 | 0.0126 |

**val** (4 stations, 36 answers each)

| Method | Days | Log loss | Skill | IS80 | Cover | Abs err |
| --- | --- | --- | --- | --- | --- | --- |
| guess | 0 | 0.8079 | +0.075 | 0.596 | 0.00 | 0.0596 |
| guess + band ±0.60 | 0 | 0.8079 | +0.075 | 0.224 | 0.94 | 0.0596 |
| learn (ML) | 20 | 1.3878 | −0.589 | 1.617 | 0.00 | 0.1617 |
| learn + band ±1.25 | 20 | 1.3878 | −0.589 | 1.135 | 0.58 | 0.1617 |
| learn (ML) | 200 | 0.8016 | +0.082 | 0.437 | 0.00 | 0.0437 |
| learn + band ±0.35 | 200 | 0.8016 | +0.082 | 0.229 | 0.78 | 0.0437 |
| learn (ML) | all | 0.7894 | +0.096 | 0.156 | 0.00 | 0.0156 |
| learn + band ±0.10 | all | 0.7894 | +0.096 | 0.071 | 0.75 | 0.0156 |

What the baselines say:
- A language model's guess is worth about 200 days of maximum-likelihood counts here, and far more than 20. Maximum likelihood on 20 days is worse than knowing nothing (skill −0.43 and −0.59), because it writes 0s and 1s from tiny cells. That is the gap a prior (counts plus a pseudo-count, or a guess with a weight) should close, and decision D2 will measure it.
- A fixed band fitted on dev holds up on val: 94% coverage for guesses, 78% for 200 days. This is the baseline the plan's Beta ranges must beat on IS80.
- Skill tops out near +0.10 even with 25 years of data. Most of what the questions can know is the base rate; persistence and season add a little.

## Step 3: counts as a number form, 2026-12-08

The `counts(K, N, train)` form, written from the sampled training days, on dev. Points only: ranges arrive in step 4, so IS80 here is a zero-width range.

| Method | Days | Log loss | Skill | Abs err |
| --- | --- | --- | --- | --- |
| guess | 0 | 0.8583 | +0.076 | 0.0632 |
| learn (ML) | 20 | 1.3293 | −0.431 | 0.1667 |
| counts, Laplace (+1) | 20 | 0.9106 | +0.020 | 0.1177 |
| counts, Jeffreys (+0.5) | 20 | 0.9282 | +0.001 | 0.1289 |
| learn (ML) | 200 | 0.8563 | +0.078 | 0.0514 |
| counts, Laplace (+1) | 200 | 0.8491 | +0.086 | 0.0450 |
| counts, Jeffreys (+0.5) | 200 | 0.8522 | +0.083 | 0.0480 |

- A pseudo-count fixes most of maximum likelihood's damage at 20 days (−0.431 to +0.020).
- Laplace beats Jeffreys on points at both budgets. D2 also needs IS80 at n = 0 and 20, so it is decided after step 4; the engine uses Laplace meanwhile.
- The guess still beats 20 counted days. The plan's answer is to treat a guess as the prior that counts update, in step 8.

## Step 4: pedigree ranges on real outcomes, 2026-12-08

Methods ending in `~` answer with the 80% range `logicalmachine.spread` gives from their numbers' pedigrees, at 1,000 draws. IS80 is the interval score against the held-out frequency; lower is better.

**Counted numbers (D2, and pedigree ranges against the fixed band)**

| Method | Days | dev IS80 | dev cover | val IS80 | val cover |
| --- | --- | --- | --- | --- | --- |
| learn + band | 20 | 1.108 | 0.73 | 1.135 | 0.58 |
| counts, Laplace~ | 20 | 0.550 | 0.76 | 0.420 | 0.86 |
| counts, Jeffreys~ | 20 | 0.548 | 0.78 | 0.448 | 0.86 |
| learn + band | 200 | 0.256 | 0.80 | 0.229 | 0.78 |
| counts, Laplace~ | 200 | 0.187 | 0.80 | 0.181 | 0.83 |
| counts, Jeffreys~ | 200 | 0.204 | 0.76 | 0.183 | 0.86 |
| learn + band | all | 0.050 | 0.73 | 0.071 | 0.75 |
| counts, Laplace~ | all | 0.075 | 0.36 | 0.073 | 0.33 |

- **D2 is decided: Laplace.** It wins on points at both budgets and splits, and on IS80 it wins or ties.
- **Counted ranges beat the fitted band** at 20 and 200 days, on both splits, with coverage near 80%.
- **With all 25 training years, counted ranges are overconfident** (33-36% coverage). The ranges assume 2016-2024 is exchangeable with 1991-2015, and it is not: the held-out years drift more than 9,000 days of counts allow. The band, fitted on dev, absorbs that drift. This is what the plan's `weight(W)` discount is for, and it needs a rule for choosing W, which is open.

**Guess strength (D1).** The drafted guesses, read as Beta(sp, s(1 − p)):

| s | dev IS80 | dev cover | val IS80 | val cover |
| --- | --- | --- | --- | --- |
| 2 | 0.596 | 1.00 | 0.578 | 1.00 |
| 4 | 0.472 | 1.00 | 0.462 | 1.00 |
| 10 | 0.322 | 0.98 | 0.324 | 0.97 |
| 20 | 0.263 | 0.84 | 0.246 | 0.97 |
| 40 | 0.276 | 0.62 | 0.237 | 0.72 |
| fitted band ±0.60 | 0.254 | 0.80 | 0.224 | 0.94 |

- These guesses are worth about 20 cases, more than the plan's grid {2, 4, 10} and more than its cap of 10 for drafted numbers. They are a language model's points about US climate, a domain it knows well, so this is not evidence about hand-typed guesses or other domains.
- **D1 stays open.** The engine keeps s = 4 for typed guesses. A second real dataset, and later the forecast ledger (step 13), should set s per tag.

**Refusals.** On the 63 ground example questions of the bundled worlds, ranges took p50 0.037 s and p95 0.199 s in CPython (budget 0.3 s). Nine were refused because the evidence is rare under s = 4: four in alarm, whose 0.001-scale numbers become Beta(0.004, 3.996), and five in genetics, whose Mendelian 0.5s are symmetry, not guesses (step 6's `uniform` form). One town question needs sampling and gets no range.
