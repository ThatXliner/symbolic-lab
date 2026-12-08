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
