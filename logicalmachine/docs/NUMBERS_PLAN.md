# Plan: numbers that show where they came from

Built on the "Pedigreed numbers" design, which scored highest on average across the three judges (6.33, against 6.17 for Receipts and 6.0 for Counted). It takes in the judges' grafts and fixes every fatal flaw they found. The list of fixes is in the last section, so each one can be checked.

Facts checked against the working tree on 2026-12-08:
- `commute.lm` has 26 probabilistic clauses holding 30 numbers. The two annotated disjunctions (ADs) at lines 57-58 have three heads each.
- `lm ask -w commute "P(late | take(car))"` prints 0.2989 from exact inference over 21 random choices and a 59-node BDD.
- `traffic_jam` is line 61, `set_alarm` line 40, `0.03::late` line 88.

---

## 1. The idea

Every probability in a world gets a **pedigree**. A pedigree is a distribution over the number: Beta for one head, Dirichlet for an annotated disjunction. It also records where the number came from (`guessed`, `drafted`, `symmetry`, `counted`, `mechanism`, `learned`, `published`), how much evidence it is worth ("worth ~N cases"), and an optional citation. Numbers can be derived from first principles in several ways: counts from a named reference class, a declared symmetric partition, a rate over an exposure, an EM fit to logs, and later a local maximum-entropy constraint or a Fermi estimate. Each of these produces a pedigree and then compiles to an ordinary choice group. Exact BDD inference, `do()` and twin-network counterfactuals do not change. A bare `0.3::x` still means 0.3, so every existing world, test and tour gives byte-identical answers. It is now tagged `guessed` with a small, printed evidence weight.

The engine compiles each query's BDD once and evaluates it under many parameter draws in a single batched pass. Draws are tied, one per distinct number, shared by every grounding that uses it, and weighted by how well they explain the evidence. Each answer gets three additions:
- a range: "30%, plausibly 12 to 52%";
- the share of that range resting on each kind of source: "100% on guesses";
- a to-do list ranked by variance carried: "pin down `0.15::traffic_jam` first; 30 logged mornings would narrow the range by about a fifth".

Every policy choice that has alternatives is decided by a benchmark built before the feature. Examples are how wide a guess is, which propagation method ships, and whether to use Laplace or Jeffreys pseudo-counts. The benchmark scores against ground truth that the worlds' own declared numbers did not generate. After launch, a forecast ledger takes over as the judge of how much each kind of number is really worth.

Everything is stdlib Python (`random.betavariate`/`gammavariate`, `math.lgamma`/`erf`/`expm1`/`log1p`, `fractions`). It runs in Pyodide, with no LLM and no network at run time. Nothing is imported from `discovery/`, because it needs sympy. Its CSV header convention and its MDL bit cost are copied as small code.

Closest prior art is BetaProbLog (Verreet et al., AAAI 2022). It puts Betas on ProbLog facts and samples parameters over compiled circuits, which confirms the design ([paper](https://pedrozudo.github.io/assets/documents/publications/2022/verreet2022inferenceabs/verreet2022inferenceabs.paper.pdf), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/21245)). Cerutti et al. found that parameter Monte Carlo is calibrated. Subjective-logic operators and Dempster-Shafer were overconfident in their tests, by about 2x for Dempster-Shafer ([arXiv 2102.10865](https://arxiv.org/abs/2102.10865)). That is why the plan propagates Betas and does not use either.

---

## 2. What a world looks like

**There is no parser change.** Every new form is a wrapper functor in the existing `Term::Head` slot. It is intercepted in `KnowledgeBase.add_clause` beside the `t()` branch (engine.py:129-134). This avoids `@` (counterfactuals), `~` (in SYMBOL_CHARS), and the `to`/`from` infix operators the earlier designs proposed, which could collide with atoms.

### 2a. Today's file, untouched

```prolog
0.25::rain.                 % unchanged answer; pedigree: guessed, worth ~s cases
0.15::traffic_jam.
```

A file-wide default goes in the header, which worldinfo.py already parses:

```prolog
%% numbers: guessed         % default tag for bare numbers ("lm draft" writes: drafted)
```

A bare `p` becomes Beta(p·s, (1−p)·s), where `s` is the guess strength. `s` is one constant, printed in every ranged answer, chosen by the benchmark from {2, 4, 10}, and refitted for each tag from the ledger once enough forecasts resolve (step 13). `drafted` numbers are capped at a weight of 10 whatever the LLM claims. LLMs' nominal 95% intervals covered the truth only 9 to 44% of the time ([arXiv 2604.01896](https://arxiv.org/abs/2604.01896)).

### 2b. Counts from a named reference class

```prolog
cite(noaa_sf, "NOAA 1991-2020 normals, downtown SF, days with >= 0.01 in").
counts(71, 365, noaa_sf)::rain.                 % Beta(a0+71, a0+294); worth 365
counts(71, 365, noaa_sf, weight(0.3))::rain.    % power-prior discount: another station/era, worth ~110
```

ADs keep the one-annotation-per-head syntax, so the multi-head parse problem the judges flagged does not arise:

```prolog
counts(41, 80, my_log)::take(car); counts(33, 80, my_log)::take(train);
counts(6, 80, my_log)::take(bike) :- rain.      % -> Dirichlet(a0+41, a0+33, a0+6, a0+0 'none')
```

The engine checks that every head of the AD names the same N and that the head counts sum to at most N. Otherwise it raises `PrologError` with file:line.

The pseudo-count a0 is one constant, Laplace 1 or Jeffreys 0.5, chosen by the benchmark (D2) and printed. When a count is used, the point becomes the posterior mean. That is the one case where adding pedigree moves the headline, and the output says so in one line (section 3).

Counts can come from a table instead of being typed:

```prolog
:- table(mornings, 'data/mornings.csv').   % header: # source: my diary 2025-26 / # class: weekday mornings, Oakland
counts(K, N, mornings)::traffic_jam :- tally(mornings, [jam=yes], K), tally(mornings, [], N).
```

The CSV convention (`# source:`, `# class:`, `# units:`) is copied from discovery/discovery/data.py:1-15. The citation flows into the pedigree, so the output names the reference class.

### 2c. Symmetry over a declared partition

```prolog
mode(car). mode(train). mode(bike).
uniform(mode)::take(M) :- \+ rain.       % exact 1/3 each, tag symmetry (a physical claim: dice, shuffles)
indifferent(mode)::take(M) :- \+ rain.   % Dirichlet(1,1,1), tag ignorance, shown wide; partition printed
```

These expand in a new `KnowledgeBase.finalize()` before the first grounding, so the domain facts may come later in the file. The partition is printed because indifference depends on it. {car, train, bike} gives 1/3 each, and splitting train into {train, tram} changes every answer (Bertrand). Jaynes's transformation groups do not remove this ambiguity ([Drory 2015](https://arxiv.org/pdf/1503.09072), [Jaynes 1973](https://dc2.philarchive.org/rec/JAYTWP)). The same audit exposes an assumption the engine makes today without saying so: `t(_)` starts n heads at 1/(n+1), which counts "none" as one more equally likely option (engine.py:131-134). `lm numbers` will print it.

### 2d. Mechanisms: rates, exposures, delays

**This fixes a judge's flaw.** Leaf-derived values may appear **only inside the annotation term**. They may never appear in a body `is`, a comparison or any control flow. The body cannot see a leaf, so the ground program, and therefore the BDD, is identical on every draw by construction. Body-bound arguments are allowed when they are plain data, such as per-route counts from a table.

```prolog
quantity(accident_rate, seen(3, per(250, commute))).   % Gamma(a0+3, b0+250), tag counted
quantity(holdup_delay, between(5, 40, minutes)).        % guessed 90% interval -> lognormal
quantity(slack, 10, minutes).  quantity(early_slack, 25, minutes).

p_any(accident_rate, 1*commute)::accident_on_route.                       % Gamma-Poisson predictive
p_exceeds(holdup_delay, slack)::late :- held_up, \+ leave_early.         % = 0.708 (was a typed 0.8)
p_exceeds(holdup_delay, early_slack)::late :- held_up, leave_early.      % = 0.184 (was a typed 0.2)
```

I recomputed these numbers, because the earlier drafts had them wrong:
- The lognormal fitted to a 5-40 minute 90% interval gives P(>10) = 0.708 and P(>25) = 0.184. These agree with all three judges.
- The predictive for any accident in one commute, after 3 in 250, is 1 − (b/(b+t))^a. With a0 = 0.5 it is 1 − (250/251)^3.5 = **0.0139**. The earlier "0.0119" is the a0 = 0 value.
- The textbook example, 3 failures in 2 years with a horizon of 0.5 years, gives **0.488 only with an improper a0 = 0** and **0.542 with a0 = 0.5**. The plug-in 1 − exp(−λ̂t) gives 0.528. The rate prior a0 is benchmark decision D2b. Every quoted example in docs and tests states which a0 it uses, and the tests compute the expected value from the formula, not from a typed constant.

The plug-in rate is biased. Keeping the Gamma posterior changes the point, not just the error bars. Gamma-Poisson updating is standard in reliability work ([NIST handbook 8.2.5](https://itl.nist.gov/div898/handbook/apr/section2/apr25.htm), [8.4.6](https://itl.nist.gov/div898/handbook/apr/section4/apr46.htm), [NUREG lineage](https://www.nrc.gov/docs/ML2006/ML20064L951.pdf)).

Units are checked. `p_any` needs rate × time to be dimensionless, and a per-year rate with a horizon in days raises an error. The check uses a small dimension vector, copied in idea from discovery/units.py.

Note what this does and does not achieve. `holdup_delay 5 to 40 min` is still a guess, one level down. It now comes with a stated shape and units, and it feeds two clauses consistently. The output labels it `guessed interval` (section 3).

### 2e. Explicit ranges and real ignorance

```prolog
beta(3, 7)::important_meeting.            % tag guessed unless cite/source says otherwise
between(0.3, 0.6)::went_to_bed_late.      % 90% interval (section 7, default 3), Beta by quantile matching; the level is printed
guess(0.9, 20)::set_alarm.                % point 0.9, worth ~20 cases
interval(0.01, 0.1)::signal_failure.      % Knightian: hard bounds, no shape; answer reported as [lo, hi]
```

### 2f. Learned numbers

`lm learn` reads any pedigree on a `t(...)` clause as a prior and writes back:

```prolog
learned(212.3, 1000, 'patients.txt', latent)::flu.   % expected 212.3 of 1000; range by bootstrap
```

### 2g. What stays a typed guess in the derived commute

`0.15::traffic_jam`, the oversleeping numbers, and the `holdup_delay` interval. The output names them as the numbers the answer still rests on.

---

## 3. What the user sees

**Today's commute.lm, unchanged.** The point and node count are real. The range comes from a read-only prototype that reweighted the real 59-node BDD with 2,000 tied draws at s = 4, which took 0.13 to 0.33 s in CPython. The shares have about ±2 points of Monte Carlo noise. The file:line references below are real, and golden tests generate them rather than hand-typing them.

```
$ lm ask -w commute --spread "P(late | take(car))"
P(late | take(car)) = 29.9%   (the exact answer to the numbers as written)
  plausibly 12% to 52%        (80% range, given this model)
  this answer rests on 21 of the world's 30 numbers; all 21 are bare guesses,
    each read as worth ~4 cases. The width comes from that constant, not from evidence.
  pin down first (share of the range):
    27%  0.15::traffic_jam      guessed   commute.lm:61
     9%  0.9::set_alarm         guessed   commute.lm:40
     9%  0.25::rain             guessed   commute.lm:32
  exact inference · 21 random choices · 59 BDD nodes · 2,000 draws (weights' effective size 1,640)
```

**After the user adds data and mechanisms** (`commute_derived.lm`). Only 0.708 and 0.184 were computed. The other figures are illustrative until step 10 measures them.

```
$ lm ask -w commute_derived --spread "P(late | take(car))"
P(late | take(car)) = 27%     (was 29.9% with typed numbers: counted and derived values replaced 6 of them)
  plausibly 19% to 37%        (80% range, given this model)
  rests on: 44% guessed · 38% mechanism (assumes a lognormal delay) · 18% counted
  pin down first:
    0.15::traffic_jam            guessed            31%   log 30 mornings: 19-37% -> about 22-33%
    holdup_delay 5 to 40 min     guessed interval   22%   time 10 hold-ups
```

**`lm numbers commute_derived`** is the pedigree audit, with one line per number:

```
rain              0.195   counted    71 of 365 days + 0.5 each side, NOAA 1991-2020   worth 365
take(car) | rain  0.51    counted    41 of 80 rainy mornings, my_log                   worth 80
late | held_up    0.708   mechanism  P(holdup_delay > slack 10 min), lognormal 5-40 min, guessed interval
accident          0.0139  mechanism  1-(250/251)^3.5: 3 accidents in 250 commutes, a0 = 0.5
traffic_jam       0.15    guessed    typed number, worth ~4 (guess strength s = 4)
t(_) heads        1/(n+1) note: counts "none" as one more equal option
warning: two counts(...) clauses share the head late/0; they combine by noisy-or, which double-counts nested classes
```

**`why` output** gets a new "rests on" section beside the existing levers. The two are labelled differently: levers say "if you learned X"; "rests on" says "if the number for X is wrong". A lever measures the value of observing an event. "Rests on" measures how much variance a parameter carries, summed over all its groundings. The two agree only for a single-grounding fact with no evidence, which is the Birnbaum identity ([Chan and Darwiche 2002](https://arxiv.org/pdf/1106.1814.pdf)).

**Refusals are explicit.** If the answer used the Monte Carlo fallback (budget exceeded, world.py:287-302), the output is "no range: this answer is already sampled; ranges need an exact BDD". If the effective size of the weights is too small, it is "range unreliable: the evidence is rare under these numbers (effective draws 40 of 2,000)", and then S is doubled once before giving up.

---

## 4. Build steps

Each step ends in a verifiable state. Another agent has uncommitted edits in infer.py, world.py and render.py (Explanation.reasons, _reasons), so most code goes in new modules, and edits to those three files are thin call sites made after rebasing on that agent's commit.

**0. Benchmark harness first** (`bench/numbers/`, laid out like reader/bench). Section 5 describes the three tracks. Record the baseline (typed point worlds plus ML `lm learn`) and the fixed-width logit-band baseline.
*Verify:* `python3 bench/numbers/score.py --method baseline --split dev` is deterministic for a given seed. The numbers are recorded in `bench/numbers/RESULTS.md`. The harness has a wall-clock budget of at most 10 minutes for dev on a laptop, measured and printed.

**1. Refactor with no behaviour change.**
- Extract stick-breaking into `infer.set_group_probs(comp, key, probs)`, used by `Compiler.group_var_list` (infer.py:102-118) and `learn._refresh` (learn.py:113-124).
- Lift `_ranks`/`spearman` from fermi.py:606-640 into `stats.py` and re-import them in fermi.
*Verify:* the full pytest suite passes unchanged, and grep finds one stick-breaking implementation.

**2. `dists.py`, the minimal maths.** Beta, Dirichlet (normalised gammas), Gamma, lognormal from an interval (the same rule as `fermi._lognormal_from_ci`, fermi.py:393), the regularised incomplete beta and gamma (Lentz continued fraction with `lgamma`), quantiles by bisection, and `fit_between`. No Erlang C or maxent yet, to keep the maths surface small in early steps.
*Verify:*
- The Beta(2,2) CDF matches 3x² − 2x³ to 1e-10.
- The Gamma CDF at a = 1 matches the exponential.
- `fit_between(0.3, 0.6)` round-trips its quantiles to 1e-6.
- The lognormal from 5-40 gives P(>10) = 0.7083.
- Dirichlet draws sum to 1.
- The tests run under check_playground.mjs.

**3. Pedigrees in the engine.**
- Add `ProbClause.pedigrees` (engine.py:53-64).
- `add_clause` parses the wrapper and **replaces the term with its point value as a literal**, so Grounder and every reader of `g.probs` never see a pedigree. This is the Receipts graft.
- The `spec_key` is (clause id, head index, evaluated spec args), so body-bound per-route counts get separate draws and global ones get one.
- Add `%% numbers:` and `cite/2`, `source/3` and `table/2` as inert directives (engine.py:551-559).
- Add `lm numbers`.

*Verify:*
- Every bundled world's `tour` and `%% try:` answers are byte-identical.
- `beta(3,7)::x` answers 0.3 and no longer raises "bad probability".
- An AD whose heads name different N values raises with file:line.
- `lm numbers commute` lists **30 numbers in 26 clauses**, all tagged guessed.

**4. `spread.py` with batched WMC.**
- Add `bdd.wmc_batch(u, P)`: one bottom-up pass in memo order, where each node holds a length-S list (with `array('d')`). This replaces S separate passes and their per-draw dict and stack overhead.
- Draw once per `spec_key` and set each draw's weights through `set_group_probs`. q is recomputed from the sampled p, never reused from the clamp in group_var_list.
- Compute N_s = WMC(q∧e) and D_s = WMC(e). The range is the weighted quantiles of N_s/D_s with weights D_s (self-normalised importance sampling toward p(θ|e)).
- Report the Kish effective size (ΣD)²/ΣD². Below 200, double S once, then refuse.
- Stop early once the interval endpoints are stable to ±0.5 points.
- Add a node cap for spread, tuned in step 4's timing check: about 20k nodes in Pyodide and 200k in CPython. Above the cap, show only the delta-method preview (step 5), labelled "approximate".
- Add `Estimate.spread` as a field separate from the Monte Carlo `stderr` (infer.py:204-218).

*Verify:*
- On sprinkler and alarm, the batched range equals the per-draw `bdd.wmc` loop exactly at the same seed. It also equals brute-force recompile-per-draw on **200 draws**. 20k recompiles would cost hours, as a judge pointed out.
- On smokers, tied draws give a wider range than untied draws, and the range matches recompile-per-draw.
- The commute range reproduces the prototype within ±0.01.
- p95 is at most 0.3 s in CPython and at most 1.5 s in check_playground.mjs for bundled worlds under the cap.

**5. Gradient, shares and the to-do list.**
- Add `bdd.wmc_grad(u, probs)`, the reverse-mode adjoint of wmc (Darwiche's differential approach, [JACM 2003](https://dl.acm.org/doi/10.1145/765568.765570); gradient semirings in algebraic model counting, [Kimmig et al.](https://arxiv.org/pdf/1211.4475)). It is chained through stick-breaking and summed per `spec_key`. Use it as the instant delta-method preview.
- Shares come from **D_s-weighted** rank correlation or pick-freeze estimates over the same draws, so conditional queries report posterior shares, not prior ones. For unconditional untied queries the closed form is the first-order Sobol term (∂P/∂θ)²·Var θ / Var P, which is exact because P is multilinear ([Ballester-Ripoll and Leonelli](https://arxiv.org/pdf/2406.05764.pdf)).
- The to-do list uses the preposterior factor ESS/(ESS+m).
- Add the "rests on" block in `why`.

*Verify:*
- The gradient matches central finite differences to 1e-7 on every bundled world.
- On a single-grounding fact with no evidence, the gradient equals `Lever.swing`.
- Closed-form and Monte Carlo shares agree within 0.03 on multilinear cases.
- Section 5 lists the oracle checks for the to-do list.

**6. Symmetry: `uniform`/`indifferent` and `finalize()`.**
*Verify:*
- puzzles.lm rewritten with `uniform` gives today's exact answers, printed as fractions (render.py:93).
- A domain declared after the clause still expands.
- Splitting bus into {bus, tram} visibly changes `indifferent` output, and the partition is printed.

**7. Mechanisms and units in `derive.py`:** `p_any`, `p_exceeds`, `first_of` (competing risks λ_i/Σλ as an AD), `k_of_n`, `survive`, `erlang_c`, `p_wait_over`.
*Verify:*
- The Gamma-Poisson predictive matches a 1e6-draw Monte Carlo to 1e-3 at both a0 values (0.488 at a0 = 0, 0.542 at a0 = 0.5).
- M/M/3 with λ = 9 and μ = 4 gives Erlang C = 0.568 and P(W > 0.5) = 0.127.
- `p_wait_over` raises at ρ ≥ 1.
- A unit mismatch raises an error.
- A leaf referenced in a body `is` or comparison raises a GroundingError that names the clause. This is the structural guarantee from section 2d.

**8. Bayesian `learn.py`.**
- The M-step becomes MAP: (num + a − 1)/(den + a + b − 2), with a and b taken from the clause's pedigree. This fixes the case where a clause seen 0 of 3 times learns 0.0 and then raises InconsistentEvidence.
- `LearnResult.counts` exposes num/den.
- Add the `learned(...)` writeback.
- Add `--bootstrap B`, which resamples the deduplicated example weights (learn.py:61-64) over the already-compiled BDDs. The CLI default is B = 20. The playground uses B = 10 with a 5 s deadline and labels the range "approximate".
- Expected counts overstate certainty when causes are latent (Louis 1982; [Gutmann et al. LFI-ProbLog](https://lirias.kuleuven.be/retrieve/322555); PRISM VB-EM, [Sato et al.](https://link.springer.com/doi/10.1007/s10472-009-9135-8)).

*Verify:*
- flu still recovers 0.20 ± 0.02.
- A 0-of-3 clause learns above 0 and later evidence no longer raises.
- On 50 resampled `truth.lm` datasets, the chosen method's 80% interval covers the true value 75 to 85% of the time.

**9. Tables and pooling.**
- Add `tables.py` (CSV with headers), `tally/3`, and `weight(W)` discounts.
- Add `:- pool(pred/N)`: empirical-Bayes Beta-Binomial by a 1-D search over κ on the log Beta-Binomial likelihood. Efron and Morris's batting averages cut squared error about threefold ([arXiv 1603.09144](https://arxiv.org/pdf/1603.09144)).
- Add `.csv` to build_playground.py:20.

*Verify:*
- `# source:` shows up in `lm numbers`.
- A pooled group with 3 rows moves toward the group mean, and one with 3,000 rows does not.
- The CSV runs in the playground.

**10. Derived worlds.** Write `commute_derived.lm` and `reliability_derived.lm` as new files, working only from the author brief, then race them.
*Verify:* the acceptance rule in section 5. Derivation forms that lose are not promoted in the docs.

**11. Local maxent:** `maxent(mode, [mean(exposure, between(0.05, 0.2))])::take(M) :- rain.`
- One constraint is solved by bisection on λ. Two or three use damped Newton with a hand-written solve.
- The solve is **cached per draw by the distinct evaluated constraint vector, not per grounding**, which removes the per-grounding cost a judge flagged.
- This is Gibbs form, per mechanism, so do() keeps its meaning ([Caticha review](https://ar5iv.labs.arxiv.org/html/2107.04529)).

*Verify:*
- It matches a brute-force entropy grid to 1e-6.
- With no constraints it gives uniform.
- An infeasible mean raises GroundingError.
- It ships only if it beats `indifferent` and counts-only at n = 0 and n = 20.

**12. Interval (credal) pedigrees.**
- Exact bounds come **only** from vertex enumeration, for up to 10 interval parameters (1,024 × 2 WMC with the batched pass).
- Above 10, report a sound per-node outer bound (min/max over endpoints at each node) and a coordinate-ascent inner bound. Label the result "at most" unless the two meet.
- The earlier "constant gradient sign" shortcut is dropped, because a point check cannot prove a sign over a box ([Liell-Cock and Staton](https://arxiv.org/abs/2607.20801), [Mattei et al.](https://www.ime.usp.br/~ddm/publication/mattei-2020-ijar/mattei-2020-ijar.pdf)).

*Verify:* on random 4-to-10-parameter worlds, every "exact" result equals vertex enumeration, and every outer bound contains it.

**13. Forecast ledger** (LANDSCAPE step 3): `lm forecast/resolve/score`.
- Storage is append-only JSONL in the CLI and localStorage with export in the playground.
- Each record holds the world hash, `Question.notation()`, p, the range, the spec_keys with their tags, and the gradients.
- Scores: clamped log score and Brier score, as skill against both a 50% baseline and the base rate; band coverage; a PAV/CORP reliability diagram with the MCB/DSC/UNC split ([Dimitriadis et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7923594)); an anytime-valid e-value ([Arnold et al.](https://doi.org/10.1214/22-AOAS1697)); and the share of forecasts still unresolved.
- Resolutions feed `learn` as examples.
- Once a tag has at least 50 resolutions, `s` for that tag is refit prequentially, in the spirit of Cooke's classical model. Performance weighting beat equal weighting in 32 of 33 studies in-sample, though it lost some accuracy out of sample ([Colson and Cooke](https://ideas.repec.org/a/eee/reensy/v163y2017icp109-120.html)). Before that, ranges print "provisional".
- do() and counterfactual forecasts are stored but marked unscorable.

*Verify:*
- A replayed calibrated stream gives about 80% coverage and E < 20.
- A stream at 1.5× logit crosses E > 20.
- The prequential fit of `s` beats the constant on held-out resolutions.

**14. `lm draft`** emits `between(L, H)` tagged `drafted` with a reference-class comment. Validation **rejects any counts/seen/learned form in drafted text**, so an LLM cannot fake counts.
*Verify:* test_draft passes, and on the drafted split the capped version's IS80 is no worse than the uncapped one.

**15 (later, same gate). Exchangeable families and the Fermi bridge.**
- Exchangeable families use a discretised shared θ as a hidden AD. The corrected size bound is **about K × members nodes when θ is ordered first**, and more when other variables come between θ and the members. Measure it; do not assume it.
- The Fermi bridge uses the lognormal-monomial closed form via `erf`, with Monte Carlo flagged as a fallback.

---

## 5. The benchmark that decides

`bench/numbers/` uses reader/LOOP.md's keep-only-if-better loop. No LLM runs at score time, and drafted worlds are cached `.lm` files. It has three tracks, because one track alone is either circular or blind to correctness.

**Why only real outcomes may judge sources.** A simulator is someone's assumed world. If counted or derived numbers beat guesses on simulator outcomes, that shows only that a method recovers what we wrote into the simulator, which is the same act as deriving the probability (the user's objection, 2026-12-08). So simulators test the machinery, and only recorded outcomes test whether one kind of number is worth more than another.

**Track A, machinery: calibration (simulation-based).** Draw true parameters from each world's declared pedigrees, simulate data, and check whether the 80% range for P(q|e) contains the true P(q|e). Correct inference must hit 80% by construction, so any gap is a bug or a costly approximation. This track checks the propagator only. It cannot show that counting beats guessing.

**Track B, reality: real recorded outcomes only.** No simulator output appears in Track B.
- Public datasets with recorded outcomes, cached offline as CSV with `# source:` and `# licence:` headers, and a fetch script that rebuilds each file. First NOAA GHCN-Daily (daily rain by station, public domain), then BTS airline on-time performance (delays, the commute analogue), then a transit agency's published delay data and resolved forecasting questions where the licence allows. The user's own logs, if they share any, join as one more dataset.
- Each world is built from the training years with the guessed, counted, derived and learned forms, and scored on held-out later years. Splits are by station or route as well as by time, so a method cannot tune to one place.
- Guessed and drafted numbers are written, and committed, before the author sees the held-out years. The author brief states what the author may know.
- Data budgets are n ∈ {0, 20, 200} training rows, plus the full training years.

**Track C, machinery: misspecification (simulation-based).** The truth is drawn 3× wider than declared. A method must not lose coverage here.

**Metrics:**
- Log-skill: clamped log score of held-out outcomes as skill against the base rate.
- IS80: the Gneiting-Raftery interval score of the 80% range, with coverage beside it.
- Point absolute error.
- Reported, never optimised: typed share, guess share of variance, ms per query in CPython and Pyodide, and the effective size of the weights.

**Baselines:**
- Typed points.
- A **fixed-width logit band**, ±k with k fitted on dev. The zero-width "status quo" interval is a strawman, so it is not the baseline.

**Each decision has a named judge.** A "log-skill must rise" rule cannot be met by choices that leave the point unchanged, so those choices are judged on intervals:

| Decision | Judged by | Track |
|---|---|---|
| D1 guess strength s ∈ {2, 4, 10} | IS80, coverage | B, real outcomes (then the ledger) |
| D2 Laplace vs Jeffreys counts; D2b rate a0 | IS80 at n = 0/20, log-skill | B |
| D3 headline: plug-in vs evidence-weighted mean (prototype: 29.9% vs 30.9%) | log-skill; default stays plug-in unless it wins on dev **and** val | B |
| D4 tied vs per-grounding draws | coverage | A (smokers, town) |
| D5 EM-count Beta vs bootstrap for latent | parameter coverage | A (learning split) |
| D6 delta method vs weighted Monte Carlo shares | Spearman and top-3 overlap against a brute-force oracle (pin each number to truth, measure variance drop) | A |
| D7 no pooling / full pooling / empirical Bayes | IS80 at mixed n | B |
| D8 draws S ∈ {200, 500, 1000} | smallest S within 1% of S = 4000 | A |
| Derivation forms (symmetry, maxent, mechanism) | log-skill at n = 0 **and** n = 20, plus IS80 no worse | B, real outcomes |
| Preposterior claim "n cases narrows by x" | median relative error ≤ 25% against actually adding n simulated cases | A |

**Guards on every change:**
- `tests/` passes.
- Bare-number worlds give byte-identical answers.
- Val IS80 and log-skill do not get worse.
- Coverage on val stays within 0.75 to 0.85.
- The misspecified split loses no coverage.
- p95 timing budgets hold.

Only Track B, real outcomes, decides D1, D2, D3, D7 and the derivation forms. Tracks A and C can veto a method for being miscalibrated, but a simulator result is never cited as evidence that one source type beats another.

Agents read only dev misses. Test is run rarely and its totals go into RESULTS.md. After launch, the ledger (step 13) is the authority on how much each source is really worth.

---

## 6. What we deliberately skip, and why

- **Global MaxEnt / Markov logic / PSL semantics.** They couple every atom, which breaks the per-mechanism reading that do() and counterfactuals need ([Kuželka et al.](https://arxiv.org/pdf/1709.05825v4.pdf)). Maxent stays local to each choice group.
- **Nilsson LP entailment.** It is exponential in atoms ([Klinov and Parsia](https://arxiv.org/pdf/1905.05665)). It might come later as a capped audit command, not as semantics.
- **Structure learning (`structure.py`, exact Silander-Myllymäki DP).** 2^16 × 16 pure-Python family scores take minutes in CPython and are unusable in Pyodide. LIFTCOVER and MaxSynth are deferred for the same reason. The evidence for LIFTCOVER is mostly the authors' own benchmarks ([Nguembang Fadja and Riguzzi](https://sfera.unife.it/retrieve/e309ade1-ec2a-3969-e053-3a05fe0a2c94/fastcover_mlj.pdf)), and MaxSynth needs clingo.
- **Subjective logic and Dempster-Shafer outputs.** Both were miscalibrated in the only head-to-head on circuits ([Cerutti et al.](https://arxiv.org/abs/2102.10865)). Numeric ranges cost the least trust with readers ([van der Bles et al., PNAS 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149229)).
- **The exact second moment by BDD self-product.** It is quadratic in BDD size (1.2M pair states on a 4k-node BDD in the prototype). It is kept only as a test oracle.
- **Reference-class semantics (`:- reference`).** It changes grounding. Until then, the engine warns when two counts clauses share a head, because noisy-or double-counts nested classes.
- **A bundled base-rate almanac (`basis/`).** Its value is real, but each source needs a build script, a licence check and a freshness check. One spot check showed a typed "91 rainy days in SF" against NOAA's figure of about 71 ([SF climate](https://www.weather.gov/media/mtr/climate/SFD_CLIMATE.pdf)). That example uses one cited count, not an almanac.
- **Transient queueing, Bessel-function M/M/1, continuous-time BNs, and program-space MCMC (AutoGP/CrossCat).** The payoff per line of code is low, and they are too slow in Pyodide.
- **Importing `discovery/` or sympy.** It breaks zero dependencies. Only the CSV convention and the MDL formula are copied.
- **Spread on the Monte Carlo fallback path.** It would compound two noise sources, so the engine refuses. The town world gets no range until lifted inference exists.

---

## 7. Open questions for the user

The user has not answered these yet. The build uses these defaults, and each one can be revisited:
1. Ranges are opt-in with `--spread`.
2. Counts move the point to the posterior mean, and the output prints a "was X%" line.
3. `between(L, H)` is a 90% interval, matching Fermi's `a to b`.
4. Real logs were requested and are not blocking. Track B starts on public data.
5. The ledger is a JSONL file next to the world.
6. The playground shows the delta-method preview first and fills in the sampled range afterwards.
7. Mechanism-derived numbers are tagged `mechanism`.

1. **Default display.** Should ranges show by default in the CLI and playground, or only with `--spread`, until the ledger has fitted `s`? Default-on makes every guessed world visibly wide, which is the honest result.
2. **Headline when counts exist.** Counted numbers move the point to the posterior mean: 72/367 for rain, not 71/365. Is it acceptable that adding data moves the headline, given that the output prints a "was X%" line?
3. **Interval level.** Should `between(L, H)` mean an 80% or a 90% interval? The two differ by about 2× in implied evidence, and Fermi's `a to b` is 90%. Fermi consistency suggests 90%. Elicitation research suggests 80% is easier for people to judge.
4. **Data you have.** Do you have real logs (mornings, commutes, failures) to put in the test split? Real outcomes would make Track B more convincing than simulators.
5. **Ledger home.** A JSONL file next to the world, or a per-user file in `~/.logicalmachine/`? In the playground, is a local-only store with export acceptable?
6. **Pyodide budget.** Is 1.5 s p95 per ranged query acceptable, or should the playground show the delta-method preview first and fill in the sampled range afterwards?
7. **Scope of "derived".** Should mechanism-derived numbers be shown as `mechanism` (an assumption that gets its own share of the spread) or should they inherit the tag of their weakest input? The plan does the former and prints the assumption.

---

### Judge flaws and how they are fixed

| Flaw | Fix |
|---|---|
| Leaf values could change grounding per draw | Leaves only in the annotation term; body use raises (2d, step 7) |
| Per-draw maxent cost | Cached per distinct constraint vector (step 11) |
| Wrong exchangeable bound | Corrected and measured (step 15) |
| 20k recompiles in tests | 200-draw recompile check plus an exact batched-vs-loop check (step 4) |
| Large maths surface | Staged: minimal dists first, mechanisms in step 7 |
| No node cap or batching | `wmc_batch` and a node cap with a delta-method preview (step 4) |
| No effective-size check on weights | Kish size, double S, refuse (step 4) |
| Unweighted shares under evidence | D_s-weighted (step 5) |
| Unbounded bootstrap | B = 20 CLI, 10 with a deadline in playground (step 8) |
| `to`/`from` operators | Wrapper functors only (2) |
| Multi-head AD annotation | Per-head counts with a shared N (2b) |
| Wrong 0.0119/0.488 numbers | Recomputed: 0.0139; 0.488 needs a0 = 0, 0.542 at a0 = 0.5 (2d) |
| Wrong "21 numbers" check | 30 numbers in 26 clauses, 21 in this query (step 3, section 3) |
| Circular benchmark | Tracks A and C test only the machinery; Track B is real recorded outcomes on held-out years and places (5) |
| Unmeetable acceptance rule | A judge named per decision (5) |
| Strawman baseline | Fitted logit band (5) |
| Wrong line refs | Generated golden refs (3) |
| Unexplained point move | "was X%" line (3) |
| Credal "sign constant" shortcut | Vertex enumeration or "at most" (step 12) |
| Structure search too slow in Pyodide | Skipped (6) |
| Faked LLM counts | Draft validation rejects count forms (step 14) |
| Guessed range is a relabelled constant | Output says so; ledger refits per tag (3, step 13) |