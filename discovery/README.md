# discovery

Can a program come up with a scientific theory, rather than fit a curve someone chose?

This experiment tries with classical methods only: search over formulas and axioms, dimensional analysis, minimum description length, computer algebra, and consistency checking. There is no neural network and no language model anywhere in it. That matters for the long-term goal, a time-capsule test. The program gets only the data and theories that existed before a discovery, and we see whether it makes the discovery. A system trained on modern text could leak the answer from its training data. This one has no training data to leak from.

It has two rungs so far, one for each way new theories arise:

| Rung | Kind of discovery | What the program gets | What it finds |
| --- | --- | --- | --- |
| Kepler's third law (1619) | A law built from data | Distance, period, eccentricity, and inclination for the six planets known before 1781 | `a³/T²` is the same for every planet. With Jupiter's moons added, it posits a hidden property of the body being orbited |
| Maxwell's displacement current (1861) | A theory repaired to remove a contradiction | Electromagnetism as of about 1860, and the observation that a charging capacitor's charge changes | Ampère's law contradicts charge conservation. The only one-term repair is `ε₀μ₀ ∂E/∂t`, and the repaired theory predicts waves at the speed of light |

## Run it

```bash
cd discovery
pip install -e .                      # needs sympy
python -m discovery kepler
python -m discovery maxwell           # --max-ops 3 searches a bigger grammar
python -m unittest discover -s tests  # 18 tests, about 11 seconds
```

## Rung 1: Kepler's third law, built from scratch

```text
Searched 60,861 formulas over a, T, e, incl (23,140 distinct, 29,996 rejected for mixing units, 12 tautologies).
Best law: a**3/T**2 is constant across the six planets (worst row 0.69 sigma from the mean, 19.2 bits).
Same law as Kepler's T^2 ∝ a^3: yes.

Jupiter's moons: a**3/T**2 is constant there too.
Planets and moons pooled: no single constant fits both.
Within each system it holds, so the engine posits a hidden property K(primary) of the body being orbited. K(Sun) / K(Jupiter) = 1046.5.
  (Newton later identified K with G·M/4π². The Sun is about 1047 times as massive as Jupiter.)

At modern precision: no single value of a^3/T^2 fits the six planets. Jupiter's sits 0.1% above Earth's, close to what Jupiter's own mass predicts in Newton's version, a^3/T^2 ∝ M_sun + m_planet.
```

How it works (`laws.py`):

1. **Build every formula, smallest first.** The leaves are the table's columns. The operators are generic arithmetic: `*`, `/`, `+`, `-`, square, cube, and square root. Nothing in the grammar is about orbits.
2. **Prune with units.** `+` and `-` may only combine quantities of the same dimension, so `a + T` is never built.
3. **Prune tautologies.** Each formula also runs on random inputs. A formula that stays constant there, such as `a/a`, says nothing about planets.
4. **Keep invariants.** A law is a formula whose value is the same in every row, within the measurement precision. Precision comes from the digits written in the table: `0.387` means 0.387 ± 0.0005. Errors propagate through the formula by finite differences.
5. **Score by minimum description length.** A candidate costs the bits to write the formula, plus the bits to encode each row's deviation at measurement precision, plus Rissanen's ½·log₂ n bits for each fitted constant. The shortest total wins. Rewritings of the same law, such as `T/a^(3/2)`, are collapsed by an algebraic equivalence check.

When one constant fits each system but not both, the program introduces `K(primary)`, a quantity nobody measured that makes the books balance. The ratio it reports, 1046.5, matches the Sun-to-Jupiter mass ratio of about 1047.35 to within 0.1%. The program does not know that K is a mass. It only knows that K belongs to the body at the center.

What to keep in mind:

- **The planet table is rounded to roughly the precision Kepler had**, 3 figures for distance and 4 for period. At modern precision the law fails, which the program reports, because Kepler's law is an approximation. Jupiter's value is 0.10% above Earth's, close to the 0.095% that Jupiter's mass predicts. Saturn's and Venus's smaller deviations don't follow that pattern, and probably come from rounding or perturbations in my inputs.
- **The values are modern, not Kepler's own table.** A stricter time capsule would use the numbers from *Harmonices Mundi*.
- **This is BACON's level of discovery** (Langley and Simon, 1977 to 1987), done by exhaustive search instead of BACON's ratio heuristics. The program has two distractor columns to ignore, which BACON-style systems handle well. A hard version would hide the law among dozens of columns.

The tests also run the search on synthetic data it has never seen. It finds Boyle's law past a distractor column and a pendulum's `T²/L`. It finds nothing in random columns, and nothing in a numerically constant sum of a length and a time.

## Rung 2: the displacement current, by contradiction repair

```text
Starting theory (about 1860):
  gauss         ∂x Ex + ∂y Ey + ∂z Ez = ρ/ε0   [Coulomb's law, electrostatics]
  no_monopoles  ∂x Bx + ∂y By + ∂z Bz = 0   [no isolated magnetic poles are ever seen]
  faraday       -∂z Ey + ∂y Ez = -∂t Bx ; ...   [induction by changing magnetic fields, 1831]
  ampere        -∂z By + ∂y Bz = μ0·Jx ; ...   [forces between steady currents, 1826]
  conservation  ∂x Jx + ∂y Jy + ∂z Jz + ∂t ρ = 0   [charge on a capacitor plate changes exactly as current flows in]

Conflict: taking the divergence of ampere and reducing with the other laws gives μ0·∂t ρ = 0, but charge density changes while a capacitor charges.

Repairs considered:
  dropping ampere removes the conflict but throws away a law confirmed in the static case: rejected
  dropping conservation removes the conflict but throws away a law confirmed everywhere: rejected
  adding a term to a law confirmed only in statics (gauss, ampere): 44 candidates; 39 have the wrong units, 4 would change the confirmed static case, 0 empty the law, 0 leave the conflict
  add ε0·μ0·∂t E to the right side of ampere: removes the conflict
  the same search with units switched off, letting each term carry a new constant of any units: 44 candidates; 18 would change the confirmed static case, 0 empty the law, 25 leave the conflict
    survivor: add ε0·μ0·∂t E to the right side of ampere

Conflicts left: 0

Prediction check, waves f(x - v·t) in empty space:
  before the repair: none
  after the repair:  v = 1/(sqrt(ε0)·sqrt(μ0))
  with 1/sqrt(epsilon0·mu0) from Weber and Kohlrausch's 1856 electrical measurement: v = 3.107e+08 m/s
  Fizeau's 1849 optical measurement of the speed of light: 3.149e+08 m/s (1.3% apart)
```

How it works (`theory.py`, `fields.py`, `maxwell.py`):

1. **Every law is an explicit axiom over real vector fields.** `E`, `B`, and `J` are three components, each a function of x, y, z, and t, and every quantity has units. Each axiom records where it was confirmed. Ampère's law was measured with steady currents, so it is confirmed in the static case. Charge conservation was measured while capacitors charge, so it is confirmed everywhere.
2. **Find conflicts.** For each vector law, the program takes the divergence of both sides and reduces the result with the scalar laws and their time derivatives. Faraday's law reduces to 0, so it is consistent. Ampère's law reduces to `μ₀ ∂ρ/∂t = 0`, which says charge density can never change. That contradicts the capacitor observation.
3. **Generate repairs.** Dropping a law is a repair, but it throws away a law someone confirmed, so it is rejected. The other move adds one term to a law confirmed only in statics. The terms come from a generic grammar: the theory's own fields with `∂t`, `curl`, `div`, and `grad` applied up to two times (three with `--max-ops 3`, which gives 120 candidates). Nothing in the grammar names a displacement current.
4. **Check each repair.** It must have the right units. It must vanish in the static case, so it leaves the law unchanged where it was confirmed. It must not reduce the law to `0 = 0`. And the conflicting consequence must vanish identically, which the program checks by solving for the term's coefficient.
5. **Look for new predictions.** The program tries disturbances of any shape `f(x − v·t)` in empty space and solves for the speeds `v` the theory allows. Before the repair there are none. After it there is one, `1/√(ε₀μ₀)`.

The units-off run is the strong version of the result. Dimensional analysis alone leaves only five of the 44 candidates, so with units on, the consistency check barely has to work. With units off, every term may carry a new constant of any units. Consistency then rejects 25 terms that leave the conflict standing. It also fixes the surviving term's constant at exactly `ε₀μ₀`, the value Maxwell needed.

The speed numbers are as Maxwell quoted them in *On Physical Lines of Force* (1862): 310,740 km/s from Weber and Kohlrausch's electrical measurements and 314,858 km/s from Fizeau. Maxwell made the same comparison and concluded that light is an electromagnetic wave.

What to keep in mind:

- **People chose the observations and regimes.** Someone has to say that charge density is seen to change, and that Ampère's law was only tested with steady currents. Those labels are where the human judgment enters, and they are historically accurate, but a program that found them itself would be a bigger result.
- **The conflict finder looks for one kind of consequence**, the divergence of vector laws. That is the kind that matters here, and it is not general theorem proving.
- **Repairs are one term from a linear grammar.** Products of fields, nonlocal terms, and changes to two laws at once are outside the search.
- **The wave probe is a chosen probe.** Looking for traveling disturbances is a standard move, but the program doesn't decide on its own to look for waves.

## Design

A theory is a set of axioms, and every assumption is an axiom that can be removed. A system can only question assumptions it can see. If time were a built-in global, relativity of simultaneity could never be discovered, because simultaneity would not be a claim anywhere in the theory.

| Part | Built | Not yet |
| --- | --- | --- |
| Theory store | Axioms with units and confirmed regimes. Revision returns a new theory with a history | Concepts stored as measurement procedures |
| Generator, invention | Formulas from a grammar, smallest first. A hidden quantity that balances the books (`K(primary)`) | Conserved quantities and symmetries, unification, analogy, quantization |
| Generator, revision | Drop a law, or generalize one by adding a term | Weaken a law, promote an invariant to a postulate |
| Guidance | Units, MDL, tautology filter, confirmed regimes | Library learning across many problems, a learned grammar over moves, MCTS or genetic programming, interestingness heuristics |
| Checker | Integrability conditions reduced by computer algebra (SymPy) | An SMT solver. Z3 wasn't needed for either rung, so it isn't a dependency |
| Scorer | Fit, conflict removed, short, confirmed laws kept, new predictions | Symmetry as a score |

## Leakage rules

- **No answer-shaped building blocks.** Kepler's grammar is generic arithmetic over the table's columns. Maxwell's grammar is the theory's own fields under generic differential operators.
- **A rediscovery counts only if it is algebraically equivalent to the real law.** The tests check `a³/T²` by comparing log-exponent vectors, and check the repaired Ampère law by symbolic subtraction from `curl B − μ₀J − μ₀ε₀ ∂E/∂t`.
- **Report what was tried.** Both rungs print how many candidates each filter removed, so you can see how much the search, rather than the setup, did.

## Roadmap

1. **Mendel's hidden factors.** Pea-cross ratios such as 3:1 and 9:3:3:1, explained by positing unseen paired factors. This is the hidden-quantity move at a larger scale, and logicalmachine's EM learning could score candidate factor models.
2. **Newton's unification.** Falling bodies and the Moon's orbit as one inverse-square law. The program would need to find that `K(primary)` and the acceleration of a falling apple are the same quantity.
3. **Special relativity.** Maxwell's equations, Galilean mechanics, and the Michelson–Morley null result. The engine would have to find that simultaneity is an assumption and redefine it as a clock-synchronizing procedure. No Lorentz factor may be a building block.
4. **General relativity.** Probably out of reach. It needs new mathematics (curved geometry) that no grammar here could build, and its key observational anomaly, Mercury's perihelion, is small enough that many cheaper fixes fit it.

## Prior art

- BACON (Langley, Simon, Bradshaw, and Zytkow, 1977 to 1987) found Kepler's third law, Boyle's law, and others by searching for invariant ratios and products.
- AM (Lenat, 1976) and HR (Colton, 1999 onward) invented mathematical concepts with interestingness heuristics.
- Eureqa (Schmidt and Lipson, 2009) found conserved quantities in motion data by genetic programming.
- AI Feynman (Udrescu and Tegmark, 2020) recovered physics formulas with symbolic regression guided by units and symmetry.
- AI-Descartes (Cornelio and colleagues, *Nature Communications*, 2023) requires a discovered law to be derivable from background axioms, and rederived Kepler's third law that way.
- DreamCoder (Ellis and colleagues, 2021) grows a library of reusable concepts by compressing its own solutions.
