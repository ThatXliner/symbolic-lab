"""Score ways of writing a world's numbers on real outcomes in held-out years.

    python3 bench/numbers/score.py                         # every method, dev split
    python3 bench/numbers/score.py --method guess --split val
    python3 bench/numbers/score.py --split test            # rarely

A method fills a task's number slots from what it may know: a guess written
before anyone saw the data, or the first n training days. Each question is
then answered by the engine and scored against the held-out years
(2016-2024) at the same place. Splits are by place, so a method tuned on dev
stations is judged on stations it never saw.

Metrics, averaged over every (place, question):
    log loss    bits per held-out outcome, clamped to [0.001, 0.999]
    skill       1 - log loss / log loss of the training years' base rate
    IS80        Gneiting-Raftery interval score of the 80% range against the
                held-out frequency (width + 10 x any miss); a point is a zero-width range
    cover       share of 80% ranges holding the held-out frequency
    abs err     |answer - held-out frequency|
    undefined   answers the method could not give in full: its numbers made
                the evidence impossible (scored as 50%), or the engine refused
                a range (scored as the point with a zero-width range)

Methods ending in ~ answer with the 80% range their numbers' pedigrees give
(logicalmachine.spread); guess~sK reads each guess as worth K cases.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from logicalmachine import World, pedigree  # noqa: E402
from logicalmachine.infer import InconsistentEvidence  # noqa: E402
from logicalmachine.learn import learn  # noqa: E402
from logicalmachine.parser import parse_term  # noqa: E402
from logicalmachine.spread import NoSpread, spread  # noqa: E402
from tasks import SPLITS, Row, Task, tasks  # noqa: E402

CLAMP = 0.001
BUDGETS = [0, 20, 200, "all"]
GUESSES = {"rain": json.loads((HERE / "guesses" / "rain.json").read_text())}


@dataclass
class Answer:
    p: float
    lo: float
    hi: float
    undefined: bool = False


# ------------------------------------------------------------------ methods

def guess(task: Task, n, seed: int, world_only: bool = False):
    """The numbers a guesser wrote before seeing any data. Ignores the budget."""
    family, place = task.name.split("/")
    numbers = {k: str(v) for k, v in GUESSES[family][place].items()}
    world = World.from_text(task.world(numbers))
    return world if world_only else _ask(world, task)


def learned(task: Task, n, seed: int) -> dict[str, Answer]:
    """Maximum likelihood with `lm learn` on n training days, starting every number at 0.5."""
    world = World.from_text(task.world({k: "t(0.5)" for k in task.slots}))
    rows = sample(task.train, n, seed)
    if rows:
        learn(world, [[(parse_term(a)[0], v) for a, v in row.items()] for row in rows])
    return _ask(world, task)


def counted(prior: float):
    """Each number written as counts(K, N, train) from n training days, with `prior` pseudo-counts each side."""
    def method(task: Task, n, seed: int, world_only: bool = False):
        rows = sample(task.train, n, seed)
        numbers = {}
        for slot, (head, body) in task.slots.items():
            match = [r for r in rows if all(r[x] == v for x, v in body)]
            numbers[slot] = f"counts({sum(r[head] for r in match)}, {max(len(match), 1)}, train)" if match else "0.5"
        old, pedigree.COUNT_PRIOR = pedigree.COUNT_PRIOR, prior
        try:
            world = World.from_text(task.world(numbers))
            return world if world_only else _ask(world, task)
        finally:
            pedigree.COUNT_PRIOR = old
    return method


def ranged(base, strength: float | None = None):
    """The base method's world, answered with the 80% range its numbers' pedigrees give."""
    def method(task: Task, n, seed: int) -> dict[str, Answer]:
        old = pedigree.GUESS_STRENGTH
        if strength is not None:
            pedigree.GUESS_STRENGTH = strength
        try:
            world = base(task, n, seed, world_only=True)
            out = {}
            for q in task.questions:
                try:
                    sp = spread(world, q, draws=1000, seed=seed)
                    out[q] = Answer(sp.point, sp.lo, sp.hi)
                except InconsistentEvidence:
                    out[q] = Answer(0.5, 0.5, 0.5, undefined=True)
                except NoSpread:
                    p = world.ask(q).p
                    out[q] = Answer(p, p, p, undefined=True)
            return out
        finally:
            pedigree.GUESS_STRENGTH = old
    return method


def _ask(world: World, task: Task) -> dict[str, Answer]:
    out = {}
    for q in task.questions:
        try:
            p = world.ask(q).p
            out[q] = Answer(p, p, p)
        except InconsistentEvidence:
            out[q] = Answer(0.5, 0.5, 0.5, undefined=True)
    return out


def sample(rows: tuple[Row, ...], n, seed: int) -> list[Row]:
    if n == "all":
        return list(rows)
    return random.Random(seed).sample(list(rows), n) if n else []


def banded(base, k: float):
    """A fixed-width range: the base method's point, ± k in log-odds."""
    def method(task: Task, n, seed: int) -> dict[str, Answer]:
        out = base(task, n, seed)
        return {q: Answer(a.p, _expit(_logit(a.p) - k), _expit(_logit(a.p) + k), a.undefined) for q, a in out.items()}
    return method


BASE = {"guess": guess, "learn": learned, "counts-laplace": counted(1.0), "counts-jeffreys": counted(0.5)}
RANGED = {"guess~s2": ranged(guess, 2), "guess~s4": ranged(guess, 4), "guess~s10": ranged(guess, 10),
          "counts-laplace~": ranged(counted(1.0)), "counts-jeffreys~": ranged(counted(0.5))}
BAND_GRID = [i / 20 for i in range(0, 61)]


def _logit(p: float) -> float:
    p = min(max(p, CLAMP), 1 - CLAMP)
    return math.log(p / (1 - p))


def _expit(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# ------------------------------------------------------------------ scoring

def parse_question(q: str) -> tuple[str, list[tuple[str, bool]]]:
    inner = q[2:-1]
    target, _, cond = inner.partition("|")
    lits = []
    for part in filter(None, (c.strip() for c in cond.split(","))):
        lits.append((part[4:], False) if part.startswith("not ") else (part, True))
    return target.strip(), lits


@dataclass
class Tally:
    log_loss: float = 0.0
    ref_loss: float = 0.0
    interval: float = 0.0
    covered: int = 0
    abs_err: float = 0.0
    undefined: int = 0
    n: int = 0

    def add(self, task: Task, q: str, a: Answer):
        target, lits = parse_question(q)
        match = lambda r: all(r[x] == v for x, v in lits)  # noqa: E731
        held = [r[target] for r in task.held_out if match(r)]
        base_rate = sum(r[target] for r in task.train) / len(task.train)
        f = sum(held) / len(held)
        self.log_loss += _bits(a.p, held)
        self.ref_loss += _bits(base_rate, held)
        self.interval += (a.hi - a.lo) + 10 * max(a.lo - f, 0) + 10 * max(f - a.hi, 0)
        self.covered += a.lo <= f <= a.hi
        self.abs_err += abs(a.p - f)
        self.undefined += a.undefined
        self.n += 1

    def row(self) -> dict:
        return {"log_loss": self.log_loss / self.n, "skill": 1 - self.log_loss / self.ref_loss,
                "IS80": self.interval / self.n, "cover": self.covered / self.n, "abs_err": self.abs_err / self.n,
                "undefined": self.undefined, "answers": self.n}


def _bits(p: float, outcomes: list[bool]) -> float:
    p = min(max(p, CLAMP), 1 - CLAMP)
    return -sum(math.log2(p if o else 1 - p) for o in outcomes) / len(outcomes)


def score(method, split: str, n, seed: int = 0) -> Tally:
    t = Tally()
    for i, task in enumerate(tasks(split)):
        for q, a in method(task, n, seed * 1000 + i).items():
            t.add(task, q, a)
    return t


def fit_band(base, n, seed: int) -> float:
    """The band half-width, in log-odds, that minimises IS80 on dev."""
    answers = [(task, base(task, n, seed * 1000 + i)) for i, task in enumerate(tasks("dev"))]

    def is80(k):
        t = Tally()
        for task, out in answers:
            for q, a in out.items():
                t.add(task, q, Answer(a.p, _expit(_logit(a.p) - k), _expit(_logit(a.p) + k), a.undefined))
        return t.interval / t.n

    return min(BAND_GRID, key=is80)


def methods(name: str | None, n, seed: int):
    for base_name, base in BASE.items():
        if base_name != "guess" and n == 0:
            continue
        if base_name == "guess" and n not in (0,):
            continue
        if name in (None, base_name):
            yield base_name, base
        if name in (None, base_name + "+band"):
            k = fit_band(base, n, seed)
            yield f"{base_name}+band(±{k:.2f})", banded(base, k)
    for ranged_name, method in RANGED.items():
        if (n == 0) != ranged_name.startswith("guess"):
            continue
        if name in (None, ranged_name):
            yield ranged_name, method


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", help="guess, learn, counts-laplace, counts-jeffreys, or any of them +band (default: all)")
    ap.add_argument("--split", default="dev", choices=["dev", "val", "test"])
    ap.add_argument("--budget", default=None, help="training days: 0, 20, 200 or all (default: every budget)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    budgets = BUDGETS if args.budget is None else [args.budget if args.budget == "all" else int(args.budget)]
    t0 = time.perf_counter()
    rows = []
    for n in budgets:
        for name, method in methods(args.method, n, args.seed):
            rows.append({"method": name, "budget": n, **score(method, args.split, n, args.seed).row()})
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        print(f"split {args.split} · held-out years {SPLITS['held_out_years']} · seed {args.seed}")
        print(f"{'method':<22}{'days':>6}{'log loss':>10}{'skill':>8}{'IS80':>8}{'cover':>7}{'abs err':>9}{'undef':>7}")
        for r in rows:
            print(f"{r['method']:<22}{str(r['budget']):>6}{r['log_loss']:>10.4f}{r['skill']:>+8.3f}{r['IS80']:>8.3f}"
                  f"{r['cover']:>7.2f}{r['abs_err']:>9.4f}{r['undefined']:>7}")
    print(f"{time.perf_counter() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
