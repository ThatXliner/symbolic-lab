"""Score English readers on the paraphrase benchmark.

    python3 bench/score.py                      # every candidate, every split
    python3 bench/score.py --reader baseline    # one candidate
    python3 bench/score.py --split test         # touch the test split (rarely)

Each row's gold is a set of readings: one, or two when the sentence is
genuinely ambiguous between observing and acting. A reader returns a set too.

    exact match                          +1    correct
    no reading                            0    abstain
    one of two ambiguous readings       +0.5   half
    anything else                        -1    wrong

The score is the mean of those points. Wrong readings are also reported as
their own rate, because a confident wrong answer is the worst outcome.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "logicalmachine"))
sys.path.insert(0, str(ROOT / "reader"))

from logicalmachine import World  # noqa: E402
from logicalmachine.question import parse_question  # noqa: E402
from logicalmachine.terms import fmt, variant_key  # noqa: E402
from logicalmachine.worldinfo import world_info  # noqa: E402
from reader import Context, WorldInfo  # noqa: E402

READERS = {
    "baseline": "bench.baseline",
    "rewrite": "bench.rewrite",
    "frame": "reader.frame",
    "nearest": "reader.nearest",
    "claude-ref": "bench.ref_claude",
    "embed-ref": "bench.ref_embed",
    "frame+nearest": "bench.ensemble",
    "frame+legacy": "bench.frame_legacy",
    "shipped": "bench.shipped",
}
DESCRIBE_RE = re.compile(r"^\s*describe\s*\(.*?\)\s*\.\s*(%.*)?$", re.M)


def canonical(notation: str):
    q = parse_question(notation)
    return (
        q.kind,
        variant_key(q.target),
        frozenset((fmt(g), v) for g, v in q.evidence),
        frozenset((fmt(g), v) for g, v in q.do.items()),
        None if q.cf is None else frozenset((fmt(g), v) for g, v in q.cf.items()),
    )


@dataclass
class Row:
    world: str
    writer: str
    utterance: str
    gold: frozenset
    gold_text: list[str]
    kind: str
    tags: list[str]
    ambiguous: bool


def load_rows() -> list[Row]:
    menus = {}
    for p in (HERE / "menus").glob("*.json"):
        for q in json.loads(p.read_text()):
            menus[q["id"]] = q
    excluded = json.loads((HERE / "excluded.json").read_text()) if (HERE / "excluded.json").exists() else {}
    rows = []
    for writer_dir in sorted((HERE / "data").iterdir()):
        if not writer_dir.is_dir():
            continue
        for f in sorted(writer_dir.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if "gold" in r:
                    texts = r["gold"]
                    rows.append(Row(f.stem, writer_dir.name, r["utterance"],
                                    frozenset(canonical(t) for t in texts), texts,
                                    "unreadable" if not texts else parse_question(texts[0]).kind,
                                    r.get("tags", []), len(texts) > 1))
                    continue
                if r["id"] in excluded:
                    continue
                q = menus[r["id"]]
                reading = r.get("reading", "gold")
                texts = {"gold": [q["gold"]], "observe": [q.get("observe_form", q["gold"])],
                         "both": [q["gold"], q.get("observe_form", q["gold"])]}[reading]
                rows.append(Row(q["world"], writer_dir.name, r["utterance"],
                                frozenset(canonical(t) for t in texts), texts, q["kind"],
                                r.get("tags", []), len(set(texts)) > 1))
    return rows


_CONTEXTS: dict = {}


def context(world: str, describe: bool) -> Context:
    key = (world, describe)
    if key not in _CONTEXTS:
        path = ROOT / json.loads((HERE / "worlds.json").read_text())[world]
        text = path.read_text()
        if not describe:
            text = DESCRIBE_RE.sub("", text)
        w = World.from_text(text)
        w.exact_time_budget = w.sample_time_budget = 2.0
        _CONTEXTS[key] = Context(WorldInfo.from_dict(world_info(w, describe=describe)), w)
    return _CONTEXTS[key]


def judge(row: Row, readings: list[str]) -> str:
    try:
        got = frozenset(canonical(r) for r in readings)
    except Exception:
        return "wrong"
    if not row.gold:
        return "correct" if not got else "wrong"
    if not got:
        return "abstain"
    if got == row.gold:
        return "correct"
    if row.ambiguous and len(got) == 1 and got <= row.gold:
        return "half"
    return "wrong"


POINTS = {"correct": 1.0, "half": 0.5, "abstain": 0.0, "wrong": -1.0}


@dataclass
class Tally:
    counts: dict = field(default_factory=lambda: defaultdict(int))

    def add(self, outcome: str):
        self.counts[outcome] += 1

    @property
    def n(self) -> int:
        return sum(self.counts.values())

    def score(self) -> float:
        return sum(POINTS[k] * v for k, v in self.counts.items()) / max(self.n, 1)

    def rate(self, k: str) -> float:
        return self.counts[k] / max(self.n, 1)

    def line(self) -> str:
        return (f"score {self.score():+.3f}  correct {self.rate('correct'):.1%}  half {self.rate('half'):.1%}  "
                f"abstain {self.rate('abstain'):.1%}  wrong {self.rate('wrong'):.1%}  (n={self.n})")


def splits() -> dict:
    s = json.loads((HERE / "splits.json").read_text())
    hold = set(s["holdout_writers"])
    val = set(s.get("val_worlds", []))
    return {
        "legacy": lambda r: r.world in s.get("legacy_worlds", []),
        "dev": lambda r: r.world in s["dev_worlds"] and r.world not in val and r.writer not in hold,
        "val-worlds": lambda r: r.world in val and r.writer not in hold,
        "holdout-writer": lambda r: r.world in s["dev_worlds"] and r.writer in hold,
        "test": lambda r: r.world in s["test_worlds"],
    }


def evaluate(reader_name: str, split: str, describe: bool, rows: list[Row], misses: list | None = None) -> dict:
    module = importlib.import_module(READERS[reader_name])
    keep = splits()[split]
    total, by_kind, by_tag = Tally(), defaultdict(Tally), defaultdict(Tally)
    t0 = time.perf_counter()
    for row in rows:
        if not keep(row):
            continue
        try:
            out = module.read(row.utterance, context(row.world, describe)).readings
        except Exception:
            out = []
        outcome = judge(row, out)
        total.add(outcome)
        by_kind["ambiguous" if row.ambiguous else row.kind].add(outcome)
        for t in row.tags:
            by_tag[t].add(outcome)
        if misses is not None and outcome in ("wrong", "abstain"):
            misses.append((outcome, row.world, row.utterance, row.gold_text, out))
    ms = (time.perf_counter() - t0) * 1000 / max(total.n, 1)
    return {"total": total, "kind": by_kind, "tag": by_tag, "ms": ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", action="append")
    ap.add_argument("--split", action="append")
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--misses", type=int, default=0, help="print this many misses")
    args = ap.parse_args()
    rows = load_rows()
    readers = args.reader or list(READERS)
    for name in readers:
        for split in args.split or ["dev", "val-worlds", "holdout-writer"]:
            for describe in ([True, False] if split != "test" else [False, True]):
                misses: list = []
                res = evaluate(name, split, describe, rows, misses)
                label = f"{name:10} {split:15} {'describe' if describe else 'no-describe':11}"
                print(f"{label} {res['total'].line()}  {res['ms']:.1f} ms/q")
                if args.details:
                    for k, t in sorted(res["kind"].items()):
                        print(f"    {k:13} {t.line()}")
                for m in misses[:args.misses]:
                    print(f"    {m[0]:7} [{m[1]}] {m[2]!r} gold {m[3]} got {m[4]}")


if __name__ == "__main__":
    main()
