"""Reference only, never shipped: how well does a Claude translator read the benchmark?

It sees what the rule readers see in the no-describe condition (predicates,
domains, askable atoms) plus the reading rules, and answers batches of
utterances through the `claude` command line. Answers are cached in
bench/reference/claude.jsonl so the scorer can treat it as a reader.

    python3 bench/ref_claude.py --split test
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "logicalmachine"))

from bench import score  # noqa: E402
from reader import Context, Reading  # noqa: E402

CACHE = HERE / "reference" / "claude.jsonl"
RULES = (HERE / "WRITERS.md").read_text().split("## Reading rules (these define the answer key)")[1].split("## Style")[0]
NOTATION = (HERE / "WRITERS.md").read_text().split("## The notation")[1].split("## What to write")[0]
SYSTEM = f"""You translate English questions about a probabilistic world model into a formal notation.
Output only JSON lines, one per input line: {{"i": <number>, "readings": [<notation>, ...]}}.
Use one reading normally, two when the sentence is genuinely ambiguous between observing and acting
(the observe form first), and an empty list when the question cannot be expressed with this world's atoms.

The notation:{NOTATION}
Reading rules:{RULES}"""


def prompt(info, utterances: list[str]) -> str:
    world = {"predicates": [p for p in info.predicates if p["probabilistic"]], "domains": info.domains,
             "atoms": list(info.atoms)}
    lines = "\n".join(f"{i}: {u}" for i, u in enumerate(utterances))
    return f"World:\n{json.dumps(world)}\n\nQuestions:\n{lines}"


def ask(info, utterances: list[str]) -> dict[str, list[str]]:
    run = subprocess.run(
        ["claude", "-p", "--model", "opus", "--tools", "", "--no-session-persistence",
         "--setting-sources", "", "--system-prompt", SYSTEM],
        input=prompt(info, utterances), capture_output=True, text=True, timeout=1800,
    )
    out = {}
    for line in run.stdout.splitlines():
        m = re.search(r"\{.*\}", line)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
            out[utterances[int(obj["i"])]] = [str(r) for r in obj.get("readings", [])]
        except (ValueError, KeyError, IndexError):
            continue
    return out


def cached() -> dict:
    if not CACHE.exists():
        return {}
    out = {}
    for line in CACHE.read_text().splitlines():
        r = json.loads(line)
        out[(r["world"], r["utterance"])] = r["readings"]
    return out


_CACHE: dict | None = None


def read(text: str, ctx: Context) -> Reading:
    global _CACHE
    if _CACHE is None:
        _CACHE = cached()
    for (world, utterance), readings in _CACHE.items():
        if utterance == text and score.context(world, False).info.atoms == ctx.info.atoms:
            return Reading(readings)
    return Reading()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=60)
    args = ap.parse_args()
    keep = score.splits()[args.split]
    have = cached()
    todo: dict[str, list[str]] = {}
    for row in score.load_rows():
        if keep(row) and (row.world, row.utterance) not in have:
            todo.setdefault(row.world, [])
            if row.utterance not in todo[row.world]:
                todo[row.world].append(row.utterance)
    jobs = [(w, us[i:i + args.batch]) for w, us in todo.items() for i in range(0, len(us), args.batch)]
    print(f"{sum(len(b) for _, b in jobs)} utterances in {len(jobs)} calls")
    CACHE.parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for (world, batch), result in zip(jobs, pool.map(lambda j: ask(score.context(j[0], False).info, j[1]), jobs)):
            with CACHE.open("a") as f:
                for u in batch:
                    f.write(json.dumps({"world": world, "utterance": u, "readings": result.get(u, [])}) + "\n")
            print(f"  {world}: {sum(u in result for u in batch)}/{len(batch)} answered")


if __name__ == "__main__":
    main()
