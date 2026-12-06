"""Turn logicalmachine's old English tests into a benchmark split.

Runs tests/test_nl.py with its two assertion helpers recording instead of
asserting, then writes each world to bench/worlds/legacy_<name>.lm and each
case to bench/data/legacy/<world>.jsonl. A `reads` case keeps its expected
notation as gold; an `unreadable` case has no gold, so only abstaining scores.

    python3 bench/import_legacy.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "logicalmachine"))
sys.path.insert(0, str(ROOT / "logicalmachine" / "tests"))

import test_nl  # noqa: E402

cases: list[tuple[str, str, list[str]]] = []


def reads(self, text, notation):
    cases.append((self.world_text, text, [notation]))


def unreadable(self, text, *fragments):
    cases.append((self.world_text, text, []))


test_nl.Case.reads = reads
test_nl.Case.unreadable = unreadable
unittest.TextTestRunner(stream=open("/dev/null", "w")).run(unittest.defaultTestLoader.loadTestsFromModule(test_nl))

names = {text: name.lower() for name, text in vars(test_nl).items() if isinstance(text, str) and name.isupper()}
worlds = json.loads((HERE / "worlds.json").read_text())
splits = json.loads((HERE / "splits.json").read_text())
out_dir = HERE / "data" / "legacy"
out_dir.mkdir(parents=True, exist_ok=True)
for f in out_dir.glob("*.jsonl"):
    f.unlink()
legacy = []
for text, utterance, gold in cases:
    world = f"legacy_{names.get(text, 'world')}" if text else "legacy_bundled"
    if not text:
        continue
    path = HERE / "worlds" / f"{world}.lm"
    path.write_text(text.strip() + "\n")
    worlds[world] = str(path.relative_to(ROOT))
    if world not in legacy:
        legacy.append(world)
    with (out_dir / f"{world}.jsonl").open("a") as f:
        f.write(json.dumps({"utterance": utterance, "gold": gold, "tags": ["legacy"]}) + "\n")
splits["legacy_worlds"] = legacy
(HERE / "worlds.json").write_text(json.dumps(worlds, indent=1))
(HERE / "splits.json").write_text(json.dumps(splits, indent=1))
print(f"{sum(1 for c in cases if c[0])} cases across {len(legacy)} worlds")
