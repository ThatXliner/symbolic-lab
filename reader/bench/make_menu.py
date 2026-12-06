"""Draw the questions each benchmark world can answer, and check that each one runs.

Writes bench/menus/<world>.json: a list of gold questions in logicalmachine's
notation, with their kind. Paraphrase writers then turn each into English.

    python3 bench/make_menu.py
"""

from __future__ import annotations

import json
import random
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "logicalmachine"))

from logicalmachine import World  # noqa: E402
from logicalmachine.question import parse_question  # noqa: E402
from logicalmachine.world import bundled_worlds  # noqa: E402
from logicalmachine.worldinfo import world_info  # noqa: E402

MIX = {"prob": 5, "observe": 6, "do": 5, "cf": 3, "distribution": 3, "why": 2}


def worlds() -> dict[str, Path]:
    out = {p.stem: p for p in bundled_worlds()}
    out["sourdough"] = ROOT / "logicalmachine" / "examples" / "drafted" / "sourdough.lm"
    for p in sorted((HERE / "worlds").glob("*.lm")):
        out[p.stem] = p
    return out


def runs(world: World, notation: str, seconds: float = 4.0) -> bool:
    box: dict = {}

    def go():
        try:
            ans = world.ask(parse_question(notation))
            box["ok"] = ans.estimate is None or 0.0 < ans.estimate.p < 1.0
        except Exception:
            box["ok"] = False

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(seconds)
    return box.get("ok", False)


def menu(name: str, path: Path, seed: int = 0) -> list[dict]:
    w = World.load(path)
    w.exact_time_budget = w.sample_time_budget = 2.0
    info = world_info(w)
    atoms = info["atoms"]
    unary = {}
    for p in info["predicates"]:
        if p["probabilistic"] and p["arity"] == 1 and len(info["domains"].get(f"{p['name']}/1/0", [])) >= 2:
            unary[p["name"]] = p
    rng = random.Random(f"{seed}-{name}")
    out, seen = [], set()

    def add(kind: str, notation: str, **extra):
        if notation in seen or not runs(w, notation):
            return False
        seen.add(notation)
        out.append({"id": f"{name}-{len(out):02d}", "world": name, "kind": kind, "gold": notation, **extra})
        return True

    def lit(a: str) -> str:
        return a if rng.random() < 0.8 else f"not {a}"

    for kind, n in MIX.items():
        made, tries = 0, 0
        while made < n and tries < 60:
            tries += 1
            a, b = rng.sample(atoms, 2) if len(atoms) >= 2 else (atoms[0], atoms[0])
            if kind == "prob":
                ok = add(kind, f"P({a})")
            elif kind == "observe":
                ok = add(kind, f"P({a} | {lit(b)})")
            elif kind == "do":
                x = lit(b)
                ok = add(kind, f"P({a} | do({x}))", observe_form=f"P({a} | {x})")
            elif kind == "cf":
                ok = add(kind, f"P({a} @ not {b} | {a}, {b})")
            elif kind == "distribution" and unary:
                pred = rng.choice(sorted(unary))
                cond = rng.choice([x for x in atoms if not x.startswith(pred + "(")] or atoms)
                ok = add(kind, f"P({pred}(X) | {lit(cond)})")
            elif kind == "why":
                ok = add(kind, f"why P({a} | {lit(b)})")
            else:
                ok = False
            made += bool(ok)
    return out


def main():
    (HERE / "menus").mkdir(exist_ok=True)
    total = 0
    for name, path in worlds().items():
        rows = menu(name, path)
        (HERE / "menus" / f"{name}.json").write_text(json.dumps(rows, indent=1))
        total += len(rows)
        print(f"{name:12} {len(rows):3} questions")
    print(f"{total} questions")


if __name__ == "__main__":
    main()
