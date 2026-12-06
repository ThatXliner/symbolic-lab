"""Reference only, never shipped: a small local embedding model as a reader.

It sees what the rule readers see without describe facts. It ranks the
world's atoms by embedding similarity to the question, builds every question
of the benchmark's kinds from the top few, renders each as plain English, and
returns the rendering closest to the input. Model: BAAI/bge-small-en-v1.5
(33M parameters) through fastembed, run from a scratch environment:

    <venv with fastembed>/bin/python bench/ref_embed.py --split test

Answers are cached in bench/reference/embed.jsonl so score.py can score them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "logicalmachine"))

from bench import score  # noqa: E402
from reader import Context, Reading  # noqa: E402
from reader.lexical import atom_words  # noqa: E402

CACHE = HERE / "reference" / "embed.jsonl"
TOP_ATOMS = 6


def candidates(info, top: list[str]) -> list[tuple[str, str]]:
    say = {a: " ".join(atom_words(a)) for a in top}
    out = [(f"P({a})", f"probability of {say[a]}") for a in top]
    for a in top:
        for b in top:
            if a == b:
                continue
            out += [
                (f"P({a} | {b})", f"probability of {say[a]} given {say[b]}"),
                (f"P({a} | not {b})", f"probability of {say[a]} given not {say[b]}"),
                (f"P({a} | do({b}))", f"probability of {say[a]} if we make {say[b]} happen"),
                (f"P({a} | do(not {b}))", f"probability of {say[a]} if we prevent {say[b]}"),
                (f"P({a} @ not {b} | {a}, {b})", f"{say[a]} and {say[b]} happened; would {say[a]} have happened without {say[b]}"),
                (f"why P({a} | {b})", f"why would {say[a]} happen given {say[b]}"),
            ]
    for p in info.predicates:
        if p["probabilistic"] and p["arity"] == 1 and len(info.domains.get(f"{p['name']}/1/0", [])) >= 2:
            name = " ".join(atom_words(p["name"]))
            for b in top:
                if not b.startswith(p["name"] + "("):
                    out.append((f"P({p['name']}(X) | {b})", f"which {name} given {say[b]}"))
    return out


def main():
    import numpy as np
    from fastembed import TextEmbedding

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    memo: dict[str, np.ndarray] = {}

    def embed(texts):
        new = [t for t in dict.fromkeys(texts) if t not in memo]
        for t, v in zip(new, model.embed(new)):
            memo[t] = v / np.linalg.norm(v)
        return np.array([memo[t] for t in texts])

    keep = score.splits()[args.split]
    rows = [r for r in score.load_rows() if keep(r)]
    CACHE.parent.mkdir(exist_ok=True)
    done = set()
    with CACHE.open("w") as f:
        for i, row in enumerate(rows):
            if (row.world, row.utterance) in done:
                continue
            done.add((row.world, row.utterance))
            info = score.context(row.world, False).info
            atoms = list(info.atoms)
            q = embed([row.utterance])[0]
            sims = embed([" ".join(atom_words(a)) for a in atoms]) @ q
            top = [atoms[j] for j in np.argsort(-sims)[:TOP_ATOMS]]
            cands = candidates(info, top)
            best = int(np.argmax(embed([c[1] for c in cands]) @ q))
            f.write(json.dumps({"world": row.world, "utterance": row.utterance, "readings": [cands[best][0]]}) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(rows)}", flush=True)


_CACHE: dict | None = None


def read(text: str, ctx: Context) -> Reading:
    global _CACHE
    if _CACHE is None:
        _CACHE = {}
        if CACHE.exists():
            for line in CACHE.read_text().splitlines():
                r = json.loads(line)
                _CACHE[(r["world"], r["utterance"])] = r["readings"]
    for (world, utterance), readings in _CACHE.items():
        if utterance == text and score.context(world, False).info.atoms == ctx.info.atoms:
            return Reading(readings)
    return Reading()


if __name__ == "__main__":
    main()
