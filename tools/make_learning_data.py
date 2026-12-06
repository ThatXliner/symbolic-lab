import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from logicalmachine import World
from logicalmachine.sampler import WorldRun
from logicalmachine.terms import atom

N = 2000


def main():
    w = World.load(ROOT / "examples/learning/truth.lm")
    rng = random.Random(7)
    grounder = w._grounder({})
    blocks = []
    for _ in range(N):
        run = WorldRun(grounder, {}, rng)
        lines = []
        for symptom in ("fever", "cough", "fatigue"):
            lines.append(f"{symptom}." if run.holds(atom(symptom)) else f"not {symptom}.")
        blocks.append("\n".join(lines))
    out = ROOT / "examples/learning/patients.txt"
    out.write_text("% one patient per block; flu is never observed\n" + "\n---\n".join(blocks) + "\n")
    print(f"wrote {out.relative_to(ROOT)} ({N} patients)")


if __name__ == "__main__":
    main()
