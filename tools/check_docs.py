"""Rerun every example in docs/LANGUAGE.md and diff it against the output the doc shows.

A ```python block that imports World is followed by a ``` block with its
expected stdout. A ``` block that starts with `$ lm ...` holds a command and
its expected output. Exit status is the number of mismatches.

    python3 tools/check_docs.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "LANGUAGE.md"
SMALL_FERMI = "trips = 2 to 5\ncost = 3 to 8\ntotal = trips * cost\nP(total > 30)\n"


def main() -> int:
    doc = DOC.read_text()
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "bin").mkdir()
        lm = tmp / "bin" / "lm"
        lm.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m logicalmachine "$@"\n')
        lm.chmod(0o755)
        (tmp / "small.fermi").write_text(SMALL_FERMI)
        env = dict(os.environ, PYTHONPATH=str(ROOT), PATH=f"{tmp / 'bin'}:{os.environ['PATH']}")

        blocks = re.findall(r"```(\w*)\n(.*?)```", doc, re.S)
        for i, (lang, body) in enumerate(blocks):
            if lang == "python" and "from logicalmachine import World\n\n" in body:
                want = blocks[i + 1][1]
                got = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, env=env).stdout
                bad += report(body.splitlines()[3], want, got)
            elif lang == "" and body.startswith("$ "):
                cmd, _, want = body.partition("\n")
                cmd = cmd[2:]
                cwd = tmp if "small.fermi" in cmd else ROOT
                got = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd, env=env).stdout
                bad += report(cmd, want.rstrip("\n"), got.rstrip("\n"))
    print(f"{bad} mismatches")
    return bad


def report(label: str, want: str, got: str) -> int:
    ok = want == got
    print(("OK   " if ok else "DIFF ") + label[:72])
    if not ok:
        print("--- want\n" + want + "\n--- got\n" + got)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
