"""Find menu questions whose observe form cannot be answered, and exclude them.

make_menu.py checked each gold question but not the observe form of `do`
questions, so observing an impossible event slipped through. Writes
bench/excluded.json, which score.py skips, with the reason for each id.

    python3 bench/validate.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_menu  # noqa: E402
from logicalmachine import World  # noqa: E402

excluded = {}
for name, path in make_menu.worlds().items():
    w = World.load(path)
    w.exact_time_budget = w.sample_time_budget = 2.0
    for q in json.loads((HERE / "menus" / f"{name}.json").read_text()):
        form = q.get("observe_form")
        if form and not make_menu.runs(w, form):
            excluded[q["id"]] = f"observe form {form} has no answer between 0 and 1"
(HERE / "excluded.json").write_text(json.dumps(excluded, indent=1, sort_keys=True))
print(f"{len(excluded)} excluded")
for k, v in excluded.items():
    print(f"  {k}: {v}")
