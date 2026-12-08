// Load the engine bundled inside docs/playground.html into Pyodide under Node and
// answer every bundled world's example questions. Exit status is the number of failures.
//
//   npm install --prefix /tmp/pyo pyodide@0.26.4
//   NODE_PATH=/tmp/pyo/node_modules node tools/check_playground.mjs
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, "..", "..", "docs", "playground.html"), "utf8");
const match = html.match(/const BUNDLE = (\{.*?\});\n/s);
if (!match) throw new Error("no BUNDLE in docs/playground.html");
const bundle = JSON.parse(match[1].replaceAll("<\\/", "</"));

const require = createRequire(join(process.env.NODE_PATH ?? here, "x"));
const { loadPyodide } = require("pyodide");
const py = await loadPyodide();
for (const [path, text] of Object.entries(bundle)) {
  py.FS.mkdirTree(dirname(`/lm/${path}`));
  py.FS.writeFile(`/lm/${path}`, text);
}
py.FS.writeFile("/lm/reader/data/wordnet.json.gz", readFileSync(join(here, "..", "..", "docs", "reader-wordnet.json.gz")));
const failures = py.runPython(`
import sys
sys.path.insert(0, "/lm")
from logicalmachine.world import World, bundled_worlds
from logicalmachine.cli import read_header
bad = 0
for path in bundled_worlds():
    w = World.load(path)
    for q in read_header(path)["try"]:
        try:
            w.ask(q)
            print("OK  ", path.stem, q)
        except Exception as e:
            bad += 1
            print("FAIL", path.stem, q, type(e).__name__, e)
import random
from logicalmachine.dists import beta_quantile, fit_between, lognormal_from_interval, lognormal_sf
a, b = fit_between(0.3, 0.6)
mu, sigma = lognormal_from_interval(5, 40)
for name, ok in (("dists between", abs(beta_quantile(0.95, a, b) - 0.6) < 1e-6),
                 ("dists lognormal", abs(lognormal_sf(10, mu, sigma) - 0.7083) < 5e-5)):
    print("OK  " if ok else "FAIL", name)
    bad += not ok
from logicalmachine import nl
english = {
    "commute": ("will I be late if it rains?", ["P(late | rain)"]),
    "sprinkler": ("is the grass wet if we prevent the rain", ["P(wet_grass | do(not rain))"]),
    "commute ": ("will i be late if I take the car", ["P(late | take(car))", "P(late | do(take(car)))"]),
}
for name, (text, want) in english.items():
    tr = nl.translate(text, World.load(name.strip()))
    got = [tr.question.notation()] + ([tr.as_action.notation()] if tr.as_action else []) if tr and tr.question else []
    if got == want:
        print("OK  ", "english", text)
    else:
        bad += 1
        print("FAIL", "english", text, got)
bad
`);
console.log(`${failures} failures`);
process.exit(failures);
