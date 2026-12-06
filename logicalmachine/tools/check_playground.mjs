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
bad
`);
console.log(`${failures} failures`);
process.exit(failures);
