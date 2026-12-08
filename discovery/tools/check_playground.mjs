// Load the package bundled inside docs/discovery.html into Pyodide under Node, with
// SymPy, and run every example table and every repair preset. Exit status is the
// number of failures.
//
//   npm install --prefix /tmp/pyo pyodide@0.26.4
//   NODE_PATH=/tmp/pyo/node_modules node tools/check_playground.mjs
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, "..", "..", "docs", "discovery.html"), "utf8");
const grab = (name) => JSON.parse(html.match(new RegExp(`const ${name} = (\\{.*?\\});\\n`, "s"))[1].replaceAll("<\\/", "</"));
const setup = grab("SETUP");
const bundle = grab("BUNDLE");

const require = createRequire(join(process.env.NODE_PATH ?? here, "x"));
const { loadPyodide } = require("pyodide");
const py = await loadPyodide();
await py.loadPackage("sympy");
for (const [path, text] of Object.entries(bundle)) {
  py.FS.mkdirTree(dirname(`/app/${path}`));
  py.FS.writeFile(`/app/${path}`, text);
}
py.runPython("import sys, json; sys.path.insert(0, '/app'); from discovery import playground");
const call = (fn, args) => {
  py.globals.set("ARGS", JSON.stringify(args));
  return py.runPython(`playground.${fn}(**json.loads(ARGS))`);
};

const laws = setup.laws.map((l) => l.name);
const confirmed = Object.fromEntries(setup.laws.map((l) => [l.name, l.confirmed]));
const allStatic = Object.fromEntries(laws.map((n) => [n, "static"]));
const noCapacitor = setup.observations.filter((o) => !o.startsWith("charge density"));
const checks = [
  ...setup.examples.map((ex) => [ex.key, () => call("find_in_tables", { text: ex.text, max_size: 6, max_z: 3 }),
    { planets: "1. a**3/T**2", orbits: "K(Sun) / K(Jupiter) = 1047", modern: "No formula up to size 6",
      pendulum: "1. T**2/L", boyle: "1. P*V" }[ex.key]]),
  ["maxwell", () => call("repair_theory", { laws, confirmed, observed: setup.observations }), "survivor: add ε0·μ0·∂t E"],
  ["no capacitor", () => call("repair_theory", { laws, confirmed, observed: noCapacitor }), "No conflict"],
  ["blind", () => call("repair_theory", { laws, confirmed: allStatic, observed: setup.observations, use_units: false }),
    "104 candidates"],
  ["bad table", () => { try { call("find_in_tables", { text: "x,y\n1,2" }); return ""; } catch (e) { return String(e); } },
    "needs a `# units:` line"],
];
let bad = 0;
for (const [name, run, want] of checks) {
  const t0 = performance.now();
  const out = run();
  const ok = out.includes(want);
  if (!ok) bad++;
  console.log(ok ? "OK  " : "FAIL", name, `${((performance.now() - t0) / 1000).toFixed(1)} s`, ok ? "" : `\n${out}`);
}
console.log(`${bad} failures`);
process.exit(bad);
