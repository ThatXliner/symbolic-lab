"""Build docs/discovery.html: the discovery engine running in the browser.

    .venv/bin/python tools/build_playground.py

Pyodide runs the package in a web worker, with SymPy from the Pyodide CDN.
The 1860 laws and the observation kinds are computed here, at build time, so
the page can draw its controls before Python has loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "discovery"
OUT = ROOT.parent / "docs" / "discovery.html"
# The full distribution: the npm copy has only the core packages, and no SymPy.
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/"
sys.path.insert(0, str(ROOT))

from discovery import playground  # noqa: E402

DATA = PKG / "data"
EXAMPLES = [
    ("planets", "Kepler: the six planets known before 1781",
     "Distance a, period T, and two decoy columns, eccentricity and inclination. Nothing tells the search which columns matter.",
     ["planets"]),
    ("orbits", "Planets and Jupiter's moons together",
     "Two tables pooled with a line of ---. No single constant fits both, so the program posits a property of the body being orbited.",
     ["planets", "galilean_moons"]),
    ("modern", "The planets at modern precision",
     "Kepler's law is only approximate. At 4-figure precision it fails; raise the tolerance to 30 to see which row breaks it.",
     ["planets_modern"]),
    ("pendulum", "A pendulum, with the bob's mass as a decoy",
     "Synthetic. Galileo's question: does a heavier bob swing slower?",
     ["pendulum"]),
    ("boyle", "Boyle's law: squeezing a sealed sample of air",
     "Synthetic, with the minute of each reading as a decoy.",
     ["boyle"]),
]


def bundle() -> dict[str, str]:
    files = {}
    for p in sorted(PKG.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".csv") and "__pycache__" not in p.parts:
            files["discovery/" + str(p.relative_to(PKG))] = p.read_text()
    return files


def main():
    examples = [{"key": k, "title": t, "about": a, "text": "---\n".join((DATA / f"{n}.csv").read_text() for n in names)}
                for k, t, a, names in EXAMPLES]
    setup = {"examples": examples, "laws": playground.laws_1860(), "observations": playground.observation_kinds(),
             "units": list(__import__("discovery.data", fromlist=["UNITS"]).UNITS)}
    html = (TEMPLATE.replace("__PYODIDE__", PYODIDE)
            .replace("__SETUP__", json.dumps(setup, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__BUNDLE__", json.dumps(bundle()).replace("</", "<\\/")))
    OUT.write_text(html)
    print(f"wrote {OUT.relative_to(ROOT.parent)} ({len(html) / 1024:.0f} KB)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Discovery Playground</title>
<style>
:root {
  --bg: #f7f6f2; --panel: #ffffff; --ink: #1d1c1a; --muted: #6b6860; --line: #e3e0d8;
  --accent: #2f5bd3; --green: #1f7a4a; --red: #b3261e; --code-bg: #fbfaf7;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #121211; --panel: #1b1b19; --ink: #ecebe6; --muted: #9b988f; --line: #2c2b28;
    --accent: #8fb0ff; --green: #6fd19a; --red: #ff8a80; --code-bg: #161615;
  }
}
:root[data-theme="dark"] {
  --bg: #121211; --panel: #1b1b19; --ink: #ecebe6; --muted: #9b988f; --line: #2c2b28;
  --accent: #8fb0ff; --green: #6fd19a; --red: #ff8a80; --code-bg: #161615;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 15px; margin: 0 0 8px; }
.sub { color: var(--muted); margin: 0 0 18px; max-width: 52rem; }
.tabs { display: flex; gap: 4px; margin-bottom: 12px; }
.tab { background: transparent; color: var(--muted); border: 1px solid transparent; border-radius: 7px; padding: 6px 12px; font-weight: 600; cursor: pointer; font: inherit; }
.tab[aria-selected="true"] { color: var(--ink); background: var(--panel); border-color: var(--line); }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; }
@media (max-width: 860px) { .grid { grid-template-columns: minmax(0, 1fr); } }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px; min-width: 0; }
.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
label, .hint { font-size: 13px; color: var(--muted); }
select, input, button, textarea { font: inherit; color: var(--ink); }
select, input[type=number] { background: var(--code-bg); border: 1px solid var(--line); border-radius: 7px; padding: 6px 8px; }
select { max-width: 100%; }
input[type=number] { width: 4.5em; }
button.run { background: var(--accent); color: #fff; border: 0; border-radius: 7px; padding: 8px 16px; cursor: pointer; font-weight: 600; }
button.run:disabled { opacity: .5; cursor: default; }
button.preset { background: transparent; color: var(--accent); border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px; font-size: 13px; cursor: pointer; }
textarea { width: 100%; height: 380px; resize: vertical; margin-top: 10px; background: var(--code-bg); border: 1px solid var(--line); border-radius: 7px;
  padding: 10px; font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre; overflow: auto; }
pre { margin: 0; white-space: pre-wrap; word-break: break-word; font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; }
.out { min-height: 320px; background: var(--code-bg); border: 1px solid var(--line); border-radius: 7px; padding: 12px; margin-top: 10px; overflow-x: auto; }
.about { color: var(--muted); font-size: 13px; margin: 8px 0 0; }
.status { color: var(--muted); }
.err { color: var(--red); }
.laws { width: 100%; border-collapse: collapse; font-size: 13px; }
.laws td { padding: 7px 6px 7px 0; border-top: 1px solid var(--line); vertical-align: top; }
.laws code { font: 12px/1.45 ui-monospace, Menlo, monospace; display: block; white-space: pre-line; overflow-wrap: anywhere; }
.laws td:first-child { white-space: nowrap; }
.laws .src { color: var(--muted); font-size: 12px; }
.obs { display: grid; gap: 4px; margin: 6px 0 12px; font-size: 13px; }
.obs label, .laws label { color: var(--ink); font-size: 13px; }
section[hidden] { display: none; }
.foot { color: var(--muted); font-size: 13px; margin-top: 18px; }
a { color: var(--accent); }
</style>
</head>
<body>
<main>
  <h1>discovery</h1>
  <p class="sub">Classical theory discovery with no neural network and no language model: search over formulas and laws, dimensional analysis, minimum description length, and computer algebra. Everything runs in your browser.</p>
  <div class="tabs" role="tablist">
    <button class="tab" role="tab" id="tab-laws" aria-selected="true" aria-controls="laws">Laws from data</button>
    <button class="tab" role="tab" id="tab-repair" aria-selected="false" aria-controls="repair">Repair a theory</button>
  </div>

  <section id="laws" role="tabpanel" aria-labelledby="tab-laws">
    <div class="grid">
      <div class="panel">
        <div class="row"><label for="example">table</label><select id="example"></select></div>
        <p class="about" id="example-about"></p>
        <textarea id="table" spellcheck="false" wrap="off" aria-label="table of measurements"></textarea>
        <p class="hint">CSV with <code># units:</code> (known: <span id="unit-list"></span>), an optional <code># precision: a=0.5%</code> (otherwise half the last written digit), <code># label:</code>, and <code># group:</code>. Separate tables with a line of <code>---</code> to pool them.</p>
      </div>
      <div class="panel">
        <div class="row">
          <label for="max-size">largest formula</label>
          <select id="max-size"><option>3</option><option>4</option><option>5</option><option selected>6</option><option>7</option></select>
          <label for="max-z">tolerance, in measurement errors</label>
          <input type="number" id="max-z" value="3" min="0.5" max="100" step="0.5">
          <button class="run" id="run-laws" disabled>Search</button>
        </div>
        <div class="out"><pre id="out-laws"><span class="status">loading Python and SymPy in your browser (one time, about 15 MB)...</span></pre></div>
        <p class="hint">Every formula up to the chosen size is built from the columns with <code>* / + −</code>, square, cube, and square root. Adding unlike units is never tried. A law is a formula with the same value in every row, and the shortest description wins.</p>
      </div>
    </div>
  </section>

  <section id="repair" role="tabpanel" aria-labelledby="tab-repair" hidden>
    <div class="grid">
      <div class="panel">
        <h2>The theory, about 1860</h2>
        <p class="hint">A law confirmed only in the static case may gain a term that vanishes there. A law confirmed everywhere may not change.</p>
        <table class="laws" id="law-table"></table>
        <h2 style="margin-top:14px">What has been seen to change</h2>
        <div class="obs" id="obs"></div>
      </div>
      <div class="panel">
        <div class="row">
          <label><input type="checkbox" id="units" checked> use units</label>
          <label for="max-ops">operators per term</label>
          <select id="max-ops"><option>1</option><option selected>2</option><option value="3">3 (slow)</option></select>
          <button class="run" id="run-repair" disabled>Find conflicts and repair</button>
        </div>
        <div class="row" style="margin-top:10px">
          <span class="hint">try:</span>
          <button class="preset" data-preset="maxwell">as Maxwell had it</button>
          <button class="preset" data-preset="nocap">never watch a capacitor charge</button>
          <button class="preset" data-preset="blind">no units, every law open</button>
        </div>
        <div class="out"><pre id="out-repair"><span class="status">loading Python and SymPy in your browser...</span></pre></div>
      </div>
    </div>
  </section>
  <p class="foot">Source and write-up: <a href="https://github.com/ThatXliner/symbolic-lab/tree/main/discovery">symbolic-lab/discovery</a>. Also try the <a href="playground.html">logicalmachine playground</a>.</p>
</main>
<script>
const SETUP = __SETUP__;
const BUNDLE = __BUNDLE__;
const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const WORKER = `
importScripts("__PYODIDE__pyodide.js");
let ready = null;
onmessage = async (e) => {
  if (e.data.bundle) {
    ready = (async () => {
      const py = await loadPyodide({ indexURL: "__PYODIDE__" });
      await py.loadPackage("sympy");
      for (const [path, text] of Object.entries(e.data.bundle)) {
        py.FS.mkdirTree("/app/" + path.split("/").slice(0, -1).join("/"));
        py.FS.writeFile("/app/" + path, text);
      }
      py.runPython(\`
import sys, json
sys.path.insert(0, "/app")
from discovery import playground
def call(fn, args):
    try:
        return getattr(playground, fn)(**json.loads(args))
    except (ValueError, KeyError) as e:
        return "error: " + str(e)
\`);
      postMessage({ ready: true });
      return py;
    })().catch((err) => postMessage({ fatal: String(err) }));
    return;
  }
  const { id, fn, args } = e.data;
  try {
    const py = await ready;
    py.globals.set("FN", fn);
    py.globals.set("ARGS", JSON.stringify(args));
    postMessage({ id, text: py.runPython("call(FN, ARGS)") });
  } catch (err) {
    postMessage({ id, error: String(err).split("\\n").filter(Boolean).pop() });
  }
};`;

const worker = new Worker(URL.createObjectURL(new Blob([WORKER], { type: "text/javascript" })));
const pending = new Map();
let nextId = 0;
worker.onmessage = (e) => {
  const m = e.data;
  if (m.ready) {
    for (const k of ["laws", "repair"]) { $("run-" + k).disabled = false; $("out-" + k).innerHTML = '<span class="status">ready.</span>'; }
    return;
  }
  if (m.fatal) {
    for (const k of ["laws", "repair"]) $("out-" + k).innerHTML = `<span class="err">could not start Python: ${esc(m.fatal)}</span>`;
    return;
  }
  const done = pending.get(m.id);
  pending.delete(m.id);
  if (done) done(m);
};
worker.postMessage({ bundle: BUNDLE });

function call(kind, fn, args) {
  const out = $("out-" + kind), button = $("run-" + kind);
  button.disabled = true;
  const t0 = performance.now();
  const tick = () => { out.innerHTML = `<span class="status">working... ${((performance.now() - t0) / 1000).toFixed(0)} s</span>`; };
  tick();
  const timer = setInterval(tick, 1000);
  const id = nextId++;
  pending.set(id, (m) => {
    clearInterval(timer);
    button.disabled = false;
    const text = m.text ?? m.error;
    out.innerHTML = m.error || text.startsWith("error: ") ? `<span class="err">${esc(text)}</span>` : esc(text);
  });
  worker.postMessage({ id, fn, args });
}

// Tabs
for (const tab of document.querySelectorAll(".tab")) {
  tab.onclick = () => {
    for (const t of document.querySelectorAll(".tab")) {
      const on = t === tab;
      t.setAttribute("aria-selected", on);
      $(t.getAttribute("aria-controls")).hidden = !on;
    }
  };
}

// Laws from data
$("unit-list").textContent = SETUP.units.join(", ");
for (const ex of SETUP.examples) {
  const o = document.createElement("option");
  o.value = ex.key; o.textContent = ex.title;
  $("example").appendChild(o);
}
function pickExample(key) {
  const ex = SETUP.examples.find((x) => x.key === key);
  $("table").value = ex.text;
  $("example-about").textContent = ex.about;
}
$("example").onchange = (e) => pickExample(e.target.value);
pickExample(SETUP.examples[0].key);
$("run-laws").onclick = () => call("laws", "find_in_tables",
  { text: $("table").value, max_size: +$("max-size").value, max_z: +$("max-z").value || 3 });

// Repair a theory
for (const law of SETUP.laws) {
  const tr = document.createElement("tr");
  tr.innerHTML = `<td><label><input type="checkbox" checked data-law="${law.name}"> ${law.name}</label></td>
    <td><code>${esc(law.law.replaceAll(" ; ", "\n"))}</code><div class="src">${esc(law.source)}</div></td>
    <td><select data-confirmed="${law.name}" aria-label="where ${law.name} was confirmed">
      <option value="static">confirmed in statics</option><option value="everywhere">confirmed everywhere</option></select></td>`;
  $("law-table").appendChild(tr);
}
for (const obs of SETUP.observations) {
  const label = document.createElement("label");
  label.innerHTML = `<input type="checkbox" checked data-obs> ${esc(obs)}`;
  label.querySelector("input").value = obs;
  $("obs").appendChild(label);
}
function preset(name) {
  for (const law of SETUP.laws) {
    document.querySelector(`[data-law="${law.name}"]`).checked = true;
    document.querySelector(`[data-confirmed="${law.name}"]`).value = name === "blind" ? "static" : law.confirmed;
  }
  for (const box of document.querySelectorAll("[data-obs]")) box.checked = !(name === "nocap" && box.value.startsWith("charge density"));
  $("units").checked = name !== "blind";
  $("max-ops").value = "2";
}
preset("maxwell");
for (const b of document.querySelectorAll(".preset")) b.onclick = () => { preset(b.dataset.preset); if (!$("run-repair").disabled) $("run-repair").click(); };
$("run-repair").onclick = () => call("repair", "repair_theory", {
  laws: [...document.querySelectorAll("[data-law]")].filter((b) => b.checked).map((b) => b.dataset.law),
  confirmed: Object.fromEntries([...document.querySelectorAll("[data-confirmed]")].map((s) => [s.dataset.confirmed, s.value])),
  observed: [...document.querySelectorAll("[data-obs]")].filter((b) => b.checked).map((b) => b.value),
  use_units: $("units").checked,
  max_ops: +$("max-ops").value,
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
