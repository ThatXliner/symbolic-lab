from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "logicalmachine"
OUT = ROOT.parent / "docs" / "playground.html"
PYODIDE = "https://cdn.jsdelivr.net/npm/pyodide@0.26.4/"


READER = ROOT.parent / "reader" / "reader"
WORDNET = READER / "data" / "wordnet.json.gz"
WORDNET_OUT = OUT.parent / "reader-wordnet.json.gz"


def bundle() -> dict[str, str]:
    files = {}
    for p in sorted(PKG.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".lm", ".fermi") and "__pycache__" not in p.parts:
            files[str(p.relative_to(ROOT))] = p.read_text()
    for p in sorted(READER.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".txt") and "__pycache__" not in p.parts and "tests" not in p.parts:
            files["reader/" + str(p.relative_to(READER))] = p.read_text()
    return files


def main():
    html = TEMPLATE.replace("__PYODIDE__", PYODIDE).replace(
        "__BUNDLE__", json.dumps(bundle()).replace("</", "<\\/")
    )
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html)
    WORDNET_OUT.write_bytes(WORDNET.read_bytes())
    print(f"wrote {OUT.relative_to(ROOT.parent)} ({len(html) / 1024:.0f} KB) and "
          f"{WORDNET_OUT.relative_to(ROOT.parent)} ({WORDNET_OUT.stat().st_size / 1024:.0f} KB, fetched on the first English question)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logical Machine Playground</title>
<style>
:root {
  --bg: #f7f6f2; --panel: #ffffff; --ink: #1d1c1a; --muted: #6b6860; --line: #e3e0d8;
  --accent: #2f5bd3; --green: #1f7a4a; --yellow: #9a6a00; --red: #b3261e; --magenta: #8a2f9e; --cyan: #1f6f8b;
  --code-bg: #fbfaf7;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #121211; --panel: #1b1b19; --ink: #ecebe6; --muted: #9b988f; --line: #2c2b28;
    --accent: #8fb0ff; --green: #6fd19a; --yellow: #e8c15a; --red: #ff8a80; --magenta: #e19bf0; --cyan: #7fd3ec;
    --code-bg: #161615;
  }
}
:root[data-theme="dark"] {
  --bg: #121211; --panel: #1b1b19; --ink: #ecebe6; --muted: #9b988f; --line: #2c2b28;
  --accent: #8fb0ff; --green: #6fd19a; --yellow: #e8c15a; --red: #ff8a80; --magenta: #e19bf0; --cyan: #7fd3ec;
  --code-bg: #161615;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -0.01em; }
.sub { color: var(--muted); margin: 0 0 20px; }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; }
@media (max-width: 860px) { .grid { grid-template-columns: minmax(0, 1fr); } }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px; min-width: 0; }
.row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
label { font-size: 13px; color: var(--muted); }
select, input, button, textarea { font: inherit; color: var(--ink); }
select, input[type=text] { background: var(--code-bg); border: 1px solid var(--line); border-radius: 7px; padding: 7px 9px; }
input[type=text] { flex: 1; min-width: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px; }
button { background: var(--accent); color: #fff; border: 0; border-radius: 7px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
button:disabled { opacity: .5; cursor: default; }
.editor { position: relative; margin-top: 10px; background: var(--code-bg); border-radius: 7px; }
.editor textarea, .editor pre { margin: 0; padding: 10px; border: 1px solid transparent; border-radius: 7px;
  font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; tab-size: 4; white-space: pre; word-break: normal; overflow-wrap: normal; }
.editor textarea { display: block; position: relative; width: 100%; height: 560px; min-height: 200px; resize: vertical;
  background: transparent; border-color: var(--line); color: transparent; caret-color: var(--ink); overflow: auto; }
.editor textarea::selection { background: color-mix(in srgb, var(--accent) 30%, transparent); }
.editor pre { position: absolute; inset: 0; overflow: hidden; pointer-events: none; color: var(--ink); }
.hl-c { color: var(--muted); font-style: italic; } .hl-h { color: var(--muted); }
.hl-s { color: var(--green); } .hl-n { color: var(--yellow); } .hl-o { color: var(--magenta); }
.hl-v { color: var(--cyan); } .hl-p { color: var(--accent); }
pre { margin: 0; white-space: pre-wrap; word-break: break-word; font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; }
#out { min-height: 300px; background: var(--code-bg); border: 1px solid var(--line); border-radius: 7px; padding: 12px; margin-top: 10px; overflow-x: auto; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 0; }
.chip { background: transparent; color: var(--accent); border: 1px solid var(--line); font: 12px ui-monospace, Menlo, monospace; padding: 4px 8px; border-radius: 999px; font-weight: 400; }
.about { color: var(--muted); font-size: 13px; margin: 8px 0 0; }
#status { color: var(--muted); font-size: 13px; }
.b { font-weight: 700; } .d { color: var(--muted); } .g { color: var(--green); } .y { color: var(--yellow); }
.r { color: var(--red); } .m { color: var(--magenta); } .c { color: var(--cyan); }
.notation { color: var(--muted); font-size: 13px; margin-top: 14px; }
.notation code { font-family: ui-monospace, Menlo, monospace; }
</style>
</head>
<body>
<main>
  <h1>logicalmachine</h1>
  <p class="sub">A world model with no weights. Pick a world, edit its logic, ask what is likely, what happens if you intervene, and what would have happened otherwise. Everything runs in your browser.</p>
  <div class="grid">
    <section class="panel">
      <div class="row"><label for="world">world</label><select id="world"></select></div>
      <p class="about" id="about"></p>
      <div class="editor"><pre id="hl" aria-hidden="true"></pre><textarea id="program" wrap="off" spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="world program"></textarea></div>
    </section>
    <section class="panel">
      <div class="row">
        <input type="text" id="q" placeholder="P(late | forecast(rain))   or   what's the chance I'm late if it rains?" aria-label="question">
        <button id="ask" disabled>Ask</button>
      </div>
      <div class="chips" id="chips"></div>
      <div id="out"><pre id="result"><span id="status">loading Python in your browser (one time, about 10 MB)...</span></pre></div>
      <p class="notation">
        <code>P(q | e)</code> observe · <code>P(q | do(x))</code> intervene ·
        <code>P(q @ not x | e)</code> counterfactual · <code>why P(...)</code> explain ·
        <code>P(f(X))</code> distribution · <code>?- goal.</code> Prolog
      </p>
    </section>
  </div>
</main>
<script src="__PYODIDE__pyodide.js"></script>
<script>
const BUNDLE = __BUNDLE__;
const $ = (id) => document.getElementById(id);
let py = null;
const worlds = Object.keys(BUNDLE).filter(p => p.includes("/worlds/") && p.endsWith(".lm")).sort();

function header(text) {
  const info = { title: "", about: "", tries: [] };
  for (const line of text.split("\n")) {
    const m = line.match(/^%%\s*(title|about|try)\s*:\s*(.*)$/);
    if (m) { if (m[1] === "try") info.tries.push(m[2].trim()); else info[m[1]] = m[2].trim(); }
    else if (line.trim() && !line.startsWith("%")) break;
  }
  return info;
}

function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function ansi(s) {
  const cls = { "1": "b", "2": "d", "31": "r", "32": "g", "33": "y", "35": "m", "36": "c" };
  return esc(s).replace(/\x1b\[(\d+)m([\s\S]*?)\x1b\[0m/g, (_, c, t) => `<span class="${cls[c] || ""}">${t}</span>`);
}

// Syntax colors: a highlighted copy of the program sits under the transparent textarea.
const TOKEN = /(%.*)|("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(\b\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\b)|(::|:-|\\\+|->|=\.\.|\\==?|=<|>=|=:=|==|=|;|@|\|)|(\b[A-Z_][A-Za-z0-9_]*)|(\b[a-z][A-Za-z0-9_]*(?=\())/g;
function highlight() {
  const text = $("program").value;
  let html = "", last = 0;
  for (const m of text.matchAll(TOKEN)) {
    const cls = m[1] ? (m[1].startsWith("%%") ? "hl-h" : "hl-c") : m[2] ? "hl-s" : m[3] ? "hl-n" : m[4] ? "hl-o" : m[5] ? "hl-v" : "hl-p";
    html += esc(text.slice(last, m.index)) + `<span class="${cls}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  $("hl").innerHTML = html + esc(text.slice(last)) + "\n";
  syncScroll();
}
function syncScroll() { $("hl").scrollTop = $("program").scrollTop; $("hl").scrollLeft = $("program").scrollLeft; }

function selectWorld(path) {
  const text = BUNDLE[path];
  const info = header(text);
  $("program").value = text;
  $("program").scrollTop = 0;
  highlight();
  $("about").textContent = info.about || "";
  const chips = $("chips");
  chips.innerHTML = "";
  for (const t of info.tries) {
    const b = document.createElement("button");
    b.className = "chip"; b.textContent = t;
    b.onclick = () => { $("q").value = t; ask(); };
    chips.appendChild(b);
  }
}

let wordnetLoaded = false;

async function ask() {
  if (!py) return;
  const q = $("q").value.trim();
  if (!q) return;
  $("ask").disabled = true;
  $("result").innerHTML = '<span class="d">thinking...</span>';
  await new Promise(r => setTimeout(r, 10));
  try {
    if (!wordnetLoaded && !/^\s*(why\s+|explain\s+|sample\s+)?P\(|^\s*\?-/i.test(q)) {
      $("result").innerHTML = '<span class="d">loading the English vocabulary (1.5 MB, once)...</span>';
      const buf = await (await fetch("reader-wordnet.json.gz")).arrayBuffer();
      py.FS.writeFile("/app/reader/data/wordnet.json.gz", new Uint8Array(buf));
      wordnetLoaded = true;
    }
    py.globals.set("PROGRAM", $("program").value);
    py.globals.set("QUESTION", q);
    const out = py.runPython("run(PROGRAM, QUESTION)");
    $("result").innerHTML = ansi(out);
  } catch (e) {
    $("result").innerHTML = `<span class="r">${esc(String(e))}</span>`;
  }
  $("ask").disabled = false;
}

const GLUE = `
import io, time, traceback
from logicalmachine import World
from logicalmachine.render import render_answer, Style
from logicalmachine.question import looks_like_notation, parse_question
from logicalmachine.builtins import PrologError
from logicalmachine.parser import ParseError

_cache = {}

def run(program, question):
    st = Style(True)
    buf = io.StringIO()
    try:
        w = _cache.get(program)
        if w is None:
            _cache.clear()
            w = _cache[program] = World.from_text(program, output=buf.write)
        w.engine._output = buf.write
        pre = ""
        if looks_like_notation(question):
            q = parse_question(question)
        else:
            try:
                from logicalmachine import nl
            except ImportError:
                return st.yellow("English questions are not available in this build; use P(...) notation.")
            tr = nl.translate(question, w)
            if tr is None or getattr(tr, "question", None) is None:
                return st.yellow(getattr(tr, "problem", None) or "I could not map that to anything in this world.")
            if tr.as_action is not None:
                said = ", ".join(f'"{c}"' for c in tr.ambiguous)
                parts = [st.yellow(f"{said} can mean finding it out or making it so; here are both:")]
                for label, q in (("observing", tr.question), ("acting", tr.as_action)):
                    parts.append(st.dim(f"{label}: ") + render_answer(w.ask(q), st))
                return "\\n".join(parts)
            q = tr.question
            pre = st.dim("I read that as: ") + st.cyan(q.notation()) + "\\n"
        t0 = time.perf_counter()
        ans = w.ask(q)
        ms = (time.perf_counter() - t0) * 1000
        printed = buf.getvalue()
        return pre + (printed + "\\n" if printed else "") + render_answer(ans, st) + st.dim(f"\\n  {ms:.0f} ms in your browser")
    except (PrologError, ParseError) as e:
        return st.red(f"error: {e}")
    except RecursionError:
        return st.red("error: recursion too deep for the browser build")
`;

(async () => {
  for (const p of worlds) {
    const o = document.createElement("option");
    o.value = p; o.textContent = header(BUNDLE[p]).title || p.split("/").pop();
    $("world").appendChild(o);
  }
  const start = worlds.find(p => p.endsWith("/commute.lm")) || worlds[0];
  if (start) { $("world").value = start; selectWorld(start); }
  $("world").onchange = (e) => selectWorld(e.target.value);
  $("program").addEventListener("input", highlight);
  $("program").addEventListener("scroll", syncScroll);
  $("q").addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });
  $("ask").onclick = ask;
  try {
    py = await loadPyodide({ indexURL: "__PYODIDE__" });
    for (const [path, text] of Object.entries(BUNDLE)) {
      const dir = path.split("/").slice(0, -1).join("/");
      py.FS.mkdirTree("/app/" + dir);
      py.FS.writeFile("/app/" + path, text);
    }
    py.runPython("import sys; sys.path.insert(0, '/app'); sys.setrecursionlimit(5000)");
    py.runPython(GLUE);
    $("result").innerHTML = '<span class="d">ready. pick an example above or type a question.</span>';
    $("ask").disabled = false;
  } catch (e) {
    $("result").innerHTML = `<span class="r">could not start Python: ${esc(String(e))}</span>`;
  }
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
