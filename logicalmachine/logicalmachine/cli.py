from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from . import __version__
from .builtins import PrologError
from .parser import ParseError
from .question import looks_like_notation, parse_question
from .render import Style, render_answer
from .world import World, bundled_worlds, resolve_world_path

BANNER = r"""
  ╦  ╔═╗╔═╗╦╔═╗╔═╗╦    ╔╦╗╔═╗╔═╗╦ ╦╦╔╗╔╔═╗
  ║  ║ ║║ ╦║║  ╠═╣║    ║║║╠═╣║  ╠═╣║║║║║╣
  ╩═╝╚═╝╚═╝╩╚═╝╩ ╩╩═╝  ╩ ╩╩ ╩╚═╝╩ ╩╩╝╚╝╚═╝
  a world model with no weights · v{version}
"""

HELP = """\
Ask in notation or in plain English.

  P(late)                          probability
  P(late | forecast(rain))         ...given what you observed
  P(late | do(leave_early))        ...if you make something happen
  P(late @ leave_early | late)     ...had things gone differently (counterfactual)
  P(infected(X, 3))                distribution over the answers X
  why P(late | forecast(rain))     the likeliest story, a proof, and the levers
  sample P(...)                    Monte Carlo instead of exact inference
  ?- member(X, [a,b]).             plain Prolog
  0.3::rain.                       add a clause to the current world
  what's the chance I'm late if it rains?

Commands:
  :load <world|file>    load a bundled world (see :worlds) or a .lm file
  :worlds               list bundled worlds
  :try                  show the example questions of the loaded worlds
  :tour                 run every example question of the loaded worlds
  :reset                forget everything loaded
  :fermi <name|file>    run a Fermi estimate (see `lm fermi --list`)
  :help  :quit
"""


def read_header(path: Path) -> dict:
    info = {"title": path.stem, "about": "", "try": []}
    for line in path.read_text().splitlines():
        m = re.match(r"^%%\s*(title|about|try)\s*:\s*(.*)$", line)
        if m:
            key, val = m.group(1), m.group(2).strip()
            if key == "try":
                info["try"].append(val)
            else:
                info[key] = val
        elif line.strip() and not line.startswith("%"):
            break
    return info


class Session:
    def __init__(self, st: Style, out=None, choose=None, spread: bool = False):
        self.st = st
        self.out = out or (lambda s: print(s))
        self.choose = choose
        self.spread = spread
        self.world = World(output=lambda s: sys.stdout.write(s))
        self.loaded: list[Path] = []

    def load(self, name: str):
        path = resolve_world_path(name)
        self.world.consult(path)
        self.loaded.append(path)
        info = read_header(path)
        self.out(self.st.green(f"loaded {info['title']}") + self.st.dim(f"  ({path.name})"))
        if info["about"]:
            self.out(self.st.dim("  " + info["about"]))

    def reset(self):
        self.world = World(output=lambda s: sys.stdout.write(s))
        self.loaded = []

    def tries(self) -> list[str]:
        out = []
        for p in self.loaded:
            out.extend(read_header(p)["try"])
        return out

    def ask(self, text: str, timing: bool = True):
        text = text.strip()
        if not text:
            return
        st = self.st
        if looks_like_notation(text):
            q = parse_question(text)
        elif re.match(r"^[^?]*\.\s*$", text) and not re.match(r"(?i)^(what|how|will|is|are|why|who|which|would|if|does|do|can|could|should)\b", text):
            self.world.consult_text(text, "<repl>")
            self.out(st.dim("ok."))
            return
        else:
            for q in self._english(text):
                self._answer(q, timing)
            return
        self._answer(q, timing)

    def _answer(self, q, timing: bool):
        t0 = time.perf_counter()
        ans = self.world.ask(q)
        dt = time.perf_counter() - t0
        self.out(render_answer(ans, self.st))
        if self.spread and ans.estimate is not None and ans.estimate.method == "exact":
            from .render import render_spread
            from .spread import NoSpread, spread
            try:
                self.out(render_spread(spread(self.world, q), len(self.world.numbers()), self.st))
            except NoSpread as e:
                self.out(self.st.dim(f"  {e}"))
        if timing and ans.solutions is None:
            self.out(self.st.dim(f"  {dt * 1000:.0f} ms"))

    def _clarify(self, tr) -> list:
        """Ask whether "if I X" means finding out X or making X happen, when the answers differ."""
        st = self.st
        said = ", ".join(f'"{re.sub(r"\bi\b", "I", c)}"' for c in tr.ambiguous)
        if not _answers_differ(self.world.ask(tr.question), self.world.ask(tr.as_action)):
            self.out(st.dim("I read that as: ") + st.cyan(tr.question.notation()))
            self.out(st.dim(f"  ({said} could also mean you make it so yourself; here that gives the same answer)"))
            return [tr.question]
        options = [("you find out it is so (observing)", tr.question),
                   ("you make it so yourself (acting)", tr.as_action)]
        self.out(st.yellow(f"{said} can mean two things, and here they give different answers:"))
        for i, (label, q) in enumerate(options, 1):
            self.out(f"  {i}. {label:<36} {st.cyan(q.notation())}")
        pick = (self.choose("which did you mean? [1/2, Enter for both] ") or "").strip() if self.choose else ""
        if pick in ("1", "2"):
            return [options[int(pick) - 1][1]]
        return [q for _, q in options]

    def _english(self, text: str):
        try:
            from . import nl
        except ImportError:
            self.out(self.st.yellow("English questions need logicalmachine.nl; use the P(...) notation."))
            return []
        tr = nl.translate(text, self.world)
        if tr is None or getattr(tr, "question", None) is None:
            problem = getattr(tr, "problem", None) if tr is not None else None
            self.out(self.st.yellow(problem or "I could not map that to anything in the loaded worlds. Try :try for examples."))
            return []
        if tr.as_action is not None:
            return self._clarify(tr)
        self.out(self.st.dim("I read that as: ") + self.st.cyan(tr.question.notation()))
        return [tr.question]


def _answers_differ(a, b, tolerance: float = 0.005) -> bool:
    if a.estimate is not None and b.estimate is not None:
        return abs(a.estimate.p - b.estimate.p) >= tolerance
    if a.distribution is not None and b.distribution is not None:
        pa = {str(x): e.p for x, e in a.distribution}
        pb = {str(x): e.p for x, e in b.distribution}
        return any(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) >= tolerance for k in pa.keys() | pb.keys())
    return True


def _handle_errors(fn, st: Style, out) -> bool:
    try:
        fn()
        return True
    except (PrologError, ParseError) as e:
        out(st.red(f"error: {e}"))
    except (FileNotFoundError, ValueError) as e:
        out(st.red(f"error: {e}"))
    except RecursionError:
        out(st.red("error: recursion too deep"))
    return False


def repl(session: Session) -> int:
    st = session.st
    print(st.cyan(BANNER.format(version=__version__)))
    if not session.loaded:
        print(st.dim("  no world loaded yet. try  :load commute   or  :worlds   or  :help\n"))
    try:
        import readline  # noqa: F401  (line editing and history)
    except ImportError:
        pass
    buf = ""
    while True:
        try:
            line = input(st.bold("?> ") if not buf else "   ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        stripped = line.strip()
        if not buf and stripped.startswith(":"):
            cmd, _, arg = stripped[1:].partition(" ")
            arg = arg.strip()
            if cmd in ("q", "quit", "exit"):
                return 0
            if cmd in ("h", "help"):
                print(HELP)
            elif cmd in ("l", "load"):
                for name in arg.split():
                    _handle_errors(lambda n=name: session.load(n), st, print)
            elif cmd == "worlds":
                list_worlds(st)
            elif cmd == "try":
                for t in session.tries():
                    print("  " + st.cyan(t))
            elif cmd == "tour":
                for t in session.tries():
                    print(st.dim("\n?> ") + st.bold(t))
                    _handle_errors(lambda t=t: session.ask(t), st, print)
            elif cmd == "reset":
                session.reset()
                print(st.dim("cleared."))
            elif cmd == "fermi":
                _handle_errors(lambda: run_fermi(arg, st), st, print)
            else:
                print(st.red(f"unknown command :{cmd}; try :help"))
            continue
        if stripped and not buf and _looks_like_clause_start(stripped) and not stripped.endswith("."):
            buf = line + "\n"
            continue
        if buf:
            buf += line + "\n"
            if not stripped.endswith("."):
                continue
            text, buf = buf, ""
        else:
            text = line
        _handle_errors(lambda: session.ask(text), st, print)


def run_draft(args, st: Style) -> int:
    from . import draft
    try:
        name, complete = draft.backend(args.backend, args.model)
    except draft.DraftUnavailable as e:
        print(st.red(f"error: {e}"))
        return 1
    print(st.dim(f"drafting with {name}; the engine checks each draft and sends problems back"))

    def on_round(i, c):
        if c.ok:
            print(st.green(f"  draft {i}: loads, and all {len(c.answers)} example questions answer"))
        else:
            print(st.yellow(f"  draft {i}: {len(c.problems)} problem(s)"))
            for p in c.problems:
                print(st.dim(f"    - {p}"))

    try:
        result = draft.draft(args.description, complete, rounds=args.rounds, on_round=on_round)
    except draft.DraftUnavailable as e:
        print(st.red(f"error: {e}"))
        return 1
    out = Path(args.output or f"{draft.slug(args.description)}.lm")
    out.write_text(result.text)
    print(st.bold(f"wrote {out}") + st.dim(f"  ({len(result.text.splitlines())} lines)"))
    if not result.check.ok:
        print(st.yellow(f"problems remain after {result.rounds} rounds; the file is saved so you can fix it by hand"))
        return 1
    if not args.no_tour:
        session = Session(st)
        if _handle_errors(lambda: session.load(str(out)), st, print):
            for t in session.tries():
                print(st.dim("\n?> ") + st.bold(t))
                _handle_errors(lambda t=t: session.ask(t), st, print)
    print(st.dim(f"\nread it, argue with the numbers, then: lm repl {out}"))
    return 0


def _looks_like_clause_start(s: str) -> bool:
    return bool(re.match(r"^([0-9.]+\s*::|[a-z_]\w*(\(.*)?\s*:-)", s))


def list_worlds(st: Style):
    for p in bundled_worlds():
        info = read_header(p)
        print(f"  {st.bold(p.stem):<20} {info['title']}")
        if info["about"]:
            print(st.dim(f"  {'':<12}{info['about']}"))


def run_fermi(arg: str, st: Style):
    from . import fermi
    path = _fermi_path(arg)
    report = fermi.evaluate(path.read_text())
    print(fermi.render(report, color=st.color))


def _fermi_path(arg: str) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    base = Path(__file__).parent / "estimates"
    for cand in (base / arg, base / f"{arg}.fermi"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no estimate named {arg!r}; see `lm fermi --list`")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="logicalmachine",
        description="A world model with no weights: ask probabilistic, causal and counterfactual questions of logic programs.",
    )
    ap.add_argument("--version", action="version", version=f"logicalmachine {__version__}")
    ap.add_argument("--no-color", action="store_true", help="plain output")
    sub = ap.add_subparsers(dest="cmd")

    p_repl = sub.add_parser("repl", help="interactive session (default)")
    p_repl.add_argument("worlds", nargs="*", help="worlds to load")

    p_ask = sub.add_parser("ask", help="answer one question")
    p_ask.add_argument("question")
    p_ask.add_argument("-w", "--world", action="append", default=[], help="world to load (repeatable)")
    p_ask.add_argument("--sample", type=int, metavar="N", help="use N Monte Carlo samples instead of exact inference")
    p_ask.add_argument("--seed", type=int, default=None)
    p_ask.add_argument("--spread", action="store_true", help="also give an 80%% range from how well the world's numbers are known")

    p_run = sub.add_parser("run", help="run a program's query/evidence declarations (ProbLog style)")
    p_run.add_argument("files", nargs="+")

    p_tour = sub.add_parser("tour", help="run a world's example questions")
    p_tour.add_argument("world")

    sub.add_parser("worlds", help="list bundled worlds")

    p_numbers = sub.add_parser("numbers", help="list every number in a world: where it came from and what it is worth")
    p_numbers.add_argument("world")

    p_learn = sub.add_parser("learn", help="fit t(_)::... probabilities to observations (EM)")
    p_learn.add_argument("model", help="program with learnable probabilities, e.g. t(0.5)::rain.")
    p_learn.add_argument("examples", help="observations: literals per example, examples separated by ---")
    p_learn.add_argument("-n", "--iterations", type=int, default=200)

    p_draft = sub.add_parser("draft", help="have Claude write a world from a description, checked by the engine")
    p_draft.add_argument("description", help='what to model, e.g. "will my sourdough rise overnight?"')
    p_draft.add_argument("-o", "--output", help="where to save the world (default: a name from the description)")
    p_draft.add_argument("--rounds", type=int, default=3, help="how many times to send engine errors back (default 3)")
    p_draft.add_argument("--backend", choices=["auto", "api", "claude-code"], default="auto")
    p_draft.add_argument("--model", help="model name for the backend")
    p_draft.add_argument("--no-tour", action="store_true", help="don't run the new world's example questions")

    p_fermi = sub.add_parser("fermi", help="run a Fermi estimate")
    p_fermi.add_argument("estimate", nargs="?")
    p_fermi.add_argument("--list", action="store_true")
    p_fermi.add_argument("--samples", type=int, default=10_000)
    p_fermi.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    st = Style(False if args.no_color else None)

    if args.cmd in (None, "repl"):
        session = Session(st, choose=input if sys.stdin.isatty() else None)
        for w in getattr(args, "worlds", []) or []:
            if not _handle_errors(lambda w=w: session.load(w), st, print):
                return 1
        return repl(session)

    if args.cmd == "worlds":
        list_worlds(st)
        return 0

    if args.cmd == "numbers":
        from .render import render_numbers
        return 0 if _handle_errors(lambda: print(render_numbers(World.load(args.world), st)), st, print) else 1

    if args.cmd == "ask":
        session = Session(st, out=print, spread=args.spread)
        session_out = session.out
        session.out = lambda s: None
        for w in args.world:
            if not _handle_errors(lambda w=w: session.load(w), st, print):
                return 1
        session.out = session_out

        def go():
            if args.sample:
                qs = [parse_question(args.question)] if looks_like_notation(args.question) else session._english(args.question)
                for q in qs:
                    ans = session.world.ask(q, method="sample", samples=args.sample, seed=args.seed)
                    print(render_answer(ans, st))
            else:
                session.ask(args.question, timing=False)

        return 0 if _handle_errors(go, st, print) else 1

    if args.cmd == "run":
        ok = True
        for f in args.files:
            def go(f=f):
                w = World.load(f)
                results = w.queries()
                if not results:
                    print(st.dim(f"{f}: no query/1 declarations"))
                width = max((len(str(a)) for a, _ in results), default=0)
                for a, est in results:
                    print(f"{str(a):>{width}}:\t{est.p:.8g}")
            ok &= _handle_errors(go, st, print)
        return 0 if ok else 1

    if args.cmd == "draft":
        return run_draft(args, st)

    if args.cmd == "tour":
        session = Session(st)
        if not _handle_errors(lambda: session.load(args.world), st, print):
            return 1
        for t in session.tries():
            print(st.dim("\n?> ") + st.bold(t))
            _handle_errors(lambda t=t: session.ask(t), st, print)
        return 0

    if args.cmd == "learn":
        def go():
            from .learn import learn, learned_clauses, parse_examples
            w = World.load(args.model)
            examples = parse_examples(Path(args.examples).read_text(), args.examples)
            res = learn(w, examples, iterations=args.iterations)
            status = "converged" if res.converged else "stopped"
            print(st.dim(f"{res.examples} examples · {status} after {res.iterations} EM iterations · "
                         f"log-likelihood {res.log_likelihood[0]:.2f} → {res.log_likelihood[-1]:.2f}"))
            for line in learned_clauses(w):
                print(line)

        return 0 if _handle_errors(go, st, print) else 1

    if args.cmd == "fermi":
        if args.list or not args.estimate:
            for p in sorted((Path(__file__).parent / "estimates").glob("*.fermi")):
                first = next((l.lstrip("# ").strip() for l in p.read_text().splitlines() if l.strip()), "")
                print(f"  {st.bold(p.stem):<24} {st.dim(first)}")
            return 0
        from . import fermi

        def go():
            path = _fermi_path(args.estimate)
            report = fermi.evaluate(path.read_text(), samples=args.samples, seed=args.seed)
            print(fermi.render(report, color=st.color))

        return 0 if _handle_errors(go, st, print) else 1
    return 0
