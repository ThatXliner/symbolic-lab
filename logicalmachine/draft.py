"""Have Claude write a world model, then check it with the engine until it runs.

The language model does the part that sank Cyc, writing the world down. The
engine does the part language models are bad at, exact probability, and it
also checks the model's work: every draft is parsed, every example question
is answered, and any error goes back to the model to fix.

Two backends:
  api          the `anthropic` SDK (pip install anthropic), with credentials
               from ANTHROPIC_API_KEY or an `ant auth login` profile
  claude-code  the `claude` command line, if it is installed and signed in
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .question import parse_question
from .world import WORLDS_DIR, World

MODEL = "claude-opus-5-5"
EXAMPLE_WORLDS = ("commute", "medical")

GUIDE = """\
You write world models for logicalmachine, a probabilistic logic engine. A world
model is a ProbLog program: Prolog facts and rules, where `P::` in front of a
fact or rule makes it uncertain. The engine answers questions about it exactly.

The language:
- `0.3::rain.` is an uncertain fact. `0.9::alarm :- burglary.` is a rule that
  fires with probability 0.9 when its body holds. Several rules for the same
  head combine as noisy-or.
- `0.2::sunny ; 0.5::cloudy ; 0.3::rainy.` is an annotated disjunction: exactly
  one option holds (or none, if the numbers sum to less than 1). It can have a
  body: `0.7::take(car) ; 0.3::take(bike) :- rain.`
- `P::calls(X) :- neighbour(X, P), alarm.` takes the probability from data.
- Plain Prolog works for everything deterministic: facts, lists, arithmetic
  with `is`, `\\+` for negation, findall/3, between/3, member/2, and so on.
  Negation must not go through recursion.
- Variables in a question ask for a distribution: `P(take(Mode) | rain)`.
- Recursion is fine, including cycles, but keep the model small: a few dozen
  uncertain facts. Exact inference cost grows fast with interacting uncertainty.

Questions use this notation:
  P(q)                       probability
  P(q | e1, not e2)          given observations
  P(q | do(x))               if you make x true (Pearl's intervention)
  P(q | do(not x))           if you make x false
  P(q @ x | e)               counterfactual: q, had x been true, given e
  why P(q | e)               the likeliest story, a proof, and the levers

File format:
- Start with header lines, then the program:
    %% title: <a question the world answers, in plain words>
    %% about: <one sentence>
    %% try: <a question in the notation above>     (4 to 7 of these)
- Use the try lines to show off: at least one observation, one do(), one
  counterfactual, one `why`, and one distribution question if it makes sense.
- Add `describe(Atom, "English phrase").` facts for the main atoms, so that
  plain-English questions can find them. Use variables for families:
  `describe(take(M), "I take the M").`
- Comment the causal story at the top and each block of rules. Say plainly that
  the numbers are illustrative estimates, not statistics, unless the user gave
  you real numbers. Pick numbers a thoughtful person would defend.
- Model causes as causes: a rule's head should be an effect of its body, so that
  do() means what it should.
- Use lowercase atoms, no quotes in predicate names, and end every clause with a
  period.

Reply with the complete world file in one ```prolog code block and nothing else.
"""


def system_prompt() -> str:
    parts = [GUIDE, "\nTwo example worlds that came with the engine:\n"]
    for name in EXAMPLE_WORLDS:
        parts.append(f"\n```prolog\n{(WORLDS_DIR / f'{name}.lm').read_text()}```\n")
    return "".join(parts)


@dataclass
class Check:
    """What the engine found when it ran a draft."""
    problems: list[str] = field(default_factory=list)
    answers: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class Draft:
    text: str
    check: Check
    rounds: int


def extract_program(reply: str) -> str:
    blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", reply, re.S)
    text = max(blocks, key=len) if blocks else reply
    return text.strip() + "\n"


def header_tries(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"^%%\s*try\s*:\s*(.*)$", text, re.M)]


def check(text: str, time_budget: float = 5.0) -> Check:
    """Load a draft and answer each of its try questions."""
    out = Check()
    try:
        world = World.from_text(text, exact_time_budget=time_budget, sample_time_budget=time_budget)
    except Exception as e:  # noqa: BLE001  (every failure is feedback for the model)
        out.problems.append(f"the program does not load: {type(e).__name__}: {e}")
        return out
    if not re.search(r"^%%\s*title\s*:", text, re.M):
        out.problems.append("the header has no `%% title:` line")
    tries = header_tries(text)
    if len(tries) < 3:
        out.problems.append(f"the header has {len(tries)} `%% try:` lines; write 4 to 7")
    for t in tries:
        try:
            ans = world.ask(parse_question(t))
        except Exception as e:  # noqa: BLE001
            out.problems.append(f"`{t}` fails: {type(e).__name__}: {e}")
            continue
        if ans.distribution is not None:
            if not ans.distribution:
                out.problems.append(f"`{t}` has no answers; check the predicate names")
                continue
            top = ", ".join(f"{a} {e.p:.3f}" for a, e in ans.distribution[:3])
            out.answers.append((t, top))
        elif ans.estimate is not None:
            p = ans.estimate.p
            if p in (0.0, 1.0) and not t.lower().startswith("why"):
                out.problems.append(f"`{t}` comes out exactly {p:g}; if that is intended, ask something less trivial")
            out.answers.append((t, f"{p:.4f}"))
    return out


def feedback(c: Check) -> str:
    lines = ["The engine loaded your world and found these problems:"]
    lines += [f"- {p}" for p in c.problems]
    if c.answers:
        lines.append("\nThese questions worked:")
        lines += [f"- {q} = {a}" for q, a in c.answers]
    lines.append("\nFix the problems and reply with the whole corrected world file in one ```prolog block.")
    return "\n".join(lines)


Complete = Callable[[str, list[dict]], str]


def draft(description: str, complete: Complete, rounds: int = 3, on_round: Callable[[int, Check], None] | None = None) -> Draft:
    """Ask the model for a world, check it, and send the problems back until it runs clean."""
    system = system_prompt()
    messages = [{"role": "user", "content": f"Write a world model for this:\n\n{description}"}]
    text, c = "", Check(problems=["no draft yet"])
    for i in range(1, rounds + 1):
        reply = complete(system, messages)
        text = extract_program(reply)
        c = check(text)
        if on_round:
            on_round(i, c)
        if c.ok:
            return Draft(text, c, i)
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": feedback(c)}]
    return Draft(text, c, rounds)


class DraftUnavailable(RuntimeError):
    pass


def _has_api_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


def api_backend(model: str = MODEL) -> Complete:
    try:
        import anthropic
    except ImportError as e:
        raise DraftUnavailable("the api backend needs the SDK: pip install anthropic") from e
    client = anthropic.Anthropic()

    def complete(system: str, messages: list[dict]) -> str:
        with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "high"},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise DraftUnavailable("the model declined to write this world")
        return "".join(b.text for b in msg.content if b.type == "text")

    return complete


def claude_code_backend(model: str = "opus") -> Complete:
    exe = shutil.which("claude")
    if exe is None:
        raise DraftUnavailable("the claude-code backend needs the `claude` command on PATH")

    def complete(system: str, messages: list[dict]) -> str:
        transcript = []
        for m in messages:
            who = "You wrote" if m["role"] == "assistant" else "Request"
            transcript.append(f"## {who}\n\n{m['content']}")
        prompt = "\n\n".join(transcript)
        run = subprocess.run(
            [exe, "-p", "--model", model, "--tools", "", "--no-session-persistence",
             "--setting-sources", "", "--system-prompt", system],
            input=prompt, capture_output=True, text=True, timeout=900,
        )
        if run.returncode != 0:
            raise DraftUnavailable(f"claude exited with {run.returncode}: {run.stderr.strip() or run.stdout.strip()}")
        return run.stdout

    return complete


def backend(name: str = "auto", model: str | None = None) -> tuple[str, Complete]:
    if name == "api" or (name == "auto" and _has_api_credentials()):
        try:
            return "api", api_backend(model or MODEL)
        except DraftUnavailable:
            if name == "api":
                raise
    if name in ("auto", "claude-code"):
        return "claude-code", claude_code_backend(model or "opus")
    raise DraftUnavailable(f"unknown backend {name!r}")


def slug(description: str) -> str:
    words = re.findall(r"[a-z0-9]+", description.lower())
    stop = {"the", "a", "an", "of", "to", "i", "my", "is", "will", "and", "or", "for", "in", "on", "if", "be", "it"}
    keep = [w for w in words if w not in stop][:4] or ["world"]
    return "_".join(keep)
