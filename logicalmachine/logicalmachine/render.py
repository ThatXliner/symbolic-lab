from __future__ import annotations

import math
import os
import sys
from fractions import Fraction

from .infer import Estimate, Explanation, ProofNode
from .terms import fmt
from .world import Answer


class Style:
    def __init__(self, color: bool | None = None):
        if color is None:
            color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None and os.environ.get("TERM") != "dumb"
        self.color = color

    def _w(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def bold(self, t): return self._w("1", t)
    def dim(self, t): return self._w("2", t)
    def cyan(self, t): return self._w("36", t)
    def green(self, t): return self._w("32", t)
    def yellow(self, t): return self._w("33", t)
    def red(self, t): return self._w("31", t)
    def magenta(self, t): return self._w("35", t)


_WORDS = [
    (0.995, "virtually certain"),
    (0.93, "almost certain"),
    (0.75, "probable"),
    (0.60, "more likely than not"),
    (0.40, "about even"),
    (0.25, "less likely than not"),
    (0.07, "probably not"),
    (0.005, "almost certainly not"),
    (0.0, "virtually impossible"),
]


def words(p: float) -> str:
    if p >= 1.0:
        return "certain"
    if p <= 0.0:
        return "impossible"
    for threshold, w in _WORDS:
        if p >= threshold:
            return w
    return _WORDS[-1][1]


def bar(p: float, width: int = 24) -> str:
    blocks = " ▏▎▍▌▋▊▉█"
    filled = p * width
    full = int(filled)
    frac = filled - full
    out = "█" * full
    if full < width:
        part = int(frac * 8)
        out += blocks[part] if part else ""
        out += "·" * (width - len(out))
    return out


def odds(p: float) -> str:
    if p <= 0:
        return "never"
    if p >= 1:
        return "always"
    if p < 0.1:
        return f"about 1 in {round(1 / p):,}"
    if p > 0.9:
        return f"fails about 1 in {round(1 / (1 - p)):,}"
    f = Fraction(p).limit_denominator(12)
    if f.numerator and abs(float(f) - p) < 0.01:
        return f"about {f.numerator} in {f.denominator}"
    return f"{p * 100:.0f} in 100"


def pct(p: float) -> str:
    if p == 0:
        return "0%"
    if p == 1:
        return "100%"
    if p < 0.001 or p > 0.999:
        return f"{p * 100:.3g}%"
    return f"{p * 100:.1f}%"


def exact_fraction(p: float) -> str | None:
    f = Fraction(p).limit_denominator(1000)
    if f.denominator > 1 and abs(float(f) - p) < 1e-12:
        return f"{f.numerator}/{f.denominator}"
    return None


def render_estimate_line(label: str, est: Estimate, st: Style, width: int = 24) -> str:
    p = est.p
    frac = exact_fraction(p) if est.method == "exact" else None
    num = f"{p:.4f}" if est.method == "exact" else f"{p:.3f}"
    if frac:
        num += f" (= {frac})"
    if est.method != "exact":
        lo, hi = est.interval()
        num += st.dim(f" ±{1.96 * est.stderr:.3f}")
    color = st.green if p >= 0.6 else st.yellow if p >= 0.25 else st.red
    return f"{label} = {st.bold(num)}  {color(bar(p, width))}  {pct(p)}"


def render_answer(ans: Answer, st: Style | None = None, show_meta: bool = True) -> str:
    st = st or Style()
    q = ans.question
    lines: list[str] = []
    if ans.solutions is not None:
        if not ans.solutions:
            return st.red("false.")
        for sol in ans.solutions[:50]:
            if not sol:
                lines.append(st.green("true."))
            else:
                lines.append(", ".join(f"{k} = {st.bold(fmt(v))}" for k, v in sol.items()))
        if len(ans.solutions) > 50:
            lines.append(st.dim(f"... {len(ans.solutions) - 50} more"))
        return "\n".join(lines)
    if ans.distribution is not None:
        lines.append(st.bold(q.notation()))
        if not ans.distribution:
            lines.append(st.dim("  no possible answers"))
        label_w = min(40, max((len(fmt(a)) for a, _ in ans.distribution), default=0))
        for a, est in ans.distribution[:40]:
            p = est.p
            lines.append(f"  {fmt(a):<{label_w}}  {p:.4f}  {st.cyan(bar(p, 20))}")
        if len(ans.distribution) > 40:
            lines.append(st.dim(f"  ... {len(ans.distribution) - 40} more"))
        return "\n".join(lines)
    est = ans.estimate
    label = q.notation().removeprefix("why ").removeprefix("sample ")
    lines.append(render_estimate_line(st.cyan(label), est, st))
    lines.append(st.dim(f"  {words(est.p)} · {odds(est.p)}"))
    if show_meta:
        lines.append(st.dim("  " + meta(est)))
    if est.note:
        lines.append(st.yellow("  note: " + est.note))
    if ans.explanation is not None:
        lines.append(render_explanation(ans.explanation, st))
    return "\n".join(lines)


def meta(est: Estimate) -> str:
    if est.method == "exact":
        choices = "1 random choice" if est.choices_used == 1 else f"{est.choices_used} random choices"
        return f"exact inference · {choices} · {est.bdd_nodes} BDD nodes"
    return (f"Monte Carlo · {est.accepted:,} of {est.samples:,} samples matched the evidence · "
            f"95% interval {est.interval()[0]:.3f}–{est.interval()[1]:.3f}")


def render_explanation(exp: Explanation, st: Style) -> str:
    out = []
    if exp.reasons:
        out.append("")
        out.append(st.bold("in plain words") + st.dim("  (over every way things can go, not one story)"))
        for sentence in exp.reasons:
            out.append("  " + sentence)
    if exp.world:
        out.append("")
        if exp.holds_in_best_world:
            out.append(st.bold("the likeliest single version") + st.dim(
                f"  (one of many; it alone is {pct(exp.story_share)} of the chance; ✓ happened, ✗ did not)"))
        else:
            out.append(st.bold("the most likely version, in which it does not happen")
                       + st.dim(f"  ({pct(exp.story_share)} of the possibilities; ✓ happened, ✗ did not)"))
        happened = [(g, i) for g, i in exp.world if i is not None]
        missed = [(g, i) for g, i in exp.world if i is None]
        for g, i in happened:
            out.append(f"  {st.green('✓')} {g.label(i)}" + st.dim(f"   chance {g.probs[i]:.3g}" + _clause_hint(g)))
        for g, _ in missed[:8]:
            label = g.label(0) if len(g.heads) == 1 else " / ".join(g.label(k) for k in range(len(g.heads)))
            out.append(f"  {st.red('✗')} {st.dim('not')} {label}" + st.dim(_clause_hint(g)))
        if len(missed) > 8:
            out.append(st.dim(f"  ... and {len(missed) - 8} other things that did not happen"))
    if exp.proof is not None:
        out.append("")
        out.append(st.bold("the proof in that version") + st.dim("  (each line holds because the lines indented under it hold; ⚄ is a chance that came through)"))
        out.extend(_tree(exp.proof, st))
    levers = [lv for lv in exp.levers if lv.swing >= 0.005]
    if levers:
        out.append("")
        out.append(st.bold("levers") + st.dim("  (what the answer becomes if you found out this one thing; bigger swing, more worth knowing)"))
        for lv in levers:
            g = lv.group
            parts = []
            for label, p in lv.outcomes:
                if len(g.heads) == 1:
                    label = "yes" if not label.startswith("not ") else "no"
                txt = "impossible" if math.isnan(p) else f"{p:.3f}"
                parts.append(f"{label} → {st.bold(txt)}")
            name = g.label(0) if len(g.heads) == 1 else "which of " + ", ".join(g.label(k) for k in range(len(g.heads)))
            out.append(f"  {st.dim(f'swing {lv.swing:.2f}')}  {name}{st.dim(_clause_hint(g))}")
            out.append("      " + "   ".join(parts))
    return "\n".join(out)


def show(t) -> str:
    return fmt(t).replace("\\+ ", "not ")


def _clause_hint(g) -> str:
    body = show(g.body())
    if body == "true":
        return ""
    return f"  (when {body})" if len(body) < 60 else ""


def _pct_word(p: float | None) -> str:
    return "?" if p is None else f"{p * 100:.3g}%"


def _tree(node: ProofNode, st: Style, prefix: str = "  ", last: bool = True, root: bool = True) -> list[str]:
    lines = []
    if root:
        lines.append(prefix + st.bold(node.text))
        child_prefix = prefix
    else:
        conn = "└─ " if last else "├─ "
        text = node.text
        if node.kind == "choice":
            text = st.magenta("⚄ " + (f"{node.cause} → {text}" if node.cause else text)) + st.dim(f"  ({_pct_word(node.chance)} chance)")
        elif node.kind == "not":
            text = st.dim(text)
        elif node.kind == "seen":
            text = text + st.dim("  (shown above)")
        lines.append(prefix + conn + text)
        child_prefix = prefix + ("   " if last else "│  ")
    for i, c in enumerate(node.children):
        lines.extend(_tree(c, st, child_prefix, i == len(node.children) - 1, False))
    return lines


def render_numbers(world, st: Style) -> str:
    """The pedigree audit: every number the author wrote, where it came from, and what it is worth."""
    from .engine import is_tunable
    from .pedigree import GUESS_STRENGTH, is_wrapper

    rows, tags, warn = [], {}, []
    counted_heads: dict = {}
    for pc, i in world.numbers():
        p, head = pc.heads[i]
        spec = pc.specs[i]
        body = fmt(pc.body).replace("\\+ ", "not ")
        label = fmt(head) + ("" if body == "true" else f" | {body if len(body) <= 40 else body[:37] + '...'}")
        tag = "learnable" if is_tunable(p) else spec.tag
        if is_tunable(p):
            how, point = f"{fmt(p)}: a starting value for lm learn", world.kb.params[(pc.id, i)]
        elif spec.count is not None:
            k, n = spec.count
            how, point = f"{k:g} of {n:g}, {spec.source}, + {spec.alpha - k:g} pseudo-count", spec.point
            counted_heads.setdefault(head.key, []).append(f"{pc.source.rsplit('/', 1)[-1]}:{pc.line}")
        elif spec.form.startswith("between("):
            how, point = f"90% interval {spec.form[8:-1].replace(', ', ' to ')}", spec.point
        elif is_wrapper(p) or spec.alpha is not None:
            how, point = spec.form, spec.point
        elif spec.point is None:
            how, point = f"{spec.form}, computed when used", None
        else:
            how, point = f"typed number, worth ~{GUESS_STRENGTH:g} (guess strength)", spec.point
        worth = "" if spec.alpha is None else f"worth {spec.worth:.3g}"
        where = f"{pc.source.rsplit('/', 1)[-1]}:{pc.line}"
        tags[tag] = tags.get(tag, 0) + 1
        rows.append((label, "?" if point is None else f"{point:.4g}", tag, how, worth, where))
    for key, places in counted_heads.items():
        if len(places) > 1:
            warn.append(f"warning: counts for {key[0]}/{key[1]} at {', '.join(places)} combine by noisy-or, "
                        "which double-counts nested reference classes")
    clauses = len({id(pc) for pc, _ in world.numbers()})
    out = [st.bold(f"{len(rows)} numbers in {clauses} clauses") + st.dim(
        "  (" + ", ".join(f"{n} {t}" for t, n in sorted(tags.items(), key=lambda x: -x[1])) + ")")]
    w = max((len(r[0]) for r in rows), default=0)
    for label, point, tag, how, worth, where in rows:
        out.append(f"  {label:<{w}}  {point:>7}  {tag:<9}  {how}" + (f"  {st.dim(worth)}" if worth else "") + f"  {st.dim(where)}")
    return "\n".join(out + [st.yellow(x) for x in warn])


def render_spread(sp, total_numbers: int, st: Style) -> str:
    """The range an answer gets from how well its numbers are known."""
    out = [f"  plausibly {pct(sp.lo)} to {pct(sp.hi)}" + st.dim(f"  ({sp.level:.0%} range, given this model)")]
    tags = ", ".join(f"{n} {t}" for t, n in sorted(sp.tags.items(), key=lambda x: -x[1]))
    out.append(st.dim(f"  rests on {sp.numbers} of the world's {total_numbers} numbers: {tags}"))
    if set(sp.tags) <= {"guessed", "drafted"}:
        out.append(st.dim(f"  each bare guess is read as worth ~{sp.guess_strength:g} cases, so the width comes from "
                          "that constant, not from evidence"))
    out.append(st.dim(f"  {sp.draws:,} draws of the numbers · effective size {sp.effective:,.0f}"))
    return "\n".join(out)
