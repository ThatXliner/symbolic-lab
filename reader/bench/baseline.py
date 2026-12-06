"""The English reader logicalmachine shipped before reader/, scored as the baseline."""

from bench.legacy_nl import translate
from reader import Context, Reading


def read(text: str, ctx: Context) -> Reading:
    tr = translate(text, ctx.world)
    if tr is None or tr.question is None:
        return Reading(closest=list(getattr(tr, "candidates", []) or []))
    readings = [tr.question.notation()]
    if tr.as_action is not None:
        readings.append(tr.as_action.notation())
    return Reading(readings, trace=tr.trace())
