"""What logicalmachine users get: notation passthrough, then frame, then the author's variable names."""

from logicalmachine.nl import translate
from reader import Context, Reading


def read(text: str, ctx: Context) -> Reading:
    tr = translate(text, ctx.world)
    if tr is None or tr.question is None:
        return Reading()
    readings = [tr.question.notation()] + ([tr.as_action.notation()] if tr.as_action else [])
    return Reading(readings)
