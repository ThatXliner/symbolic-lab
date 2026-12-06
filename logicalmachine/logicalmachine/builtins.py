from __future__ import annotations

import math
from typing import Callable, Iterator

from .terms import (
    NIL,
    Struct,
    Var,
    atom,
    fmt,
    is_atom,
    is_ground,
    list_items,
    make_list,
    resolve,
    unify,
    walk,
)


class PrologError(Exception):
    """An error raised while running a program (type, instantiation, ...).

    ``term`` is the Prolog term that catch/3 sees: the ball of throw/1, or
    error(Message) for errors raised by the engine itself.
    """

    def __init__(self, message: str, term=None):
        super().__init__(message)
        self.term = term

    def ball(self):
        return self.term if self.term is not None else Struct("error", (str(self),))


def type_error(kind: str, culprit, s=None):
    return PrologError(f"type error: expected {kind}, got {fmt(culprit, s)}")


def inst_error(what: str = "argument"):
    return PrologError(f"instantiation error: {what} is not sufficiently instantiated")


def _int_div(a, b):
    if b == 0:
        raise PrologError("evaluation error: division by zero")
    return a // b


def _div(a, b):
    if b == 0:
        raise PrologError("evaluation error: division by zero")
    if isinstance(a, int) and isinstance(b, int) and a % b == 0:
        return a // b
    return a / b


def _trunc_div(a, b):
    if b == 0:
        raise PrologError("evaluation error: division by zero")
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _pow(a, b):
    r = a ** b
    if isinstance(r, complex):
        raise PrologError("evaluation error: undefined")
    return r


ARITH2: dict[str, Callable] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _div,
    "//": _trunc_div,
    "div": _int_div,
    "mod": lambda a, b: a % b,
    "rem": lambda a, b: math.fmod(a, b) if isinstance(a, float) or isinstance(b, float) else a - b * _trunc_div(a, b),
    "min": min,
    "max": max,
    "**": lambda a, b: float(a) ** b if isinstance(a, int) and isinstance(b, int) and b < 0 else _pow(a, b),
    "^": _pow,
    "atan2": math.atan2,
    "atan": math.atan2,
    "log": lambda a, b: math.log(b) / math.log(a),
    "<<": lambda a, b: a << b,
    ">>": lambda a, b: a >> b,
    "/\\": lambda a, b: a & b,
    "\\/": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "gcd": math.gcd,
    "copysign": math.copysign,
    "choose": math.comb,
}

ARITH1: dict[str, Callable] = {
    "-": lambda a: -a,
    "+": lambda a: a,
    "abs": abs,
    "sign": lambda a: (a > 0) - (a < 0) if isinstance(a, int) else math.copysign(1.0, a) if a else 0.0,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "floor": lambda a: math.floor(a),
    "ceiling": lambda a: math.ceil(a),
    "round": lambda a: int(math.floor(a + 0.5)) if a >= 0 else -int(math.floor(-a + 0.5)),
    "truncate": lambda a: int(a),
    "integer": lambda a: int(math.floor(a + 0.5)) if a >= 0 else -int(math.floor(-a + 0.5)),
    "float": float,
    "float_integer_part": lambda a: float(int(a)),
    "float_fractional_part": lambda a: a - int(a),
    "\\": lambda a: ~a,
    "msb": lambda a: a.bit_length() - 1,
    "succ": lambda a: a + 1,
    "factorial": math.factorial,
}

ARITH0 = {"pi": math.pi, "e": math.e, "inf": math.inf, "infinite": math.inf, "nan": math.nan, "epsilon": 2.220446049250313e-16, "max_tagged_integer": (1 << 60) - 1}


def evaluate(t, s: dict):
    t = walk(t, s)
    if isinstance(t, bool):
        return int(t)
    if isinstance(t, (int, float)):
        return t
    if isinstance(t, Var):
        raise inst_error("arithmetic expression")
    if isinstance(t, str) and len(t) == 1:
        return ord(t)
    if isinstance(t, Struct):
        n = len(t.args)
        try:
            if n == 0:
                if t.name in ARITH0:
                    return ARITH0[t.name]
                if t.name == "[]":
                    raise type_error("evaluable", t)
            elif n == 1:
                f = ARITH1.get(t.name)
                if f is not None:
                    return f(evaluate(t.args[0], s))
            elif n == 2:
                if t.name == "." and walk(t.args[1], s) == NIL:
                    return evaluate(t.args[0], s)
                f = ARITH2.get(t.name)
                if f is not None:
                    return f(evaluate(t.args[0], s), evaluate(t.args[1], s))
        except (ValueError, OverflowError, ZeroDivisionError) as e:
            raise PrologError(f"evaluation error in {fmt(t, s)}: {e}") from None
        raise type_error("evaluable", Struct("/", (atom(t.name), n)))
    raise type_error("evaluable", t)


def _num_compare(op: str):
    ops = {
        "<": lambda a, b: a < b, ">": lambda a, b: a > b, "=<": lambda a, b: a <= b,
        ">=": lambda a, b: a >= b, "=:=": lambda a, b: a == b, "=\\=": lambda a, b: a != b,
    }[op]

    def bi(engine, args, s):
        if ops(evaluate(args[0], s), evaluate(args[1], s)):
            yield s

    return bi


def _order_class(t):
    if isinstance(t, Var):
        return 0
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return 1
    if isinstance(t, Struct) and not t.args:
        return 3
    if isinstance(t, str):
        return 4
    return 5


def compare_terms(a, b, s) -> int:
    a = walk(a, s)
    b = walk(b, s)
    ca, cb = _order_class(a), _order_class(b)
    if ca != cb:
        return -1 if ca < cb else 1
    if ca == 0:
        return (a.id > b.id) - (a.id < b.id)
    if ca == 1:
        if a == b:
            return (isinstance(b, int) and isinstance(a, float)) * -1 + (isinstance(a, int) and isinstance(b, float)) * 1
        return -1 if a < b else 1
    if ca in (3, 4):
        x = a.name if ca == 3 else a
        y = b.name if ca == 3 else b
        return (x > y) - (x < y)
    if len(a.args) != len(b.args):
        return -1 if len(a.args) < len(b.args) else 1
    if a.name != b.name:
        return -1 if a.name < b.name else 1
    for x, y in zip(a.args, b.args):
        c = compare_terms(x, y, s)
        if c:
            return c
    return 0


class _Key:
    __slots__ = ("t", "s")

    def __init__(self, t, s):
        self.t, self.s = t, s

    def __lt__(self, other):
        return compare_terms(self.t, other.t, self.s) < 0


def bi_compare(engine, args, s):
    c = compare_terms(args[1], args[2], s)
    r = unify(args[0], atom("<" if c < 0 else ">" if c > 0 else "="), s)
    if r is not None:
        yield r


def _order_compare(op):
    test = {"@<": lambda c: c < 0, "@>": lambda c: c > 0, "@=<": lambda c: c <= 0, "@>=": lambda c: c >= 0}[op]

    def bi(engine, args, s):
        if test(compare_terms(args[0], args[1], s)):
            yield s

    return bi


def _text(t, s) -> str:
    t = walk(t, s)
    if isinstance(t, Struct) and not t.args:
        return t.name
    if isinstance(t, str):
        return t
    if isinstance(t, (int, float)):
        return fmt(t)
    items = list_items(t, s)
    if items is not None and all(isinstance(walk(c, s), int) for c in items):
        return "".join(chr(walk(c, s)) for c in items)
    if isinstance(t, Var):
        raise inst_error()
    raise type_error("text", t, s)


def bi_unify(engine, args, s):
    r = unify(args[0], args[1], s, occurs_check=True)
    if r is not None:
        yield r


def bi_not_unify(engine, args, s):
    if unify(args[0], args[1], s) is None:
        yield s


def bi_eq(engine, args, s):
    if compare_terms(args[0], args[1], s) == 0:
        yield s


def bi_neq(engine, args, s):
    if compare_terms(args[0], args[1], s) != 0:
        yield s


def bi_is(engine, args, s):
    r = unify(args[0], evaluate(args[1], s), s)
    if r is not None:
        yield r


def _type_check(pred):
    def bi(engine, args, s):
        if pred(walk(args[0], s)):
            yield s
    return bi


def bi_between(engine, args, s):
    lo = evaluate(args[0], s)
    hi_t = walk(args[1], s)
    hi = math.inf if isinstance(hi_t, Struct) and hi_t.name in ("inf", "infinite") else evaluate(hi_t, s)
    x = walk(args[2], s)
    if isinstance(x, int):
        if lo <= x <= hi:
            yield s
        return
    i = lo
    while i <= hi:
        r = unify(x, i, s)
        if r is not None:
            yield r
        i += 1


def bi_succ(engine, args, s):
    a = walk(args[0], s)
    if isinstance(a, int):
        r = unify(args[1], a + 1, s)
    else:
        b = walk(args[1], s)
        if not isinstance(b, int):
            raise inst_error()
        if b <= 0:
            return
        r = unify(a, b - 1, s)
    if r is not None:
        yield r


def bi_plus(engine, args, s):
    a, b, c = (walk(x, s) for x in args)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        r = unify(c, a + b, s)
    elif isinstance(a, (int, float)) and isinstance(c, (int, float)):
        r = unify(b, c - a, s)
    elif isinstance(b, (int, float)) and isinstance(c, (int, float)):
        r = unify(a, c - b, s)
    else:
        raise inst_error()
    if r is not None:
        yield r


def bi_length(engine, args, s):
    t = walk(args[0], s)
    n = 0
    while isinstance(t, Struct) and t.name == "." and len(t.args) == 2:
        n += 1
        t = walk(t.args[1], s)
    if t == NIL:
        r = unify(args[1], n, s)
        if r is not None:
            yield r
        return
    if not isinstance(t, Var):
        return
    want = walk(args[1], s)
    if isinstance(want, int):
        if want >= n:
            r = unify(t, make_list([Var("_") for _ in range(want - n)]), s)
            if r is not None:
                yield r
        return
    k = n
    while True:
        r = unify(t, make_list([Var("_") for _ in range(k - n)]), s)
        r = unify(want, k, r) if r is not None else None
        if r is not None:
            yield r
        k += 1


def bi_functor(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Var):
        name = walk(args[1], s)
        n = walk(args[2], s)
        if not isinstance(n, int):
            raise inst_error()
        if n == 0:
            r = unify(t, name, s)
        else:
            r = unify(t, Struct(name.name, tuple(Var("_") for _ in range(n))), s)
    elif isinstance(t, Struct):
        r = unify(args[1], atom(t.name), s)
        r = unify(args[2], len(t.args), r) if r is not None else None
    else:
        r = unify(args[1], t, s)
        r = unify(args[2], 0, r) if r is not None else None
    if r is not None:
        yield r


def bi_arg(engine, args, s):
    n = walk(args[0], s)
    t = walk(args[1], s)
    if not isinstance(t, Struct):
        raise type_error("compound", t, s)
    if isinstance(n, int):
        if 1 <= n <= len(t.args):
            r = unify(args[2], t.args[n - 1], s)
            if r is not None:
                yield r
        return
    for i, a in enumerate(t.args, 1):
        r = unify(n, i, s)
        r = unify(args[2], a, r) if r is not None else None
        if r is not None:
            yield r


def bi_univ(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Struct):
        r = unify(args[1], make_list([atom(t.name), *t.args]), s)
    elif not isinstance(t, Var):
        r = unify(args[1], make_list([t]), s)
    else:
        items = list_items(args[1], s)
        if not items:
            raise inst_error()
        head = walk(items[0], s)
        if len(items) == 1:
            r = unify(t, head, s)
        else:
            r = unify(t, Struct(head.name, tuple(items[1:])), s)
    if r is not None:
        yield r


def bi_copy_term(engine, args, s):
    from .terms import rename
    r = unify(args[1], rename(resolve(args[0], s), {}), s)
    if r is not None:
        yield r


def _atomic_from_text(text: str):
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return atom(text)


def bi_atom_codes(engine, args, s):
    t = walk(args[0], s)
    if not isinstance(t, Var):
        r = unify(args[1], make_list([ord(c) for c in _text(t, s)]), s)
    else:
        r = unify(t, atom(_text(args[1], s)), s)
    if r is not None:
        yield r


def bi_atom_chars(engine, args, s):
    t = walk(args[0], s)
    if not isinstance(t, Var):
        r = unify(args[1], make_list([atom(c) for c in _text(t, s)]), s)
    else:
        items = list_items(args[1], s) or []
        r = unify(t, atom("".join(_text(c, s) for c in items)), s)
    if r is not None:
        yield r


def bi_number_codes(engine, args, s):
    t = walk(args[0], s)
    if not isinstance(t, Var):
        r = unify(args[1], make_list([ord(c) for c in fmt(t)]), s)
    else:
        r = unify(t, _atomic_from_text(_text(args[1], s)), s)
    if r is not None:
        yield r


def bi_atom_number(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Var):
        n = walk(args[1], s)
        r = unify(t, atom(fmt(n)), s)
    else:
        v = _atomic_from_text(_text(t, s))
        if not isinstance(v, (int, float)):
            return
        r = unify(args[1], v, s)
    if r is not None:
        yield r


def bi_atom_length(engine, args, s):
    r = unify(args[1], len(_text(args[0], s)), s)
    if r is not None:
        yield r


def bi_atom_concat(engine, args, s):
    a, b = walk(args[0], s), walk(args[1], s)
    if not isinstance(a, Var) and not isinstance(b, Var):
        r = unify(args[2], atom(_text(a, s) + _text(b, s)), s)
        if r is not None:
            yield r
        return
    whole = _text(args[2], s)
    for i in range(len(whole) + 1):
        r = unify(a, atom(whole[:i]), s)
        r = unify(b, atom(whole[i:]), r) if r is not None else None
        if r is not None:
            yield r


def bi_atomic_list_concat(engine, args, s):
    items = list_items(args[0], s)
    sep = _text(args[1], s) if len(args) == 3 else ""
    out = args[2] if len(args) == 3 else args[1]
    if items is not None and all(not isinstance(walk(x, s), Var) for x in items):
        r = unify(out, atom(sep.join(_text(x, s) for x in items)), s)
    else:
        if not sep:
            raise inst_error()
        parts = _text(out, s).split(sep)
        r = unify(args[0], make_list([_atomic_from_text(p) if p and p[0].isdigit() else atom(p) for p in parts]), s)
    if r is not None:
        yield r


def bi_term_to_atom(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Var):
        from .parser import parse_term
        parsed, _ = parse_term(_text(args[1], s))
        r = unify(t, parsed, s)
    else:
        r = unify(args[1], atom(fmt(t, s)), s)
    if r is not None:
        yield r


def bi_upcase(engine, args, s):
    r = unify(args[1], atom(_text(args[0], s).upper()), s)
    if r is not None:
        yield r


def bi_downcase(engine, args, s):
    r = unify(args[1], atom(_text(args[0], s).lower()), s)
    if r is not None:
        yield r


def bi_sort(engine, args, s):
    items = list_items(args[0], s)
    if items is None:
        raise inst_error("list")
    items = [resolve(x, s) for x in items]
    out = []
    for x in sorted(items, key=lambda t: _Key(t, s)):
        if not out or compare_terms(out[-1], x, s) != 0:
            out.append(x)
    r = unify(args[1], make_list(out), s)
    if r is not None:
        yield r


def bi_msort(engine, args, s):
    items = list_items(args[0], s)
    if items is None:
        raise inst_error("list")
    out = sorted((resolve(x, s) for x in items), key=lambda t: _Key(t, s))
    r = unify(args[1], make_list(out), s)
    if r is not None:
        yield r


def bi_keysort(engine, args, s):
    items = list_items(args[0], s)
    if items is None:
        raise inst_error("list")
    pairs = [walk(x, s) for x in items]
    out = sorted(pairs, key=lambda t: _Key(t.args[0], s))
    r = unify(args[1], make_list(out), s)
    if r is not None:
        yield r


def bi_sum_list(engine, args, s):
    items = list_items(args[0], s)
    if items is None:
        raise inst_error("list")
    total = 0
    for x in items:
        total += evaluate(x, s)
    r = unify(args[1], total, s)
    if r is not None:
        yield r


def bi_numlist(engine, args, s):
    lo, hi = evaluate(args[0], s), evaluate(args[1], s)
    r = unify(args[2], make_list(range(lo, hi + 1)), s)
    if r is not None:
        yield r


def _format(engine, fmt_text: str, fargs: list, s) -> str:
    out = []
    i = 0
    args = list(fargs)
    while i < len(fmt_text):
        c = fmt_text[i]
        if c == "~" and i + 1 < len(fmt_text):
            j = i + 1
            num = ""
            while j < len(fmt_text) and fmt_text[j].isdigit():
                num += fmt_text[j]
                j += 1
            d = fmt_text[j]
            i = j + 1
            if d == "n":
                out.append("\n" * (int(num) if num else 1))
            elif d == "~":
                out.append("~")
            elif d in "wpaq":
                a = args.pop(0)
                out.append(_text(a, s) if d == "a" else fmt(a, s))
            elif d == "d":
                a = evaluate(args.pop(0), s)
                out.append(str(int(a)))
            elif d in "fge":
                a = evaluate(args.pop(0), s)
                prec = int(num) if num else 6
                out.append(f"{a:.{prec}{d}}")
            elif d == "s":
                out.append(_text(args.pop(0), s))
            elif d == "t" or d == "|" or d == "+":
                pass
            else:
                out.append("~" + d)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def bi_format(engine, args, s):
    text = _text(args[0], s)
    fargs = []
    if len(args) > 1:
        a = walk(args[1], s)
        items = list_items(a, s)
        fargs = items if items is not None else [a]
    engine.out(_format(engine, text, fargs, s))
    yield s


def bi_format_atom(engine, args, s):
    sink = walk(args[0], s)
    text = _text(args[1], s)
    a = walk(args[2], s)
    items = list_items(a, s)
    res = _format(engine, text, items if items is not None else [a], s)
    if isinstance(sink, Struct) and sink.name in ("atom", "string") and len(sink.args) == 1:
        r = unify(sink.args[0], atom(res) if sink.name == "atom" else res, s)
        if r is not None:
            yield r
    else:
        raise type_error("output sink", sink, s)


def bi_write(engine, args, s):
    t = walk(args[0], s)
    engine.out(t if isinstance(t, str) else fmt(t, s) if not is_atom(t) else t.name)
    yield s


def bi_writeln(engine, args, s):
    t = walk(args[0], s)
    engine.out((t if isinstance(t, str) else fmt(t, s) if not is_atom(t) else t.name) + "\n")
    yield s


def bi_print(engine, args, s):
    engine.out(fmt(args[0], s))
    yield s


def bi_nl(engine, args, s):
    engine.out("\n")
    yield s


def bi_tab(engine, args, s):
    engine.out(" " * int(evaluate(args[0], s)))
    yield s


def bi_true(engine, args, s):
    yield s


def bi_fail(engine, args, s):
    return iter(())


def bi_throw(engine, args, s):
    ball = resolve(args[0], s)
    raise PrologError(f"uncaught exception: {fmt(ball)}", ball)


def bi_ground(engine, args, s):
    if is_ground(resolve(args[0], s)):
        yield s


def bi_tab_ignore(engine, args, s):
    yield s


def bi_table(engine, args, s):
    spec = walk(args[0], s)
    stack = [spec]
    while stack:
        t = walk(stack.pop(), s)
        if isinstance(t, Struct) and t.name == "," and len(t.args) == 2:
            stack.extend(t.args)
        elif isinstance(t, Struct) and t.name == "/" and len(t.args) == 2:
            name, arity = walk(t.args[0], s), walk(t.args[1], s)
            if not (isinstance(name, Struct) and isinstance(arity, int)):
                raise type_error("predicate indicator", t, s)
            engine.kb.tabled.add((name.name, arity))
            engine.memo.clear()
        else:
            raise type_error("predicate indicator", t, s)
    yield s


def bi_string_concat(engine, args, s):
    r = unify(args[2], _text(args[0], s) + _text(args[1], s), s)
    if r is not None:
        yield r


def bi_string_chars(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Var):
        items = list_items(args[1], s) or []
        r = unify(t, "".join(_text(c, s) for c in items), s)
    else:
        r = unify(args[1], make_list([atom(c) for c in _text(t, s)]), s)
    if r is not None:
        yield r


def bi_string_to_atom(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Var):
        r = unify(t, _text(args[1], s), s)
    else:
        r = unify(args[1], atom(_text(t, s)), s)
    if r is not None:
        yield r


def bi_number_string(engine, args, s):
    t = walk(args[0], s)
    if isinstance(t, Var):
        r = unify(t, _atomic_from_text(_text(args[1], s).strip()), s)
    else:
        r = unify(args[1], fmt(t), s)
    if r is not None:
        yield r


def bi_split_string(engine, args, s):
    text = _text(args[0], s)
    seps = _text(args[1], s)
    pad = _text(args[2], s)
    parts = [text]
    if seps:
        parts = []
        cur = ""
        for ch in text:
            if ch in seps:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        parts.append(cur)
    parts = [p.strip(pad) if pad else p for p in parts]
    r = unify(args[3], make_list(parts), s)
    if r is not None:
        yield r


BUILTINS: dict[tuple[str, int], Callable[..., Iterator[dict]]] = {
    ("=", 2): bi_unify,
    ("\\=", 2): bi_not_unify,
    ("==", 2): bi_eq,
    ("\\==", 2): bi_neq,
    ("is", 2): bi_is,
    ("true", 0): bi_true,
    ("otherwise", 0): bi_true,
    ("fail", 0): bi_fail,
    ("false", 0): bi_fail,
    ("var", 1): _type_check(lambda t: isinstance(t, Var)),
    ("nonvar", 1): _type_check(lambda t: not isinstance(t, Var)),
    ("atom", 1): _type_check(lambda t: isinstance(t, Struct) and not t.args),
    ("number", 1): _type_check(lambda t: isinstance(t, (int, float)) and not isinstance(t, bool)),
    ("integer", 1): _type_check(lambda t: isinstance(t, int) and not isinstance(t, bool)),
    ("float", 1): _type_check(lambda t: isinstance(t, float)),
    ("atomic", 1): _type_check(lambda t: not isinstance(t, Var) and not (isinstance(t, Struct) and t.args)),
    ("compound", 1): _type_check(lambda t: isinstance(t, Struct) and bool(t.args)),
    ("callable", 1): _type_check(lambda t: isinstance(t, Struct)),
    ("is_list", 1): lambda e, a, s: iter([s]) if list_items(a[0], s) is not None else iter(()),
    ("string", 1): _type_check(lambda t: isinstance(t, str)),
    ("ground", 1): bi_ground,
    ("between", 3): bi_between,
    ("succ", 2): bi_succ,
    ("plus", 3): bi_plus,
    ("length", 2): bi_length,
    ("functor", 3): bi_functor,
    ("arg", 3): bi_arg,
    ("=..", 2): bi_univ,
    ("copy_term", 2): bi_copy_term,
    ("atom_codes", 2): bi_atom_codes,
    ("atom_chars", 2): bi_atom_chars,
    ("char_code", 2): lambda e, a, s: (r for r in [unify(a[1], ord(_text(a[0], s)), s) if not isinstance(walk(a[0], s), Var) else unify(a[0], atom(chr(walk(a[1], s))), s)] if r is not None),
    ("number_codes", 2): bi_number_codes,
    ("atom_number", 2): bi_atom_number,
    ("atom_length", 2): bi_atom_length,
    ("string_length", 2): bi_atom_length,
    ("atom_concat", 3): bi_atom_concat,
    ("atomic_list_concat", 2): bi_atomic_list_concat,
    ("atomic_list_concat", 3): bi_atomic_list_concat,
    ("term_to_atom", 2): bi_term_to_atom,
    ("upcase_atom", 2): bi_upcase,
    ("downcase_atom", 2): bi_downcase,
    ("string_concat", 3): bi_string_concat,
    ("string_chars", 2): bi_string_chars,
    ("string_to_atom", 2): bi_string_to_atom,
    ("number_string", 2): bi_number_string,
    ("split_string", 4): bi_split_string,
    ("sort", 2): bi_sort,
    ("msort", 2): bi_msort,
    ("keysort", 2): bi_keysort,
    ("sum_list", 2): bi_sum_list,
    ("sumlist", 2): bi_sum_list,
    ("numlist", 3): bi_numlist,
    ("format", 1): bi_format,
    ("format", 2): bi_format,
    ("format", 3): bi_format_atom,
    ("write", 1): bi_write,
    ("print", 1): bi_print,
    ("writeln", 1): bi_writeln,
    ("write_canonical", 1): bi_print,
    ("writeq", 1): bi_print,
    ("nl", 0): bi_nl,
    ("tab", 1): bi_tab,
    ("throw", 1): bi_throw,
    ("halt", 0): bi_true,
    ("table", 1): bi_table,
    ("compare", 3): bi_compare,
    ("dynamic", 1): bi_tab_ignore,
    ("discontiguous", 1): bi_tab_ignore,
    ("use_module", 1): bi_tab_ignore,
    ("use_module", 2): bi_tab_ignore,
    ("set_prolog_flag", 2): bi_tab_ignore,
}

for _op in ("<", ">", "=<", ">=", "=:=", "=\\="):
    BUILTINS[(_op, 2)] = _num_compare(_op)
for _op in ("@<", "@>", "@=<", "@>="):
    BUILTINS[(_op, 2)] = _order_compare(_op)


CONTROL = {
    (",", 2), (";", 2), ("->", 2), ("*->", 2), ("\\+", 1), ("not", 1), ("call", 1),
    ("once", 1), ("ignore", 1), ("findall", 3), ("findall", 4), ("forall", 2),
    ("aggregate_all", 3), ("bagof", 3), ("setof", 3), ("!", 0), ("catch", 3),
} | {("call", n) for n in range(2, 9)}


PRELUDE = r"""
append([], L, L).
append([H|T], L, [H|R]) :- append(T, L, R).
append(Ls, L) :- foldl_app_(Ls, L).
foldl_app_([], []).
foldl_app_([L|Ls], As) :- append(L, Ws, As), foldl_app_(Ls, Ws).
member(X, [X|_]).
member(X, [_|T]) :- member(X, T).
memberchk(X, L) :- once(member(X, L)).
reverse(L, R) :- reverse_(L, [], R).
reverse_([], A, A).
reverse_([H|T], A, R) :- reverse_(T, [H|A], R).
nth0(I, L, E) :- nth_(L, 0, I, E).
nth1(I, L, E) :- nth_(L, 1, I, E).
nth_(L, B, I, E) :- integer(I), !, Skip is I - B, Skip >= 0, nth_fixed_(Skip, L, E).
nth_([H|T], B, I, E) :- nth_var_(T, H, B, I, E).
nth_fixed_(0, [E|_], E) :- !.
nth_fixed_(N, [_|T], E) :- N1 is N - 1, nth_fixed_(N1, T, E).
nth_var_(_, H, B, B, H).
nth_var_([H|T], _, B, I, E) :- B1 is B + 1, nth_var_(T, H, B1, I, E).
last([X], X) :- !.
last([_|T], X) :- last(T, X).
max_list([H|T], M) :- foldl_max_(T, H, M).
foldl_max_([], M, M).
foldl_max_([H|T], A, M) :- B is max(A, H), foldl_max_(T, B, M).
min_list([H|T], M) :- foldl_min_(T, H, M).
foldl_min_([], M, M).
foldl_min_([H|T], A, M) :- B is min(A, H), foldl_min_(T, B, M).
max_member(M, L) :- msort(L, S), last(S, M).
min_member(M, [H|T]) :- msort([H|T], [M|_]).
select(X, [X|T], T).
select(X, [H|T], [H|R]) :- select(X, T, R).
selectchk(X, L, R) :- once(select(X, L, R)).
exclude(_, [], []).
exclude(P, [H|T], R) :- ( call(P, H) -> R = R1 ; R = [H|R1] ), exclude(P, T, R1).
include(_, [], []).
include(P, [H|T], R) :- ( call(P, H) -> R = [H|R1] ; R = R1 ), include(P, T, R1).
partition(_, [], [], []).
partition(P, [H|T], I, E) :- ( call(P, H) -> I = [H|I1], E = E1 ; I = I1, E = [H|E1] ), partition(P, T, I1, E1).
maplist(_, []).
maplist(P, [A|As]) :- call(P, A), maplist(P, As).
maplist(_, [], []).
maplist(P, [A|As], [B|Bs]) :- call(P, A, B), maplist(P, As, Bs).
maplist(_, [], [], []).
maplist(P, [A|As], [B|Bs], [C|Cs]) :- call(P, A, B, C), maplist(P, As, Bs, Cs).
maplist(_, [], [], [], []).
maplist(P, [A|As], [B|Bs], [C|Cs], [D|Ds]) :- call(P, A, B, C, D), maplist(P, As, Bs, Cs, Ds).
foldl(G, L, A0, A) :- foldl_(L, G, A0, A).
foldl_([], _, A, A).
foldl_([X|Xs], G, A0, A) :- call(G, X, A0, A1), foldl_(Xs, G, A1, A).
foldl(G, L1, L2, A0, A) :- foldl_(L1, L2, G, A0, A).
foldl_([], [], _, A, A).
foldl_([X|Xs], [Y|Ys], G, A0, A) :- call(G, X, Y, A0, A1), foldl_(Xs, Ys, G, A1, A).
delete([], _, []).
delete([H|T], X, R) :- ( H \= X -> R = [H|R1] ; R = R1 ), delete(T, X, R1).
subtract([], _, []).
subtract([H|T], L, R) :- ( memberchk(H, L) -> R = R1 ; R = [H|R1] ), subtract(T, L, R1).
intersection([], _, []).
intersection([H|T], L, R) :- ( memberchk(H, L) -> R = [H|R1] ; R = R1 ), intersection(T, L, R1).
union([], L, L).
union([H|T], L, R) :- ( memberchk(H, L) -> R = R1 ; R = [H|R1] ), union(T, L, R1).
list_to_set(L, S) :- lts_(L, [], S).
lts_([], _, []).
lts_([H|T], Seen, R) :- ( memberchk(H, Seen) -> R = R1 ; R = [H|R1] ), lts_(T, [H|Seen], R1).
permutation([], []).
permutation(L, [H|T]) :- select(H, L, R), permutation(R, T).
pairs_keys_values([], [], []).
pairs_keys_values([K-V|T], [K|Ks], [V|Vs]) :- pairs_keys_values(T, Ks, Vs).
pairs_keys([], []).
pairs_keys([K-_|T], [K|Ks]) :- pairs_keys(T, Ks).
pairs_values([], []).
pairs_values([_-V|T], [V|Vs]) :- pairs_values(T, Vs).
flatten(L, F) :- flatten_(L, [], F0), !, F = F0.
flatten_(V, T, [V|T]) :- var(V), !.
flatten_([], T, T) :- !.
flatten_([H|Rest], T, F) :- !, flatten_(H, F1, F), flatten_(Rest, T, F1).
flatten_(A, T, [A|T]).
"""
