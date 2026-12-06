from __future__ import annotations

import itertools
from typing import Iterator

_ids = itertools.count()


class Var:
    __slots__ = ("name", "id")

    def __init__(self, name: str = "_"):
        self.name = name
        self.id = next(_ids)

    def __repr__(self) -> str:
        return f"_{self.id}" if self.name.startswith("_") else self.name


class Struct:
    __slots__ = ("name", "args", "_hash")

    def __init__(self, name: str, args: tuple = ()):
        self.name = name
        self.args = args
        self._hash = None

    @property
    def arity(self) -> int:
        return len(self.args)

    @property
    def key(self) -> tuple[str, int]:
        return (self.name, len(self.args))

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        return (
            isinstance(other, Struct)
            and self.name == other.name
            and len(self.args) == len(other.args)
            and hash(self) == hash(other)
            and all(_term_eq(a, b) for a, b in zip(self.args, other.args))
        )

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash((self.name, tuple(_term_hash(a) for a in self.args)))
        return self._hash

    def __repr__(self) -> str:
        return fmt(self)


def _term_eq(a, b) -> bool:
    if isinstance(a, Var) or isinstance(b, Var):
        return a is b
    if type(a) is not type(b):
        # 1 and 1.0 are different terms, as in Prolog
        return False
    return a == b


def _term_hash(a) -> int:
    if isinstance(a, Var):
        return id(a)
    return hash((type(a).__name__, a))


def atom(name: str) -> Struct:
    return Struct(name, ())


NIL = atom("[]")
TRUE = atom("true")
FALSE = atom("false")


def is_atom(t) -> bool:
    return isinstance(t, Struct) and not t.args


def is_callable(t) -> bool:
    return isinstance(t, Struct)


def make_list(items, tail=NIL):
    out = tail
    for item in reversed(list(items)):
        out = Struct(".", (item, out))
    return out


def list_items(t, s: dict | None = None):
    items = []
    t = walk(t, s) if s is not None else t
    while isinstance(t, Struct) and t.name == "." and len(t.args) == 2:
        items.append(t.args[0])
        t = walk(t.args[1], s) if s is not None else t.args[1]
    if t == NIL:
        return items
    return None


def walk(t, s: dict):
    while isinstance(t, Var):
        nxt = s.get(t)
        if nxt is None:
            return t
        t = nxt
    return t


def resolve(t, s: dict):
    t = walk(t, s)
    if isinstance(t, Struct) and t.args:
        return Struct(t.name, tuple(resolve(a, s) for a in t.args))
    return t


def occurs(v: Var, t, s: dict) -> bool:
    t = walk(t, s)
    if t is v:
        return True
    if isinstance(t, Struct):
        return any(occurs(v, a, s) for a in t.args)
    return False


def unify(a, b, s: dict, occurs_check: bool = False) -> dict | None:
    stack = [(a, b)]
    bound = None
    while stack:
        x, y = stack.pop()
        x = walk(x, s if bound is None else bound)
        y = walk(y, s if bound is None else bound)
        if x is y:
            continue
        if isinstance(x, Var):
            if bound is None:
                bound = dict(s)
            if occurs_check and occurs(x, y, bound):
                return None
            bound[x] = y
            continue
        if isinstance(y, Var):
            if bound is None:
                bound = dict(s)
            if occurs_check and occurs(y, x, bound):
                return None
            bound[y] = x
            continue
        if isinstance(x, Struct):
            if not isinstance(y, Struct) or x.name != y.name or len(x.args) != len(y.args):
                return None
            stack.extend(zip(x.args, y.args))
            continue
        if type(x) is not type(y) or x != y:
            return None
    return s if bound is None else bound


def term_vars(t, s: dict | None = None, acc: list | None = None) -> list:
    if acc is None:
        acc = []
    if s is not None:
        t = walk(t, s)
    if isinstance(t, Var):
        if all(v is not t for v in acc):
            acc.append(t)
    elif isinstance(t, Struct):
        for a in t.args:
            term_vars(a, s, acc)
    return acc


def is_ground(t) -> bool:
    if isinstance(t, Var):
        return False
    if isinstance(t, Struct):
        return all(is_ground(a) for a in t.args)
    return True


def rename(t, mapping: dict):
    if isinstance(t, Var):
        v = mapping.get(t)
        if v is None:
            v = mapping[t] = Var(t.name)
        return v
    if isinstance(t, Struct) and t.args:
        return Struct(t.name, tuple(rename(a, mapping) for a in t.args))
    return t


def variant_key(t):
    numbering: dict = {}

    def go(x):
        if isinstance(x, Var):
            if x not in numbering:
                numbering[x] = len(numbering)
            return ("$VAR", numbering[x])
        if isinstance(x, Struct):
            return (x.name, tuple(go(a) for a in x.args))
        return (type(x).__name__, x)

    return go(t)


def conj_items(t) -> Iterator:
    while isinstance(t, Struct) and t.name == "," and len(t.args) == 2:
        yield from conj_items(t.args[0])
        t = t.args[1]
    yield t


def make_conj(items):
    items = list(items)
    if not items:
        return TRUE
    out = items[-1]
    for it in reversed(items[:-1]):
        out = Struct(",", (it, out))
    return out


_INFIX = {
    ":-": 1200, ";": 1100, "->": 1050, ",": 1000, "::": 999,
    "=": 700, "\\=": 700, "==": 700, "\\==": 700, "is": 700, "<": 700, ">": 700,
    "=<": 700, ">=": 700, "=:=": 700, "=\\=": 700, "@<": 700, "@>": 700, "@=<": 700,
    "@>=": 700, "=..": 700, "+": 500, "-": 500, "/\\": 500, "\\/": 500, "*": 400,
    "/": 400, "//": 400, "mod": 400, "rem": 400, "<<": 400, ">>": 400, "**": 200, "^": 200,
}
_PREFIX = {"\\+": 900, "not": 900, "-": 200, "\\": 200}

_SOLO = set("+-*/\\^<>=~:.?@#&$")


def _atom_text(name: str) -> str:
    if name in ("[]", "!", ";", ",", "{}"):
        return name if name != "," else "','"
    if name and name[0].islower() and all(c.isalnum() or c == "_" for c in name):
        return name
    if name and all(c in _SOLO for c in name):
        return name
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def fmt(t, s: dict | None = None, prec: int = 1200) -> str:
    if s is not None:
        t = walk(t, s)
    if isinstance(t, Var):
        return repr(t)
    if isinstance(t, bool):
        return "true" if t else "false"
    if isinstance(t, float):
        r = repr(t)
        return r if ("." in r or "e" in r or "inf" in r or "nan" in r) else r + ".0"
    if isinstance(t, int):
        return str(t)
    if isinstance(t, str):
        return '"' + t.replace("\\", "\\\\").replace('"', '\\"') + '"'
    assert isinstance(t, Struct)
    if t.name == "$VAR" and len(t.args) == 1 and isinstance(t.args[0], int):
        i = t.args[0]
        return chr(ord("A") + i % 26) + (str(i // 26) if i >= 26 else "")
    if t.name == "." and len(t.args) == 2:
        parts = []
        cur = t
        while isinstance(cur, Struct) and cur.name == "." and len(cur.args) == 2:
            parts.append(fmt(cur.args[0], s, 999))
            cur = walk(cur.args[1], s) if s is not None else cur.args[1]
        if cur == NIL:
            return "[" + ", ".join(parts) + "]"
        return "[" + ", ".join(parts) + "|" + fmt(cur, s, 999) + "]"
    if not t.args:
        return _atom_text(t.name)
    if len(t.args) == 2 and t.name in _INFIX:
        p = _INFIX[t.name]
        right_assoc = t.name in (",", ";", "->", "^")
        lp = p if not right_assoc else p - 1
        rp = p - 1 if not right_assoc else p
        if t.name in (":-", "=", "\\=", "==", "\\==", "is", "<", ">", "=<", ">=", "=:=", "=\\=", "::", "=.."):
            lp = rp = p - 1
        op = t.name
        sep = ", " if op == "," else (f" {op} " if op not in ("**", "^") else op)
        if op == ",":
            sep = ", "
        text = fmt(t.args[0], s, lp) + sep + fmt(t.args[1], s, rp)
        return f"({text})" if p > prec else text
    if len(t.args) == 1 and t.name in _PREFIX:
        p = _PREFIX[t.name]
        inner = fmt(t.args[0], s, p)
        sep = " " if t.name.isalpha() or t.name == "\\+" else ""
        if t.name == "-" and isinstance(walk(t.args[0], s) if s else t.args[0], (int, float)):
            sep = " "
        text = f"{t.name}{sep}{inner}"
        return f"({text})" if p > prec else text
    return _atom_text(t.name) + "(" + ", ".join(fmt(a, s, 999) for a in t.args) + ")"
