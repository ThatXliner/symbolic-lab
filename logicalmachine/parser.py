from __future__ import annotations

import re
from dataclasses import dataclass

from .terms import NIL, Struct, Var, atom, make_list


class ParseError(Exception):
    def __init__(self, message: str, line: int | None = None, source: str | None = None):
        self.line = line
        self.source = source
        where = ""
        if source and line:
            where = f"{source}:{line}: "
        elif line:
            where = f"line {line}: "
        super().__init__(where + message)


INFIX_OPS = {
    ":-": (1200, "xfx"), "-->": (1200, "xfx"),
    ";": (1100, "xfy"), "|": (1100, "xfy"),
    "->": (1050, "xfy"), "*->": (1050, "xfy"),
    ",": (1000, "xfy"),
    "::": (999, "xfx"),
    "=": (700, "xfx"), "\\=": (700, "xfx"), "==": (700, "xfx"), "\\==": (700, "xfx"),
    "is": (700, "xfx"), "<": (700, "xfx"), ">": (700, "xfx"), "=<": (700, "xfx"),
    ">=": (700, "xfx"), "=:=": (700, "xfx"), "=\\=": (700, "xfx"), "@<": (700, "xfx"),
    "@>": (700, "xfx"), "@=<": (700, "xfx"), "@>=": (700, "xfx"), "=..": (700, "xfx"),
    "+": (500, "yfx"), "-": (500, "yfx"), "/\\": (500, "yfx"), "\\/": (500, "yfx"),
    "xor": (500, "yfx"),
    "*": (400, "yfx"), "/": (400, "yfx"), "//": (400, "yfx"), "mod": (400, "yfx"),
    "rem": (400, "yfx"), "<<": (400, "yfx"), ">>": (400, "yfx"), "div": (400, "yfx"),
    "**": (200, "xfx"), "^": (200, "xfy"),
}
PREFIX_OPS = {
    ":-": (1200, "fx"), "?-": (1200, "fx"),
    "table": (1150, "fx"), "dynamic": (1150, "fx"), "discontiguous": (1150, "fx"),
    "\\+": (900, "fy"), "not": (900, "fy"),
    "-": (200, "fy"), "+": (200, "fy"), "\\": (200, "fy"),
}

SYMBOL_CHARS = "+-*/\\^<>=~:.?@#&$"


@dataclass
class Tok:
    kind: str
    value: object
    line: int
    pre_ws: bool
    before_paren: bool = False


_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+|%[^\n]*|/\*.*?\*/)
  | (?P<num>0'(?:''|\\.|.)|0x[0-9a-fA-F]+|0o[0-7]+|0b[01]+|\d+(?:_\d+)*(?:\.\d+(?:_\d+)*)?(?:[eE][+-]?\d+)?)
  | (?P<var>[A-Z_][A-Za-z0-9_]*)
  | (?P<name>[a-z][A-Za-z0-9_]*)
  | (?P<qatom>'(?:[^'\\]|\\.|'')*')
  | (?P<str>"(?:[^"\\]|\\.|"")*")
  | (?P<bq>`(?:[^`\\]|\\.)*`)
  | (?P<punct>[()\[\]{},|])
  | (?P<sym>[+\-*/\\^<>=~:.?@\#&$]+)
  | (?P<solo>[!;])
    """,
    re.VERBOSE | re.DOTALL,
)

_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", "'": "'", '"': '"', "`": "`", "0": "\0", "a": "\a", "b": "\b", "r": "\r", "f": "\f", "v": "\v", "e": "\x1b", "s": " "}


def _unescape(body: str, quote: str) -> str:
    out = []
    i = 0
    body = body.replace(quote + quote, quote)
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            n = body[i + 1]
            if n == "\n":
                i += 2
                continue
            if n == "x":
                m = re.match(r"x([0-9a-fA-F]+)\\?", body[i + 1:])
                if m:
                    out.append(chr(int(m.group(1), 16)))
                    i += 1 + len(m.group(0))
                    continue
            out.append(_ESCAPES.get(n, n))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def tokenize(text: str, source: str | None = None) -> list[Tok]:
    toks: list[Tok] = []
    pos = 0
    line = 1
    ws = True
    n = len(text)
    while pos < n:
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise ParseError(f"unexpected character {text[pos]!r}", line, source)
        kind = m.lastgroup
        raw = m.group(0)
        start_line = line
        line += raw.count("\n")
        pos = m.end()
        if kind == "ws":
            ws = True
            continue
        if kind == "num":
            if raw.startswith("0'"):
                ch = raw[2:]
                value = ord(_unescape(ch, "'")) if ch.startswith("\\") or ch == "''" else ord(ch)
            elif raw.startswith(("0x", "0o", "0b")):
                value = int(raw, 0)
            elif "." in raw or "e" in raw or "E" in raw:
                value = float(raw.replace("_", ""))
            else:
                value = int(raw.replace("_", ""))
            toks.append(Tok("num", value, start_line, ws))
        elif kind == "var":
            toks.append(Tok("var", raw, start_line, ws))
        elif kind == "name":
            toks.append(Tok("atom", raw, start_line, ws))
        elif kind == "qatom":
            toks.append(Tok("atom", _unescape(raw[1:-1], "'"), start_line, ws))
            toks[-1].kind = "qatom"
        elif kind == "str":
            toks.append(Tok("str", _unescape(raw[1:-1], '"'), start_line, ws))
        elif kind == "bq":
            toks.append(Tok("bq", _unescape(raw[1:-1], "`"), start_line, ws))
        elif kind == "punct":
            toks.append(Tok("punct", raw, start_line, ws))
        elif kind == "solo":
            toks.append(Tok("atom", raw, start_line, ws))
        elif kind == "sym":
            if raw == "." and (pos >= n or text[pos].isspace() or text[pos] == "%"):
                toks.append(Tok("end", ".", start_line, ws))
            elif (raw.endswith(".") and len(raw) > 1 and raw not in INFIX_OPS and raw not in PREFIX_OPS
                  and (pos >= n or text[pos].isspace() or text[pos] == "%")):
                toks.append(Tok("atom", raw[:-1], start_line, ws))
                toks.append(Tok("end", ".", start_line, False))
            else:
                toks.append(Tok("atom", raw, start_line, ws))
        ws = False
    for i, t in enumerate(toks):
        if t.kind in ("atom", "qatom") and i + 1 < len(toks):
            nxt = toks[i + 1]
            if nxt.kind == "punct" and nxt.value == "(" and not nxt.pre_ws:
                t.before_paren = True
    return toks


class Parser:
    def __init__(self, text: str, source: str | None = None):
        self.toks = tokenize(text, source)
        self.i = 0
        self.source = source
        self.varmap: dict[str, Var] = {}

    def peek(self) -> Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self) -> Tok:
        t = self.peek()
        if t is None:
            raise ParseError("unexpected end of input", self.toks[-1].line if self.toks else None, self.source)
        self.i += 1
        return t

    def expect(self, kind: str, value=None) -> Tok:
        t = self.next()
        if t.kind != kind or (value is not None and t.value != value):
            want = value if value is not None else kind
            raise ParseError(f"expected {want!r}, found {t.value!r}", t.line, self.source)
        return t

    def at(self, kind: str, value=None) -> bool:
        t = self.peek()
        return t is not None and t.kind == kind and (value is None or t.value == value)

    def error(self, msg: str):
        t = self.peek()
        raise ParseError(msg, t.line if t else (self.toks[-1].line if self.toks else None), self.source)

    def clauses(self):
        while self.peek() is not None:
            self.varmap = {}
            line = self.peek().line
            term = self.parse(1200)
            if not self.at("end"):
                self.error(f"expected '.' after clause, found {self.peek().value!r}" if self.peek() else "missing '.' at end of clause")
            self.next()
            yield term, dict(self.varmap), line

    def parse_one(self, max_prec: int = 1200):
        self.varmap = {}
        term = self.parse(max_prec)
        if self.at("end"):
            self.next()
        if self.peek() is not None:
            self.error(f"unexpected {self.peek().value!r}")
        return term

    def _infix_op(self, tok: Tok):
        if tok.kind == "atom" and tok.value in INFIX_OPS:
            return tok.value
        if tok.kind == "punct" and tok.value in (",", "|"):
            return tok.value
        return None

    def parse(self, max_prec: int):
        left, left_prec = self.parse_primary(max_prec)
        return self.parse_infix(left, left_prec, max_prec)

    def parse_infix(self, left, left_prec: int, max_prec: int):
        while True:
            tok = self.peek()
            if tok is None:
                break
            op = self._infix_op(tok)
            if op is None:
                break
            prec, typ = INFIX_OPS[op]
            if prec > max_prec:
                break
            la = prec - 1 if typ in ("xfx", "xfy") else prec
            ra = prec - 1 if typ in ("xfx", "yfx") else prec
            if left_prec > la:
                break
            self.next()
            right = self.parse(ra)
            name = ";" if op == "|" else op
            left = Struct(name, (left, right))
            left_prec = prec
        return left

    def _starts_term(self, tok: Tok | None) -> bool:
        if tok is None or tok.kind == "end":
            return False
        if tok.kind == "punct":
            return tok.value in ("(", "[", "{")
        if tok.kind == "atom" and tok.value in INFIX_OPS and tok.value not in PREFIX_OPS:
            return False
        return True

    def parse_primary(self, max_prec: int):
        tok = self.next()
        k = tok.kind
        if k == "num":
            return tok.value, 0
        if k == "var":
            if tok.value == "_":
                return Var("_"), 0
            v = self.varmap.get(tok.value)
            if v is None:
                v = self.varmap[tok.value] = Var(tok.value)
            return v, 0
        if k == "str":
            return tok.value, 0
        if k == "bq":
            return make_list([ord(c) for c in tok.value]), 0
        if k == "punct":
            if tok.value == "(":
                inner = self.parse(1200)
                self.expect("punct", ")")
                return inner, 0
            if tok.value == "[":
                if self.at("punct", "]"):
                    self.next()
                    return atom("[]"), 0
                items = [self.parse(999)]
                while self.at("punct", ","):
                    self.next()
                    items.append(self.parse(999))
                tail = NIL
                if self.at("punct", "|"):
                    self.next()
                    tail = self.parse(999)
                self.expect("punct", "]")
                return make_list(items, tail), 0
            if tok.value == "{":
                if self.at("punct", "}"):
                    self.next()
                    return atom("{}"), 0
                inner = self.parse(1200)
                self.expect("punct", "}")
                return Struct("{}", (inner,)), 0
            raise ParseError(f"unexpected {tok.value!r}", tok.line, self.source)
        if k in ("atom", "qatom"):
            name = tok.value
            if tok.before_paren:
                return self._call(name), 0
            if k == "atom" and name == "-" and self.at("num") and not self.peek().pre_ws:
                return -self.next().value, 0
            if k == "atom" and name in PREFIX_OPS and self._starts_term(self.peek()):
                prec, typ = PREFIX_OPS[name]
                nxt = self.peek()
                if nxt.kind == "atom" and nxt.value in INFIX_OPS and not nxt.before_paren and not (
                    nxt.value in PREFIX_OPS and self._starts_term(self.toks[self.i + 1] if self.i + 1 < len(self.toks) else None)
                ):
                    return atom(name), 0
                if prec > max_prec:
                    prec = 999
                arg_max = prec if typ == "fy" else prec - 1
                arg = self.parse(arg_max)
                return Struct(name, (arg,)), prec
            prec = 0
            if k == "atom" and (name in INFIX_OPS or name in PREFIX_OPS):
                prec = max(INFIX_OPS.get(name, (0,))[0], PREFIX_OPS.get(name, (0,))[0])
                if prec > max_prec:
                    prec = 0
            return atom(name), prec
        raise ParseError(f"unexpected {tok.value!r}", tok.line, self.source)

    def _call(self, name: str):
        self.expect("punct", "(")
        args = [self.parse(999)]
        while self.at("punct", ","):
            self.next()
            args.append(self.parse(999))
        self.expect("punct", ")")
        return Struct(name, tuple(args))


def parse_program(text: str, source: str | None = None):
    return list(Parser(text, source).clauses())


def parse_term(text: str):
    p = Parser(text)
    term = p.parse_one()
    return term, dict(p.varmap)
