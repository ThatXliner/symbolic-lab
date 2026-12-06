"""Deterministic Prolog: the solver, the builtins and the reader.

Expected answers are what ISO / SWI-Prolog give for the same query.
"""

from __future__ import annotations

import unittest

from logicalmachine import World
from logicalmachine.engine import PrologError
from logicalmachine.parser import ParseError, parse_term
from logicalmachine.terms import NIL, Struct, Var, fmt, list_items


def show(t) -> str:
    return fmt(t).replace(", ", ",")


def norm(text: str) -> str:
    return show(parse_term(text)[0])


class PrologCase(unittest.TestCase):
    PROGRAM = ""

    def setUp(self):
        self.w = World.from_text(self.PROGRAM, output=lambda _s: None)

    def all(self, query: str, var: str = "X") -> list[str]:
        return [show(b[var]) for b in self.w.solve(query)]

    def one(self, query: str, var: str = "X") -> str:
        got = self.all(query, var)
        self.assertTrue(got, f"{query} has no solution")
        return got[0]

    def succeeds(self, query: str) -> bool:
        return bool(list(self.w.solve(query)))


class Lists(PrologCase):
    def test_append_modes(self):
        self.assertEqual(self.one("append([1,2], [3], X)"), "[1,2,3]")
        splits = [(show(b["A"]), show(b["B"])) for b in self.w.solve("append(A, B, [1,2])")]
        self.assertEqual(splits, [("[]", "[1,2]"), ("[1]", "[2]"), ("[1,2]", "[]")])
        self.assertEqual(self.one("append(X, [3], [1,2,3])"), "[1,2]")
        self.assertEqual(self.one("append([[1],[2,3],[]], X)"), "[1,2,3]")

    def test_member(self):
        self.assertEqual(self.all("member(X, [a,b,c])"), ["a", "b", "c"])
        self.assertTrue(self.succeeds("member(b, [a,b,c])"))
        self.assertFalse(self.succeeds("member(z, [a,b,c])"))
        self.assertEqual(self.all("memberchk(X, [a,b])"), ["a"])

    def test_reverse_length_nth(self):
        self.assertEqual(self.one("reverse([1,2,3], X)"), "[3,2,1]")
        self.assertEqual(self.one("reverse([], X)"), "[]")
        self.assertEqual(self.one("length([a,b,c], X)"), "3")
        self.assertEqual(len(list_items(next(self.w.solve("length(X, 2)"))["X"])), 2)
        self.assertEqual(self.one("nth0(1, [a,b,c], X)"), "b")
        self.assertEqual(self.one("nth1(1, [a,b,c], X)"), "a")
        self.assertEqual(self.all("nth1(I, [a,b], X)", "I"), ["1", "2"])
        self.assertEqual(self.one("last([1,2,3], X)"), "3")

    def test_sorting(self):
        self.assertEqual(self.one("sort([c,a,b,a], X)"), "[a,b,c]")
        self.assertEqual(self.one("msort([c,a,b,a], X)"), "[a,a,b,c]")
        self.assertEqual(self.one("sort([b, 2, a, 1.0, f(x), \"s\"], X)"), '[1.0,2,a,b,"s",f(x)]')  # SWI: atoms before strings
        self.assertEqual(self.one("keysort([b-1, a-2, b-0], X)"), norm("[a-2,b-1,b-0]"))

    def test_misc_list_preds(self):
        self.assertEqual(self.one("sum_list([1,2,3.5], X)"), "6.5")
        self.assertEqual(self.one("max_list([3,1,4], X)"), "4")
        self.assertEqual(self.one("min_list([3,1,4], X)"), "1")
        self.assertEqual(self.one("numlist(1, 4, X)"), "[1,2,3,4]")
        self.assertEqual(self.one("delete([a,b,a,c], a, X)"), "[b,c]")
        self.assertEqual(self.one("subtract([1,2,3], [2], X)"), "[1,3]")
        self.assertEqual(self.one("list_to_set([a,b,a], X)"), "[a,b]")
        self.assertEqual(len(self.all("permutation([1,2,3], X)")), 6)
        self.assertEqual(self.one("flatten([1,[2,[3]],[]], X)"), "[1,2,3]")
        self.assertEqual(self.one("maplist(succ, [1,2], X)"), "[2,3]")
        self.assertEqual(self.one("foldl(plus, [1,2,3], 0, X)"), "6")


class Control(PrologCase):
    PROGRAM = """
p(1). p(2). p(3).
q(X) :- p(X), X > 1, !.
r(X) :- ( X > 0 -> Y = pos ; X < 0 -> Y = neg ; Y = zero ), Y == pos.
classify(X, C) :- ( X > 0 -> C = pos ; X < 0 -> C = neg ; C = zero ).
first(X) :- p(X), !.
t(a). t(b).
cut_in_disj(X) :- ( t(X), ! ; X = c ).
nested(X) :- p(X), \\+ X = 2.
age(peter, 7). age(ann, 11). age(pat, 8). age(tom, 5). age(mike, 11).
"""

    def test_cut(self):
        self.assertEqual(self.all("q(X)"), ["2"])
        self.assertEqual(self.all("first(X)"), ["1"])
        self.assertEqual(self.all("cut_in_disj(X)"), ["a"])
        self.assertEqual(self.all("(p(X), X >= 2, !)"), ["2"])
        self.assertEqual(self.all("once(p(X))"), ["1"])

    def test_cut_is_local_to_call(self):
        self.assertEqual(self.all("(call((p(X), !)) ; X = 9)"), ["1", "9"])
        self.assertEqual(self.all("(\\+ \\+ (p(X), !), p(X))"), ["1", "2", "3"])

    def test_if_then_else(self):
        self.assertEqual(self.one("classify(5, X)"), "pos")
        self.assertEqual(self.one("classify(-5, X)"), "neg")
        self.assertEqual(self.one("classify(0, X)"), "zero")
        self.assertEqual(self.all("( p(X) -> true ; X = none )"), ["1"])
        self.assertEqual(self.all("( fail -> X = a )"), [])
        self.assertEqual(self.all("( p(X) *-> true ; X = none )"), ["1", "2", "3"])

    def test_negation(self):
        self.assertEqual(self.all("nested(X)"), ["1", "3"])
        self.assertTrue(self.succeeds("\\+ p(7)"))
        self.assertTrue(self.succeeds("not(p(7))"))
        self.assertFalse(self.succeeds("\\+ p(1)"))

    def test_findall_bagof_setof(self):
        self.assertEqual(self.one("findall(Y, p(Y), X)"), "[1,2,3]")
        self.assertEqual(self.one("findall(Y, fail, X)"), "[]")
        self.assertEqual(self.one("findall(Y, p(Y), X, [tail])"), "[1,2,3,tail]")
        self.assertFalse(self.succeeds("bagof(Y, fail, X)"))
        groups = [(show(b["A"]), show(b["L"])) for b in self.w.solve("bagof(N, age(N, A), L)")]
        self.assertEqual(sorted(groups, key=lambda g: int(g[0])),
                         [("5", "[tom]"), ("7", "[peter]"), ("8", "[pat]"), ("11", "[ann,mike]")])
        self.assertEqual(self.one("bagof(N, A^age(N, A), X)"), "[peter,ann,pat,tom,mike]")
        self.assertEqual(self.one("setof(A, N^age(N, A), X)"), "[5,7,8,11]")
        self.assertEqual(self.one("setof(N-A, age(N, A), X)"), norm("[ann-11,mike-11,pat-8,peter-7,tom-5]"))

    def test_aggregate_all(self):
        self.assertEqual(self.one("aggregate_all(count, p(_), X)"), "3")
        self.assertEqual(self.one("aggregate_all(sum(Y), p(Y), X)"), "6")
        self.assertEqual(self.one("aggregate_all(max(Y), p(Y), X)"), "3")
        self.assertEqual(self.one("aggregate_all(min(Y), p(Y), X)"), "1")
        self.assertEqual(self.one("aggregate_all(bag(Y), p(Y), X)"), "[1,2,3]")
        self.assertEqual(self.one("aggregate_all(set(A), age(_, A), X)"), "[5,7,8,11]")
        self.assertEqual(self.one("aggregate_all(count, fail, X)"), "0")
        self.assertEqual(self.one("aggregate_all(sum(Y), fail, X)"), "0")
        self.assertFalse(self.succeeds("aggregate_all(max(Y), fail, _)"))

    def test_forall_between(self):
        self.assertTrue(self.succeeds("forall(p(X), X > 0)"))
        self.assertFalse(self.succeeds("forall(p(X), X > 1)"))
        self.assertEqual(self.all("between(1, 3, X)"), ["1", "2", "3"])
        self.assertEqual(self.all("between(3, 1, X)"), [])
        self.assertTrue(self.succeeds("between(1, inf, 1000000)"))
        self.assertEqual(self.all("(between(1, inf, X), X > 2, !)"), ["3"])


class Arithmetic(PrologCase):
    def val(self, expr: str) -> str:
        return self.one(f"X is {expr}")

    def test_integer_ops(self):
        self.assertEqual(self.val("7 // 2"), "3")
        self.assertEqual(self.val("-7 // 2"), "-3")  # ISO: truncates toward zero
        self.assertEqual(self.val("-7 mod 2"), "1")
        self.assertEqual(self.val("7 mod -2"), "-1")
        self.assertEqual(self.val("-7 rem 2"), "-1")
        self.assertEqual(self.val("-7 div 2"), "-4")
        self.assertEqual(self.val("2 ** 3"), "8")
        self.assertEqual(self.val("2 ^ 100"), str(2 ** 100))
        self.assertEqual(self.val("abs(-3)"), "3")
        self.assertEqual(self.val("max(2, 3.0)"), "3.0")
        self.assertEqual(self.val("min(2, 3)"), "2")
        self.assertEqual(self.val("1 << 4"), "16")
        self.assertEqual(self.val("5 /\\ 3"), "1")
        self.assertEqual(self.val("truncate(-2.5)"), "-2")
        self.assertEqual(self.val("round(2.5)"), "3")
        self.assertEqual(self.val("round(-2.5)"), "-3")
        self.assertEqual(self.val("ceiling(2.1)"), "3")
        self.assertEqual(self.val("floor(-2.1)"), "-3")
        self.assertEqual(self.val("sign(-4)"), "-1")

    def test_division(self):
        self.assertEqual(self.val("6 / 3"), "2")
        self.assertEqual(self.val("7 / 2"), "3.5")
        self.assertEqual(self.val("7.0 / 2"), "3.5")
        self.assertEqual(self.val("2 ** -1"), "0.5")

    def test_errors(self):
        for goal in ("X is 1 / 0", "X is 1 // 0", "X is 1 mod 0", "X is foo + 1", "X is Y + 1", "1 < a"):
            with self.subTest(goal=goal), self.assertRaises(PrologError):
                list(self.w.solve(goal))

    def test_float_errors_are_prolog_errors(self):
        for goal in ("X is sqrt(-1)", "X is log(0)", "X is 1.0 / 0", "X is 10.0 ** 400"):
            with self.subTest(goal=goal), self.assertRaises(PrologError):
                list(self.w.solve(goal))

    def test_comparison(self):
        self.assertTrue(self.succeeds("1 =:= 1.0"))
        self.assertTrue(self.succeeds("1 =\\= 2"))
        self.assertTrue(self.succeeds("2 >= 2"))
        self.assertFalse(self.succeeds("1 == 1.0"))
        self.assertTrue(self.succeeds("1.0 @< 1"))
        self.assertTrue(self.succeeds("a @< b"))
        self.assertTrue(self.succeeds("X @< 1"))

    def test_compare(self):
        self.assertEqual(self.one("compare(O, 1, 2)", "O"), "<")

    def test_succ_plus(self):
        self.assertEqual(self.one("succ(X, 4)"), "3")
        self.assertEqual(self.one("plus(2, X, 5)"), "3")
        self.assertFalse(self.succeeds("succ(_, 0)"))


class Terms(PrologCase):
    def test_univ_without_spaces(self):
        self.assertEqual(self.one("f(a, b)=..X"), "[f,a,b]")
        self.assertEqual(self.one("X=..[g, 1]"), "g(1)")

    def test_univ_with_spaces(self):
        self.assertEqual(self.one("f(a, b) =.. X"), "[f,a,b]")
        self.assertEqual(self.one("X =.. [g, 1]"), "g(1)")

    def test_functor_arg(self):
        self.assertEqual(self.one("functor(f(a, b), N, A)", "A"), "2")
        self.assertEqual(self.one("functor(X, f, 2), X = f(1, _)", "X")[:4], "f(1,")
        self.assertEqual(self.one("arg(2, f(a, b), X)"), "b")
        self.assertEqual(self.one("copy_term(f(Y, Y), X), X = f(1, Z)", "Z"), "1")

    def test_atoms_and_strings(self):
        self.assertEqual(self.one("atom_codes(abc, X)"), "[97,98,99]")
        self.assertEqual(self.one("atom_chars(X, [h, i])"), "hi")
        self.assertEqual(self.one("atom_length(hello, X)"), "5")
        self.assertEqual(self.all("atom_concat(X, Y, ab)", "X"), ["''", "a", "ab"])
        self.assertEqual(self.one("atom_number('3.5', X)"), "3.5")
        self.assertFalse(self.succeeds("atom_number(abc, _)"))
        self.assertEqual(self.one("atomic_list_concat([a, b, 1], '-', X)"), "'a-b-1'")
        self.assertEqual(self.one("atomic_list_concat(X, ',', 'a,b')"), "[a,b]")
        self.assertEqual(self.one("upcase_atom(abc, X)"), "'ABC'")

    def test_unification(self):
        self.assertTrue(self.succeeds("f(X, b) = f(a, Y)"))
        self.assertFalse(self.succeeds("f(X, X) = f(a, b)"))
        self.assertTrue(self.succeeds("a \\= b"))
        self.assertTrue(self.succeeds("X \\== Y"))

    def test_type_checks(self):
        for goal in ("var(_)", "atom(a)", "number(1.5)", "integer(3)", "float(3.0)", "atomic(\"s\")",
                     "compound(f(x))", "is_list([1])", "callable(foo)", "ground(f(a))"):
            with self.subTest(goal=goal):
                self.assertTrue(self.succeeds(goal))
        for goal in ("atom(1)", "integer(1.0)", "is_list([a|_])", "ground(f(_))", "atom(f(x))"):
            with self.subTest(goal=goal):
                self.assertFalse(self.succeeds(goal))


class Recursion(PrologCase):
    PROGRAM = """
len([], 0).
len([_|T], N) :- len(T, M), N is M + 1.
count(N, N) :- !.
count(I, N) :- I1 is I + 1, count(I1, N).
nat(0).
nat(N) :- nat(M), N is M + 1.
"""

    def test_deep_recursion(self):
        """A 10,000-element list is ordinary data; walking it should not hit a depth limit."""
        self.assertEqual(self.one("numlist(1, 10000, L), len(L, X)"), "10000")

    def test_tail_recursion(self):
        self.assertTrue(self.succeeds("count(0, 10000)"))

    def test_infinite_generator_with_cut(self):
        self.assertEqual(self.all("(nat(X), X >= 5, !)"), ["5"])

    def test_unknown_procedure(self):
        with self.assertRaises(PrologError) as cm:
            list(self.w.solve("nosuch(1)"))
        self.assertIn("nosuch/1", str(cm.exception))

    def test_redefine_builtin(self):
        with self.assertRaises(PrologError):
            World.from_text("append(a, b, c) :- true.\nis(1, 2).\n")


class Reader(unittest.TestCase):
    def parse(self, text: str) -> str:
        return show(parse_term(text)[0])

    def test_operators(self):
        t = parse_term("a :- b, c ; d -> e")[0]
        self.assertEqual(t.name, ":-")
        self.assertEqual(t.args[1].name, ";")
        self.assertEqual(parse_term("1 + 2 * 3")[0].args[1].name, "*")
        self.assertEqual(parse_term("1 - 2 - 3")[0].args[0].name, "-")  # yfx: (1-2)-3
        self.assertEqual(parse_term("2 ^ 3 ^ 4")[0].args[1].name, "^")  # xfy: 2^(3^4)
        self.assertEqual(parse_term("\\+ a, b")[0].name, ",")
        self.assertEqual(parse_term("- (1)")[0].name, "-")
        self.assertEqual(parse_term("0.3::a")[0].name, "::")
        self.assertEqual(parse_term("X = (a :- b)")[0].args[1].name, ":-")

    def test_negative_numbers(self):
        self.assertEqual(parse_term("-1")[0], -1)
        self.assertEqual(parse_term("- 1")[0], Struct("-", (1,)))
        self.assertEqual(parse_term("f(-1)")[0].args[0], -1)
        self.assertEqual(parse_term("3-1")[0].name, "-")
        self.assertEqual(parse_term("3 - -1")[0].args[1], -1)
        self.assertEqual(parse_term("-2.5e3")[0], -2500.0)
        self.assertEqual(parse_term("a- 1")[0].name, "-")
        w = World.from_text("")
        self.assertEqual(fmt(next(w.solve("X is 3-1"))["X"]), "2")
        self.assertEqual(fmt(next(w.solve("X is 3 -1"))["X"]), "2")
        self.assertEqual(fmt(next(w.solve("X is - 1 + 2"))["X"]), "1")

    def test_quoted_atoms_and_escapes(self):
        t = parse_term("'hello world'")[0]
        self.assertEqual(t.name, "hello world")
        self.assertEqual(parse_term("'it''s'")[0].name, "it's")
        self.assertEqual(parse_term("'a\\nb'")[0].name, "a\nb")
        self.assertEqual(parse_term("'Foo'(1)")[0].name, "Foo")
        self.assertEqual(parse_term("[]")[0], NIL)
        self.assertEqual(parse_term("'[]'")[0].name, "[]")
        self.assertEqual(parse_term("\"str\"")[0], "str")

    def test_lists(self):
        t = parse_term("[1, 2 | T]")[0]
        self.assertEqual(t.args[0], 1)
        self.assertIsInstance(t.args[1].args[1], Var)
        self.assertEqual(self.parse("[a|[b, c]]"), "[a,b,c]")
        self.assertEqual(self.parse("[(a, b)]"), "[(a,b)]")
        self.assertEqual(self.parse("'[|]'"), "'[|]'")

    def test_char_codes(self):
        self.assertEqual(parse_term("0'a")[0], 97)
        self.assertEqual(parse_term("0' ")[0], 32)
        self.assertEqual(parse_term("0'\\n")[0], 10)
        self.assertEqual(parse_term("0'\\'")[0], 39)

    def test_quote_char_code(self):
        self.assertEqual(parse_term("0'''")[0], 39)
        self.assertEqual(parse_term("0x1F")[0], 31)
        self.assertEqual(parse_term("1_000")[0], 1000)

    def test_comments(self):
        w = World.from_text("""
% line comment
a(1). /* block
comment */ a(2).
a(3). % trailing
/* a(4). */
""")
        self.assertEqual([fmt(b["X"]) for b in w.solve("a(X)")], ["1", "2", "3"])

    def test_end_of_clause(self):
        w = World.from_text("x(1.5).\ny('a.b').\nz(\"end.\").\n")
        self.assertEqual(fmt(next(w.solve("x(X)"))["X"]), "1.5")
        self.assertEqual(next(w.solve("y(X)"))["X"].name, "a.b")

    def test_parse_errors(self):
        for text in ("f(a", "[1, 2", "a :- ", "f(,)", "'unterminated", "a b"):
            with self.subTest(text=text), self.assertRaises(ParseError):
                parse_term(text)

    def test_parse_error_has_line(self):
        with self.assertRaises(ParseError) as cm:
            World.from_text("a.\nb.\nc :- (d.\n")
        self.assertIn("3", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
