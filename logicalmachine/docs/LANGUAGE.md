# logicalmachine language reference

This page describes the world language, the question notation, the Python API, the command line, the learning-data format, the English front end, and the Fermi estimate language. Each section names the module that implements it. The last section lists the limits and the exact error each one raises.

Every example on this page was run against the code in this repository. Outputs are pasted unedited. Variable names such as `__236` in error messages are internal and change from run to run.

The command-line examples use `lm`. `logicalmachine` and `python3 -m logicalmachine` are the same program.

## Contents

- [World files](#world-files) (`parser.py`, `engine.py`)
- [Built-in predicates](#built-in-predicates) (`builtins.py`)
- [Question notation](#question-notation) (`question.py`)
- [Python API](#python-api) (`world.py`)
- [Command line](#command-line) (`cli.py`)
- [Learning data](#learning-data) (`learn.py`)
- [English questions](#english-questions) (`nl.py`)
- [Fermi estimates](#fermi-estimates) (`fermi.py`)
- [Limits](#limits)

## World files

A world file is a Prolog program with ProbLog's probability annotations. Bundled worlds live in `logicalmachine/worlds/*.lm`. Any extension works for your own files.

### Header

Lines that start with `%%` at the top of the file describe the world to the command line. The engine reads them as comments.

| Line | Meaning | Repeatable |
|---|---|---|
| `%% title: <text>` | Name shown by `lm worlds` and `:load`. Defaults to the file name without its extension. | No, the last one wins |
| `%% about: <text>` | One-line description shown under the title. | No, the last one wins |
| `%% try: <question>` | An example question. `:try` lists them, and `:tour` and `lm tour` run them. | Yes |
| `%% numbers: <tag>` | Where the file's bare numbers came from, for `lm numbers`: `guessed` (the default), `drafted`, `symmetry`, `counted`, `mechanism`, `learned` or `published`. The engine reads this line. | No, the last one wins |

The header reader stops at the first non-blank line that does not start with `%`. Put the header lines before the first clause.

```prolog
%% title: Burglary, earthquake and the alarm
%% about: Judea Pearl's classic Bayesian network, where a house alarm can be set off by a burglar or an earthquake and two neighbours may call you about it.
%% try: P(burglary | calls(john), calls(mary))
%% try: why P(burglary | calls(mary))
```

### Finding a world file

`World.load`, `World.consult`, `lm ask -w`, `lm run`, `lm tour`, `lm repl` and `:load` resolve a name in this order:

1. The path as given, if it exists.
2. `logicalmachine/worlds/<name>`.
3. `logicalmachine/worlds/<name>.lm`.
4. `logicalmachine/worlds/<name>.pl`.

If none exists, you get `no world file named <name> (looked in . and <worlds dir>)`.

### Tokens

| Token | Syntax | Read as |
|---|---|---|
| Variable | Starts with an uppercase letter or `_`, then letters, digits, `_` | A variable. `_` alone is a fresh anonymous variable each time. |
| Atom | Starts with a lowercase letter, then letters, digits, `_` | An atom |
| Quoted atom | `'...'`, with `''` for a quote and backslash escapes | An atom |
| Symbol atom | A run of `+ - * / \ ^ < > = ~ : . ? @ # & $` | An atom, such as `=..` or `\+` |
| Solo atom | `!` and `;` | An atom |
| Integer | `42`, `1_000`, `0x1F`, `0o17`, `0b101` | An integer |
| Float | `1.5`, `1.5e3`, `1e-3` | A float. Digits are required on both sides of the point. |
| Character code | `0'a`, `0'\n` | The integer code of the character |
| String | `"..."` | A string, not a code list. `string/1` succeeds on it. |
| Back-quoted text | `` `...` `` | A list of character codes |
| Comment | `% to end of line`, `/* ... */` | Ignored |
| Clause end | `.` followed by whitespace, end of input, or `%` | Ends a clause |

The escapes are `\n \t \\ \' \" \` \0 \a \b \r \f \v \e \s`, `\xHH\`, and a backslash before a newline, which continues the line. `-` written directly before a number makes a negative number literal. A bare `|` outside a list is read as `;`. `{T}` is the term `'{}'(T)`.

### Operators

The operator table is fixed. There is no `op/3`.

| Priority | Type | Operators |
|---|---|---|
| 1200 | xfx | `:-` `-->` |
| 1200 | fx | `:-` `?-` |
| 1150 | fx | `table` `dynamic` `discontiguous` |
| 1100 | xfy | `;` `\|` |
| 1050 | xfy | `->` `*->` |
| 1000 | xfy | `,` |
| 999 | xfx | `::` |
| 900 | fy | `\+` `not` |
| 700 | xfx | `=` `\=` `==` `\==` `is` `<` `>` `=<` `>=` `=:=` `=\=` `@<` `@>` `@=<` `@>=` `=..` |
| 500 | yfx | `+` `-` `/\` `\/` `xor` |
| 400 | yfx | `*` `/` `//` `mod` `rem` `<<` `>>` `div` |
| 200 | xfx | `**` |
| 200 | xfy | `^` |
| 200 | fy | `-` `+` `\` |

`::` binds tighter than `,` and looser than arithmetic, so `1/3::coin.` gives `coin` the probability one third.

### Clause forms

| Form | Example | Meaning |
|---|---|---|
| Fact | `neighbour(john, 0.90, 0.05).` | Always true |
| Rule | `late :- traffic_jam.` | True when the body is provable |
| Probabilistic fact | `0.3::rain.` | True with probability 0.3, independently of everything else |
| Probabilistic rule | `0.8::wet :- rain.` | When the body holds, the head holds with probability 0.8 |
| Annotated disjunction | `0.5::w(sun); 0.3::w(rain); 0.2::w(snow).` | At most one head is true. The heads take the listed probabilities. |
| Annotated disjunction with a body | `0.6::go(car); 0.4::go(bus) :- workday.` | The same choice, made only when the body holds |
| Learnable probability | `t(0.5)::flu.` or `t(_)::flu.` | A probability that `learn` fits to data |
| Number with a pedigree | `counts(71, 365, noaa_sf)::rain.` | A probability that records where it came from. See [Numbers with a pedigree](#numbers-with-a-pedigree). |
| Directive | `:- table fib/2.` or `?- writeln(hi).` | Runs once while loading |

#### Probabilistic facts and rules

Each ground instance of a probabilistic clause is one independent random choice. The instance is identified by the clause and the values of all its variables, including the variables that occur only in the body. Two clauses with the same head are independent causes of that head, so their probabilities combine as a noisy-or: 1 - (1 - p1)(1 - p2).

```python
from logicalmachine import World

w = World.from_text("""
0.5::c1.  0.5::c2.
0.4::e :- c1.
0.4::e :- c2.
""")
print(round(w.p("e"), 4))
```

```
0.36
```

#### Numbers with a pedigree

An annotation can say where its number came from. The engine answers with the form's point value, and `lm numbers` lists every number with its source and how much evidence it is worth. A bare number is tagged as a guess and answers exactly as before.

| Form | Point value | Records |
|---|---|---|
| `0.25::rain.` | 0.25 | `guessed`, or the tag in `%% numbers:` |
| `beta(3, 7)::x.` | 3 / (3 + 7) | A Beta(3, 7) distribution, worth 10 cases |
| `between(0.3, 0.6)::x.` | The mean of the Beta whose central 90% interval is 0.3 to 0.6 | That Beta |
| `guess(0.9, 20)::x.` | 0.9 | A guess worth about 20 cases |
| `counts(71, 365, noaa_sf)::x.` | (71 + 1) / (365 + 2) | `counted`, from the named source, with one pseudo-count added to each outcome |
| `counts(71, 365, other, weight(0.3))::x.` | The same count discounted to 30% | A count from a related source, worth less |

**Ranges.** `lm ask --spread` and `logicalmachine.spread.spread(world, question)` compile the question once, draw every number from its distribution 2,000 times, and re-weight the BDD under all draws in one pass. A bare number p is read as Beta(4p, 4(1 − p)), a guess worth about 4 cases. Draws are tied, so every grounding of a clause shares one draw. Under evidence, each draw is weighted by how likely it makes the evidence. The result is the weighted 10th to 90th percentile of the answer. The engine refuses, and says why, when the question needs sampling or when the evidence is so rare that fewer than a tenth of the draws carry the weight.

In an annotated disjunction, every head is counted or none is, and the heads name the same total: `counts(41, 80, log)::car; counts(33, 80, log)::train; counts(6, 80, log)::bike.` gives car (41 + 1) / (80 + 4). The heads' counts may not add up to more than the total.

```python
from logicalmachine import World

w = World.from_text("counts(71, 365, noaa_sf)::rain.")
print(round(w.p("rain"), 4))
```

```
0.1962
```

#### Annotated disjunctions

`p1::h1; p2::h2; ...; pn::hn :- Body.` is one random choice with n outcomes. Every head needs a probability. If the probabilities sum to less than 1, the remainder is the outcome in which no head is true. A sum above 1 is an error.

#### Probability expressions

A probability is any arithmetic expression. The engine evaluates it when it grounds the clause, after the body has run, so the expression can use variables that the body binds. The value must be between 0 and 1.

```python
from logicalmachine import World

w = World.from_text("""
rate(pump, 0.2).  rate(valve, 0.5).
P::fails(X) :- rate(X, R), P is R / 2.
1/3::coin.
""")
for atom, est in w.ask("P(fails(X))").distribution:
    print(atom, est.p)
print(w.p("coin"))
```

```
fails(valve) 0.25
fails(pump) 0.1
0.3333333333333333
```

#### Learnable probabilities

`t(Init)::Head` marks a probability for `learn` to fit. `Init` is the starting value. With `t(_)`, the starting value is `1 / (n + 1)`, where n is the number of heads in the clause: 0.5 for a single head, one third for each head of a two-head disjunction. Queries use the current value, so a model with `t(...)` runs before and after learning. See [Learning data](#learning-data).

#### Random selection

Two built-ins make a random choice inside a rule body. A predicate that calls them is probabilistic.

| Predicate | Meaning |
|---|---|
| `select_uniform(Id, Values, X)` | `X` is one element of `Values`, each with probability 1/length. |
| `select_weighted(Id, Weights, Values, X)` | `X` is one element of `Values`. `Weights` are arithmetic expressions, one per value, normalized to sum to 1. |

There is one random choice per ground `Id` and value list. Every call with the same `Id` and values reads the same choice, so the calls agree on `X`. Use a different `Id` for an independent draw.

```python
from logicalmachine import World

w = World.from_text("""
die(D, X) :- select_uniform(D, [1, 2, 3, 4, 5, 6], X).
coin(X) :- select_weighted(coin, [0.7, 0.3], [heads, tails], X).
same_die_twice :- die(d1, X), die(d1, Y), X == Y.
two_dice_match :- die(d1, X), die(d2, Y), X == Y.
""")
print(round(w.p("die(d1, 6)"), 4))
print(round(w.p("same_die_twice"), 4))
print(round(w.p("two_dice_match"), 4))
print(w.p("coin(heads)"))
```

```
0.1667
1.0
0.1667
0.7
```

`Id` and every value must be ground. A negative weight, a weight list of the wrong length, or an empty choice is an error.

### Directives

`:- Goal.` and `?- Goal.` run `Goal` once, at load time, and keep only its first solution. If the goal raises an error, loading continues and the engine prints a warning:

```
warning: dir.lm:2: directive foo raised: unknown procedure foo/0
```

| Directive | Effect |
|---|---|
| `:- table name/arity, ... .` | Memoizes the listed deterministic predicates. See [Tabling](#tabling). |
| `:- dynamic ...`, `:- discontiguous ...`, `:- use_module(...)`, `:- set_prolog_flag(_, _)` | Accepted and ignored |
| `:- query(Q).`, `:- evidence(E).`, `:- evidence(E, Bool).`, `:- describe(A, Text).` | Not run. Recorded for `queries()` and `descriptions()`, the same as the facts below. |
| Any other goal | Run. Output from `write`, `format` and the other output predicates goes to standard output. |

### Declarations read by the tools

These are ordinary facts. The engine does not give them a meaning, but the API and the command line read them.

| Fact | Read by | Meaning |
|---|---|---|
| `query(Q).` | `World.queries()`, `lm run` | Report the probability of `Q`. A `Q` with variables reports each answer. |
| `evidence(E).` | `World.queries()`, `lm run` | Condition every `query` on `E`. `evidence(not E)` conditions on `E` being false. |
| `evidence(E, true).` and `evidence(E, false).` | `World.queries()`, `lm run` | The same, with the truth value as the second argument. Any value other than `false` means true. |
| `describe(Atom, "phrase").` | `World.descriptions()`, the English front end | An English phrase for `Atom`. See [English questions](#english-questions). |

### Deterministic and probabilistic predicates

The engine sorts each predicate into one of two kinds before it answers a question.

A predicate is probabilistic when any of these is true:

- It has a probabilistic clause.
- It calls `select_uniform/3` or `select_weighted/4`.
- It calls a probabilistic predicate, directly or through other predicates.
- The current question intervenes on it with `do(...)`.

Every other predicate is deterministic. Deterministic predicates run as ordinary Prolog, with depth-first search and a depth limit of 40,000 nested calls. One exception: a recursive program predicate reached from a probabilistic rule is grounded with answer tables, as ProbLog does, so a cycle or left recursion there terminates without a `:- table` declaration. You query them with `?- Goal.` Probabilistic predicates are grounded and compiled to a binary decision diagram (BDD). You query them with `P(...)`.

### Library predicates and redefinition

A program can define a predicate with the same name and arity as a [library predicate](#library-predicates). The program's clauses then replace the library's clauses for that predicate. A program cannot define a clause for a built-in or a control construct. That is an error: `cannot redefine built-in atom/1`.

### Tabling

`:- table name/arity.` tables a deterministic predicate. The first call with a given argument pattern computes all answers. Later calls with the same pattern reuse them. A call that re-enters itself with the same arguments receives the answers found so far, and the outer call reruns until no new answers appear, so left recursion and cycles terminate.

```python
from logicalmachine import World

w = World.from_text("""
:- table fib/2.
fib(0, 0).
fib(1, 1).
fib(N, F) :- N > 1, A is N - 1, B is N - 2, fib(A, FA), fib(B, FB), F is FA + FB.
""")
print(list(w.solve("fib(100, F)")))
```

```
[{'F': 354224848179261915075}]
```

Tabling iterates to a fixpoint, which is complete for programs without negation through the tabled predicate. It is simpler than full SLG resolution: it does not handle negation inside a tabled cycle.

Probabilistic predicates do not need `:- table`. The grounder keeps its own answer tables and iterates them to a fixpoint, so left recursion in probabilistic predicates terminates:

```python
from logicalmachine import World

w = World.from_text("""
0.5::edge(a, b).  0.5::edge(b, a).
path(X, Y) :- path(X, Z), edge(Z, Y).
path(X, Y) :- edge(X, Y).
""")
print(w.p("path(a, a)"))
```

```
0.25
```

## Built-in predicates

Built-ins are implemented in Python. You cannot redefine them.

### Control

| Predicate | Notes |
|---|---|
| `,/2` `;/2` `->/2` `*->/2` | Conjunction, disjunction, if-then-else, soft-cut |
| `!/0` | Cut. Not allowed in probabilistic clauses. |
| `\+/1` `not/1` | Negation as failure |
| `call/1` to `call/8` | Call with extra arguments |
| `once/1` `ignore/1` | |
| `findall/3` `findall/4` `forall/2` | |
| `bagof/3` `setof/3` | `^` marks existential variables |
| `aggregate_all/3` | Specs: `count`, `count(T)`, `sum(T)`, `max(T)`, `min(T)`, `bag(T)`, `set(T)`. `max` and `min` fail on no solutions. |
| `true/0` `otherwise/0` `fail/0` `false/0` | |
| `throw/1` | Raises `uncaught exception: <term>` unless a `catch/3` catches it |
| `catch/3` | `catch(Goal, Catcher, Recovery)`. Runs `Goal`. If `Goal` throws a term that unifies with `Catcher`, runs `Recovery`. Errors raised by the engine itself are thrown as `error(Message)`, where `Message` is a string. |
| `halt/0` | Succeeds and does nothing |

### Unification and comparison

| Predicate | Notes |
|---|---|
| `=/2` | Unification with the occurs check, so `X = f(X)` fails |
| `\=/2` | True when the two terms do not unify |
| `==/2` `\==/2` | Structural identity |
| `@</2` `@>/2` `@=</2` `@>=/2` | Standard order: variables, numbers, atoms, strings, compound terms |
| `</2` `>/2` `=</2` `>=/2` `=:=/2` `=\=/2` | Arithmetic comparison |
| `is/2` | Arithmetic evaluation |

### Type checks

`var/1` `nonvar/1` `atom/1` `number/1` `integer/1` `float/1` `atomic/1` `compound/1` `callable/1` `is_list/1` `string/1` `ground/1`

### Terms

| Predicate | Notes |
|---|---|
| `functor/3` `arg/3` `=../2` `copy_term/2` | |
| `between/3` | The upper bound can be `inf` or `infinite` |
| `succ/2` `plus/3` | |
| `length/2` | Generates lists when the list is unbound |

### Atoms and strings

| Predicate | Notes |
|---|---|
| `atom_codes/2` `atom_chars/2` `char_code/2` `number_codes/2` `atom_number/2` | |
| `atom_length/2` `string_length/2` | |
| `atom_concat/3` `atomic_list_concat/2` `atomic_list_concat/3` | `atomic_list_concat/3` also splits when the list is unbound |
| `upcase_atom/2` `downcase_atom/2` `term_to_atom/2` | |
| `string_concat/3` `string_chars/2` `string_to_atom/2` `number_string/2` `split_string/4` | |

### Lists and sorting

| Predicate | Notes |
|---|---|
| `sort/2` | Sorts in standard order and removes duplicates |
| `msort/2` | Sorts and keeps duplicates |
| `keysort/2` | Sorts `Key-Value` pairs by key |
| `sum_list/2` `sumlist/2` `numlist/3` | |

### Output

| Predicate | Notes |
|---|---|
| `write/1` `writeln/1` | Atoms and strings print without quotes |
| `print/1` `writeq/1` `write_canonical/1` | Quote atoms and strings where needed. The three are the same. |
| `nl/0` `tab/1` | |
| `format/1` `format/2` | Writes to standard output, or to the `output` callback of `World` |
| `format/3` | The first argument is `atom(A)` or `string(S)` |

`format` directives:

| Directive | Output |
|---|---|
| `~w` `~p` `~q` | The term, as `print/1` writes it |
| `~a` | The atom or text, unquoted |
| `~s` | Text from a string or a code list |
| `~d` | The value as an integer |
| `~Nf` `~Ne` `~Ng` | A float with N digits, default 6 |
| `~n` `~Nn` | One newline or N newlines |
| `~~` | A tilde |
| `~t` `~\|` `~+` | Ignored. Column alignment is not supported. |

Any other directive is copied to the output as written.

### Directive helpers

| Predicate | Notes |
|---|---|
| `table/1` | Declares tabled predicates |
| `dynamic/1` `discontiguous/1` `use_module/1` `use_module/2` `set_prolog_flag/2` | Succeed and do nothing |

### Random choice

`select_uniform/3` and `select_weighted/4`. See [Random selection](#random-selection).

### Arithmetic functions

| Arity | Functions |
|---|---|
| Constants | `pi` `e` `inf` `infinite` `nan` `epsilon` `max_tagged_integer` |
| 1 | `-` `+` `abs` `sign` `sqrt` `exp` `log` `log2` `sin` `cos` `tan` `asin` `acos` `atan` `floor` `ceiling` `round` `truncate` `integer` `float` `float_integer_part` `float_fractional_part` `\` `msb` `succ` `factorial` |
| 2 | `+` `-` `*` `/` `//` `div` `mod` `rem` `min` `max` `**` `^` `atan2` `atan` `log` `<<` `>>` `/\` `\/` `xor` `gcd` `copysign` `choose` |

- `/` returns an integer when both arguments are integers and the division is exact. Otherwise it returns a float.
- `//` truncates toward zero. `div` floors.
- `**` returns a float for a negative integer exponent.
- `log(B, X)` is the logarithm of `X` in base `B`.
- `choose(N, K)` is the binomial coefficient.
- A one-character string evaluates to its character code. A one-element list evaluates to its element, so `[0'a]` is 97.
- Division by zero raises `evaluation error: division by zero`.

### Library predicates

The library is written in Prolog and loaded before every program. A program can replace any of these predicates by defining it.

| Group | Predicates |
|---|---|
| Membership | `member/2` `memberchk/2` |
| Building and splitting | `append/3` `append/2` `reverse/2` `flatten/2` `permutation/2` |
| Indexing | `nth0/3` `nth1/3` `last/2` |
| Selection | `select/3` `selectchk/3` `delete/3` `exclude/3` `include/3` `partition/4` |
| Sets | `subtract/3` `intersection/3` `union/3` `list_to_set/2` |
| Extremes | `max_list/2` `min_list/2` `max_member/2` `min_member/2` |
| Higher order | `maplist/2` `maplist/3` `maplist/4` `maplist/5` `foldl/4` `foldl/5` |
| Pairs | `pairs_keys_values/3` `pairs_keys/2` `pairs_values/2` |

The library also defines helper predicates whose names end in `_`, such as `reverse_/3`. Avoid those names in your programs.

## Question notation

`question.py` parses the notation. The REPL, `lm ask`, and `World.ask` accept it.

| Form | Meaning |
|---|---|
| `P(q)` | Probability of `q` |
| `P(q \| e1, not e2)` | Probability of `q` given that `e1` was observed true and `e2` false |
| `P(q \| do(x))` | Probability of `q` after an intervention that makes `x` true |
| `P(q \| do(not x))` | Probability of `q` after an intervention that makes `x` false |
| `P(q @ not x \| e)` | Counterfactual: the probability of `q` had `x` been false, given that `e` was observed |
| `P(q(X) \| e)` | Distribution over the answers `X` |
| `why P(q \| e)` | Probability with an explanation: the likeliest world, a proof, and levers |
| `sample P(q \| e)` | Monte Carlo estimate instead of exact inference |
| `sample 5000 P(q \| e)` | Monte Carlo with exactly 5000 samples |
| `?- goal.` | Plain Prolog query over deterministic predicates |

### Syntax rules

- `P(`, `Pr(` and `prob(` are the same. The wrapper is optional: `a | b` reads as `P(a | b)`.
- `why` and `explain` are the same prefix, in any letter case. `sample` takes an optional sample count.
- A trailing `.` is ignored.
- Use at most one `|` and at most one `@`. They split only at the top level, so a `|` inside a list is safe.
- `q` is any goal: an atom, a conjunction `(a, b)`, a disjunction `(a ; b)`, or a negation `not a`. `P(a, b)` means `P((a, b))`.
- Conditions after `|` are comma-separated. Each is a literal or `do(literal)`.
- A literal is a goal with any number of `not` or `\+` prefixes. Each prefix flips its truth value.
- The counterfactual part after `@` is a comma-separated list of literals. A `do(...)` wrapper there is allowed and has no extra effect.
- Interventions and counterfactual literals must be ground. Observed conditions can contain variables. A variable in a condition means "for some value".

```python
from logicalmachine import World

w = World.from_text("""
p(1).  p(2).
0.5::q(X) :- p(X).
""")
print(round(w.p("q(1) | q(_)"), 4))
for atom, est in w.ask("P(q(X), X > 1)").distribution:
    print(atom, est.p)
```

```
0.6667
q(2), 2 > 1 0.5
```

A distribution lists each ground instance of the whole goal with a probability above 0, from the most to the least likely.

### Parse errors

| Input | Error |
|---|---|
| `P(a \| b \| c)` | `use one '\|' in P(query \| conditions)` |
| `P(a @ b @ c)` | `use one '@' in P(query @ counterfactual \| conditions)` |
| `P()` | `empty query` |
| `P(a` | `unbalanced parentheses in P(...)` |
| `P(a(1) \| do(a(X)))` | `interventions must be ground: a(X)` |

### What conditions, interventions and counterfactuals compute

**Evidence.** `P(q | e)` is P(q and e) / P(e). If P(e) is 0, the question raises `InconsistentEvidence`.

**Intervention.** `do(x)` removes every clause for the ground atom `x` and makes `x` a fact. `do(not x)` removes every clause for `x` and leaves it false. Nothing else changes: the causes of `x` keep their probabilities, and `x` stops depending on them. An intervention on a deterministic predicate makes it probabilistic for that question.

**Intervention on an annotated disjunction.** An annotated disjunction is one variable with several values. `do(x)`, where `x` is one head of the disjunction, sets the whole variable: the other heads of the same ground instance can no longer be chosen. They can still be true through other rules. With `0.3::red; 0.5::green.` and `green :- paint.`, `P(green | do(red))` is `P(paint)`. `do(not x)` makes only `x` false. The other heads keep their own probabilities and are not renormalized.

```python
from logicalmachine import World

w = World.from_text("""
0.5::weather(sun); 0.3::weather(rain); 0.2::weather(snow).
0.9::wet :- weather(rain).
0.4::wet :- weather(snow).
""")
print(round(w.p("wet"), 4))
print(w.p("weather(sun) | do(weather(rain))"))
print(w.p("wet | do(weather(rain))"))
print(w.p("weather(rain) | do(not weather(sun))"))
```

```
0.35
0.0
0.9
0.3
```

**Counterfactual.** `P(q @ c | do(d), e)` builds two copies of the world that share every random choice. The evidence `e` is evaluated in the factual copy, which has the interventions `d`. The query `q` is evaluated in the counterfactual copy, which has the interventions `d` and `c`. The answer is P(q in the counterfactual copy | e in the factual copy).

```
$ lm ask -w alarm "P(calls(john) @ not burglary | burglary, calls(john))"
P(calls(john) @ not burglary | burglary, calls(john)) = 0.0549  █▎······················  5.5%
  almost certainly not · about 1 in 18
  exact inference · 8 random choices · 13 BDD nodes
```

## Python API

The package exports `World` and `Answer`.

```python
from logicalmachine import World, Answer
```

### World

```python
World(output=None, max_bdd_nodes=1_500_000, exact_time_budget=8.0, sample_time_budget=6.0)
```

| Parameter | Meaning |
|---|---|
| `output` | A function that receives text written by `write`, `format` and directive warnings. `None` writes to standard output. |
| `max_bdd_nodes` | The node budget for one exact question |
| `exact_time_budget` | Seconds allowed for grounding and compiling one exact question |
| `sample_time_budget` | Seconds allowed for an adaptive sampling run |

| Method | Returns | Notes |
|---|---|---|
| `World.from_text(text, **kw)` | `World` | Class method. `kw` goes to the constructor. |
| `World.load(*paths, **kw)` | `World` | Class method. Loads each path in order. Bare names resolve as in [Finding a world file](#finding-a-world-file). |
| `consult(path)` | `None` | Adds a file to the world |
| `consult_text(text, source="<text>")` | `None` | Adds program text. `source` appears in error messages. |
| `p(text)` | `float` | Probability. Wraps `text` in `P(...)` unless it starts with `P(`, `Pr(` or `prob(`. Use `ask` for `why` and `sample` questions. |
| `ask(question, method="auto", samples=None, seed=None)` | `Answer` | `question` is notation text or a `Question`. See [Methods](#methods). |
| `prob(query, given=(), do=(), cf=None, method="auto")` | `float` | The notation's parts as arguments. See below. |
| `explain(text)` | `Explanation` | Prefixes `why` when missing. Raises `ValueError: explanations need a ground query` for a query with variables. |
| `solve(goal, varnames=None, limit=None)` | iterator of `dict` | Runs a deterministic Prolog goal. Each item maps variable names to values. Names that start with `_` are left out. |
| `queries()` | `list[(atom, Estimate)]` | Answers the program's `query/1` facts, conditioned on its `evidence/1` and `evidence/2` facts |
| `descriptions()` | `list[(atom, str)]` | The program's `describe/2` facts |

`prob` takes the parts of a question as Python values:

- `query` is a string or a term.
- `given` is an iterable. Each item is a string such as `"alarm"` or `"not alarm"`, a term, or a `(goal, bool)` tuple.
- `do` and `cf` are a dict `{goal: bool}` or an iterable in the same form as `given`.

`ask`, `solve` and `queries` run on a thread with a 512 MiB stack and a recursion limit of 200,000, so deep recursion in a program does not crash Python. Under Pyodide they run on the calling thread.

```python
from logicalmachine import World

w = World.from_text("""
0.1::burglary.  0.2::earthquake.
0.9::alarm :- burglary.
0.3::alarm :- earthquake.
describe(alarm, "the alarm rings").
query(burglary).
evidence(alarm, true).
""")
print(round(w.p("burglary | alarm"), 4))
print(round(w.prob("burglary", given=["alarm"]), 4))
print(round(w.prob("alarm", do={"burglary": True}), 4))
print(round(w.prob("alarm", given=["alarm"], cf={"burglary": False}), 4))

a = w.ask("P(alarm | earthquake)")
print(a.p, a.estimate.method, a.estimate.choices_used)

a = w.ask("sample 5000 P(burglary | alarm)", seed=7)
print(round(a.p, 4), a.estimate.method, a.estimate.samples, a.estimate.accepted)
print(tuple(round(x, 4) for x in a.estimate.interval()))

e = w.explain("burglary | alarm")
print(round(e.story_share, 4), [(g.describe(), i) for g, i in e.world])
for lv in e.levers:
    print(lv.group.describe(), [(label, round(p, 4)) for label, p in lv.outcomes])

print(list(w.solve("member(X, [a, b])")))
print(w.ask("?- X is 2 + 3.").solutions)
print([(str(t), round(est.p, 4)) for t, est in w.queries()])
print(w.descriptions())
```

```
0.6266
0.6266
0.906
0.4149
0.36300000000000004 exact 4
0.6245 sampling 5000 711
(0.5889, 0.6601)
0.7947 [('0.1::burglary', 0), ('0.2::earthquake', None), ('0.9::alarm', 0)]
0.2::earthquake [('earthquake', 0.2562), ('not earthquake', 1.0)]
0.3::alarm [('alarm', 0.3382), ('not alarm', 1.0)]
0.9::alarm [('alarm', 0.6494), ('not alarm', 0.1)]
[{'X': a}, {'X': b}]
[{'X': 5}]
[('burglary', 0.6266)]
[(alarm, 'the alarm rings')]
```

### Methods

| `method` | Behavior |
|---|---|
| `"auto"` | Exact inference within `exact_time_budget` and `max_bdd_nodes`. If either runs out, the question is answered by sampling, and `Estimate.note` says `<reason>; switched to sampling`. |
| `"exact"` | Exact inference with no time limit. The node budget still applies. If it runs out, `BudgetExceeded` is raised. |
| `"sample"` | Rejection sampling. The `sample` prefix selects it too. |

Sampling draws one world at a time and keeps the worlds in which the evidence holds. With `samples` set, it draws exactly that many worlds. Without it, a probability question stops at the first of these:

- At least 2000 samples are drawn, more than 30 match the evidence, and the standard error is below 0.004.
- 1,000,000 samples are drawn.
- At least 100 samples are drawn and `sample_time_budget` seconds have passed.

A sampled distribution (a question with variables) draws up to 5000 samples, or stops when `sample_time_budget` runs out after at least 100 samples.

A `why` question whose exact inference runs out of budget returns a sampled estimate with no explanation. Its note ends in `too large to explain exactly, so this is a sampled estimate without a story`.

```python
from logicalmachine import World

src = "\n".join(f"0.5::c({i})." for i in range(20)) + """
n(N) :- between(0, 19, N).
any :- n(I), n(J), I < J, c(I), c(J), \\+ c(10).
"""
w = World.from_text(src, max_bdd_nodes=40)
est = w.ask("P(any)", samples=4000, seed=3).estimate
print(est.method, round(est.p, 3), est.note)
try:
    w.ask("P(any)", method="exact")
except Exception as err:
    print(type(err).__name__, err)
```

```
sampling 0.498 the BDD passed 40 nodes; switched to sampling
BudgetExceeded the BDD passed 40 nodes
```

The other budget messages are `grounding ran out of time` and `exact inference ran out of time`.

### Result types

`Answer` (`logicalmachine.world`). Exactly one of `estimate`, `distribution` and `solutions` is set. `explanation` is set for an answered `why` question.

| Field | Type | Set for |
|---|---|---|
| `question` | `Question` | Every answer |
| `estimate` | `Estimate` | A ground probability question |
| `distribution` | `list[(atom, Estimate)]` | A question with variables in the query |
| `explanation` | `Explanation` | A ground `why` question |
| `solutions` | `list[dict]` | A `?-` question |
| `p` | `float` | Property. Raises `ValueError` when `estimate` is `None`. |

`Estimate` (`logicalmachine.infer`):

| Field | Meaning |
|---|---|
| `p` | The probability |
| `method` | `"exact"` or `"sampling"` |
| `samples`, `accepted` | Worlds drawn, and worlds that matched the evidence. Sampling only. |
| `stderr` | Standard error. Sampling only. |
| `bdd_nodes`, `choices_used` | BDD size and the number of random choices it depends on. Exact only. |
| `note` | Why the method changed, or an empty string |
| `interval()` | 95% interval, p ± 1.96 × stderr, clipped to [0, 1]. `(p, p)` for exact answers. |

`Explanation` (`logicalmachine.infer`):

| Field | Meaning |
|---|---|
| `estimate` | The exact `Estimate` |
| `story_share` | P(story given the query and the evidence): how much of the answer the likeliest world explains |
| `world` | The decisive random choices in the likeliest world, as `(ChoiceGroup, option)`. `option` is the index of the chosen head, or `None` when no head was chosen. |
| `proof` | A `ProofNode` tree for the query in that world, or `None` |
| `reasons` | Plain sentences that explain the number over all possible worlds, not one story. For each observation, the hidden cause it moves most, with its chance before and after. Then the atoms the query depends on directly, with the answer if each turned out true or false. Empty for counterfactuals. |
| `levers` | Up to 8 `Lever` objects, largest swing first |
| `holds_in_best_world` | `False` when the query is impossible given the evidence. The story then explains why the query fails. |

`Lever`: `group` (`ChoiceGroup`), `outcomes` (list of `(label, P(query | evidence, that outcome))`), `prior` (list of `(label, P(outcome))`), and `swing`, the spread between the largest and smallest outcome.

`ProofNode`: `text`, `kind` (`"atom"`, `"choice"`, `"not"`, `"fact"`, or `"seen"`), and `children`. A `"choice"` node also has `chance` and `cause`, the condition under which the chance applies.

### Exceptions

| Exception | Module | Raised when |
|---|---|---|
| `PrologError` | `logicalmachine.builtins` | Base class for program errors: type, instantiation, evaluation, depth limit, `throw/1` |
| `ExistenceError` | `logicalmachine.engine` | A call to an undefined predicate. Subclass of `PrologError`. |
| `GroundingError` | `logicalmachine.engine` | A probabilistic clause breaks a grounding rule. Subclass of `PrologError`. |
| `NotStratified` | `logicalmachine.infer` | Negation through recursion. Subclass of `PrologError`. |
| `InconsistentEvidence` | `logicalmachine.infer` | The evidence has probability 0, or no sampled world matched it. Subclass of `PrologError`. |
| `ParseError` | `logicalmachine.parser` | Bad program text or bad notation. Not a `PrologError`. |
| `BudgetExceeded` | `logicalmachine.bdd` | An exact budget ran out with `method="exact"`. Not a `PrologError`. |

## Command line

```
lm [--version] [--no-color] <command> ...
```

`--no-color` goes before the command. Without it, output is colored when standard output is a terminal, `NO_COLOR` is unset, and `TERM` is not `dumb`. With no command, `lm` starts the REPL.

| Command | Arguments and flags | What it does |
|---|---|---|
| `repl` | `[worlds ...]` | Starts the interactive session with the named worlds loaded. Exits with code 1 if a world fails to load. |
| `ask` | `question`, `-w`/`--world WORLD` (repeatable), `--sample N`, `--seed SEED`, `--spread` | Answers one question, in notation or English. `--seed` applies only with `--sample`. `--spread` adds an 80% range from how well the world's numbers are known (see below). Exits with code 1 on an error. |
| `run` | `files ...` | Prints the answers to each file's `query/1` declarations, ProbLog style |
| `tour` | `world` | Loads a world and runs each of its `%% try:` questions |
| `worlds` | none | Lists the bundled worlds with their titles and descriptions |
| `numbers` | `world` | Lists every number the world's author wrote: its value, where it came from, what it is worth, and its file and line |
| `learn` | `model examples`, `-n`/`--iterations N` (default 200) | Fits the model's `t(...)` probabilities to the examples and prints the fitted clauses |
| `fermi` | `[estimate]`, `--list`, `--samples N` (default 10000), `--seed S` (default 0) | Runs a Fermi estimate. With `--list` or no estimate, lists the bundled estimates. |

### Examples

```
$ lm ask -w alarm "P(burglary | calls(john), calls(mary))"
P(burglary | calls(john), calls(mary)) = 0.2842  ██████▊·················  28.4%
  less likely than not · about 2 in 7
  exact inference · 8 random choices · 10 BDD nodes
```

```
$ lm ask -w alarm "P(calls(P) | burglary)"
P(calls(P) | burglary)
  calls(john)  0.8490  ████████████████▉···
  calls(mary)  0.6586  █████████████▏······
```

```
$ lm ask -w alarm --sample 20000 --seed 1 "P(burglary | calls(mary))"
P(burglary | calls(mary)) = 0.069 ±0.032  █▋······················  6.9%
  almost certainly not · about 1 in 14
  Monte Carlo · 246 of 20,000 samples matched the evidence · 95% interval 0.037–0.101
```

```
$ lm ask -w alarm "?- neighbour(N, P, _)."
N = john, P = 0.9
N = mary, P = 0.7
```

A `?-` question with no variables prints `true.` or `false.`

```
$ lm ask -w alarm "why P(burglary | calls(mary))"
P(burglary | calls(mary)) = 0.0561  █▎······················  5.6%
  almost certainly not · about 1 in 18
  exact inference · 6 random choices · 8 BDD nodes

in plain words  (over every way things can go, not one story)
  Before what you told me, the chance that there is a burglary was 0.1%.
  You told me mary calls, so the chance that the alarm goes off goes from 0.25% to 15%.

the likeliest single version  (one of many; it alone is 99.7% of the chance; ✓ happened, ✗ did not)
  ✓ burglary   chance 0.001
  ✓ alarm   chance 0.94  (when burglary, not earthquake)
  ✓ calls(mary)   chance 0.7  (when neighbour(mary, 0.7, 0.01), alarm)
  ✗ not earthquake

the proof in that version  (each line holds because the lines indented under it hold; ⚄ is a chance that came through)
  burglary
  └─ ⚄ burglary  (0.1% chance)

levers  (what the answer becomes if you found out this one thing; bigger swing, more worth knowing)
  swing 0.37  calls(mary)  (when neighbour(mary, 0.7, 0.01), not alarm)
      yes → 0.001   no → 0.374
  swing 0.08  calls(mary)  (when neighbour(mary, 0.7, 0.01), alarm)
      yes → 0.075   no → 0.000
  swing 0.06  alarm  (when burglary, not earthquake)
      yes → 0.059   no → 0.001
  swing 0.05  earthquake
      yes → 0.003   no → 0.058
```

`lm run` prints each query right-aligned, a tab, and the probability to 8 significant digits:

```
$ lm run alarm
  burglary:	0.28417184
earthquake:	0.17606684
```

A file without `query/1` declarations prints `<file>: no query/1 declarations`.

```
$ lm ask -w alarm "P(zzz)"
error: unknown procedure zzz/0
```

### REPL input

The REPL reads one line at a time and sorts it by these rules, in this order:

1. A line that starts with `:` is a [REPL command](#repl-commands).
2. A line in notation is a question. Notation is text that starts with `?-`, with `P(`, `Pr(` or `prob(`, or with `why`, `explain` or `sample` and contains `(`.
3. A line that ends with `.` and does not start with a question word is program text. The REPL adds it to the current world and prints `ok.` The question words are `what how will is are why who which would if does do can could should`.
4. Any other line is an English question.

A line that starts like a clause (`0.3::` or `name(...) :-`) and does not end with `.` starts a multi-line clause. The REPL keeps reading until a line ends with `.`. After each probability answer, the REPL prints the time taken.

### REPL commands

| Command | Effect |
|---|---|
| `:load <world or file> ...`, `:l` | Loads one or more worlds into the current session |
| `:worlds` | Lists the bundled worlds |
| `:try` | Lists the `%% try:` questions of the loaded worlds |
| `:tour` | Runs every `%% try:` question of the loaded worlds |
| `:reset` | Starts a new, empty world |
| `:fermi <name or file>` | Runs a Fermi estimate with the default settings |
| `:help`, `:h` | Prints the help text |
| `:quit`, `:q`, `:exit` | Leaves the REPL. End of input and Ctrl-C also leave. |

An unknown command prints `unknown command :<name>; try :help`. This session was run with input piped in, so the typed lines do not appear:

```
$ printf '0.3::rain.\n0.8::wet :-\n    rain.\nP(wet)\n:try\n:load alarm\n:try\n:nope\n:reset\nP(rain)\n:quit\n' | lm --no-color repl

  ╦  ╔═╗╔═╗╦╔═╗╔═╗╦    ╔╦╗╔═╗╔═╗╦ ╦╦╔╗╔╔═╗
  ║  ║ ║║ ╦║║  ╠═╣║    ║║║╠═╣║  ╠═╣║║║║║╣
  ╩═╝╚═╝╚═╝╩╚═╝╩ ╩╩═╝  ╩ ╩╩ ╩╚═╝╩ ╩╩╝╚╝╚═╝
  a world model with no weights · v0.1.0

  no world loaded yet. try  :load commute   or  :worlds   or  :help

?> ok.
?>    ok.
?> P(wet) = 0.2400 (= 6/25)  █████▊··················  24.0%
  probably not · 24 in 100
  exact inference · 2 random choices · 4 BDD nodes
  0 ms
?> ?> loaded Burglary, earthquake and the alarm  (alarm.lm)
  Judea Pearl's classic Bayesian network, where a house alarm can be set off by a burglar or an earthquake and two neighbours may call you about it.
?>   P(burglary | calls(john), calls(mary))
  P(burglary | calls(john), calls(mary), earthquake)
  why P(burglary | calls(mary))
  P(calls(P) | burglary)
  P(calls(mary) | do(alarm))
  P(calls(john) @ not burglary | burglary, calls(john))
?> unknown command :nope; try :help
?> cleared.
?> error: unknown procedure rain/0
?> 
```

## Learning data

`lm learn MODEL EXAMPLES` fits every `t(...)` probability in `MODEL` to the observations in `EXAMPLES` by expectation maximization. The same code is available in Python as `logicalmachine.learn`.

### Example file format

- A line of three or more dashes (`---`) separates two examples.
- Each example is one observed world, written as clauses. Each clause is one literal.
- Atoms that an example does not mention are unobserved.
- Identical examples are counted once and weighted by how often they occur.

| Literal | Meaning |
|---|---|
| `fever.` | Observed true |
| `not fever.` or `\+ fever.` | Observed false |
| `evidence(fever).` | Observed true |
| `evidence(fever, true).` and `evidence(fever, false).` | Observed true or false. Any other second argument is a parse error. |

```
% one patient per block; flu is never observed
not fever.
not cough.
fatigue.
---
not fever.
cough.
not fatigue.
```

### Running it

```
$ lm learn examples/learning/model.lm examples/learning/patients.txt
2000 examples · stopped after 200 EM iterations · log-likelihood -4082.52 → -3398.82
0.2117::flu.
0.7743::fever :- flu.
0.05329::fever :- \+ flu.
0.6993::cough :- flu.
0.2092::cough :- \+ flu.
0.8867::fatigue :- flu.
0.3111::fatigue :- \+ flu.
```

The summary says `converged` when the last two log-likelihoods differ by less than 1e-6, and `stopped` otherwise. The fitted clauses print with 4 significant digits.

### Python functions

| Function | Notes |
|---|---|
| `parse_examples(text, source="<examples>")` | Returns a list of examples. Each example is a list of `(atom, bool)`. |
| `learn(world, examples, iterations=100, tol=1e-7)` | Updates the world's probabilities in place. Stops early when the log-likelihood changes by less than `tol`. Returns a `LearnResult`. |
| `learned_clauses(world)` | The learnable clauses with their fitted probabilities, as source text |

`LearnResult` has `iterations`, `log_likelihood` (one value per iteration), `params`, `examples`, and the property `converged`. The Python default is 100 iterations. The command-line default is 200.

## English questions

English is read by the `reader` package in this repository (`../reader/`), a rule-based reader with no trained model. It was chosen by benchmark score from three competing designs, and its numbers are in `reader/RESULTS.md`. The REPL and `lm ask` send it every line that is not notation or program text, and print how they read it:

```
$ lm ask -w alarm "what's the chance of a burglary if mary calls?"
I read that as: P(burglary | calls(mary))
P(burglary | calls(mary)) = 0.0561  █▎······················  5.6%
  almost certainly not · about 1 in 18
  exact inference · 6 random choices · 8 BDD nodes
```

The reader needs no phrases from the world's author. It builds its vocabulary from the world itself: predicate names (`went_to_bed_late` reads as "went to bed late"), argument values, and `describe/2` phrases when there are any. A shared English layer adds word forms, typo repair toward the world's words, chat-speak ("gonna", "whats"), WordNet synonyms, and a small table of everyday paraphrases (pour and rain, tardy and late).

### Sentence shapes

| Shape | Example | Reads as |
|---|---|---|
| Probability | "what's the chance it rains given the grass is wet?" | `P(rain \| wet_grass)` |
| Statements, then a question | "the grass is wet. did it rain?" | `P(rain \| wet_grass)` |
| Counterfactual | "would the grass be wet had the sprinkler been off?" | `P(wet_grass @ not sprinkler \| wet_grass, sprinkler)` |
| Why | "why is the grass wet if it rains?" | `why P(wet_grass \| rain)` |
| Who or which | "who is sick?" | `P(sick(X))` |
| A person acting, unmarked | "will the grass be wet if I turn on the sprinkler?" | both `P(wet_grass \| sprinkler)` and `P(wet_grass \| do(sprinkler))` |

The examples use the bundled `sprinkler` world and a two-person `sick(X)` world. Every reading in the table was produced by `nl.translate`.

The reading rules:

- Plain conditions about the world are observations: "given that it rains", "when it rains", "if the train is delayed".
- An agent acting or a hypothetical choice is an intervention, `do()`: "what if I ...", "if I make sure ...", "suppose I ...", "should I ...", "if we prevent ...".
- "If I X" with a person as the subject and nothing else to settle it is ambiguous between finding out X and making X happen. The reader returns both readings. The REPL asks which you meant when their answers differ, and `lm ask` prints both.
- "Given that I X" and "knowing that I X" are observations.
- "had", "would have", "if only" and "if ... hadn't" make a counterfactual. Its evidence is what the sentence states.
- Text that contains `|` or `do(`, or that looks like notation, is parsed as notation.

When the reader cannot place a question, it says so instead of guessing, and lists the words it did not know. "what is the meaning of life?" gives `I could not map that to anything in this world; I don't know: meaning, life`.

Known gaps, from the benchmark's legacy cases: a `why` with no condition ("why is the grass wet?") is not read; "unless" is ignored; a two-part target ("will john and mary call") reads only the first part; "turn on" after "we" or "I" gives both readings instead of `do()` only; and "how do I get to work if it rains?" is misread as `P(late | rain)` in the `commute` world.

### Writing `describe/2` facts

`describe/2` facts are optional. They add phrases the reader would not find from the predicate name:

```prolog
describe(alarm, "the alarm goes off").
describe(calls(P), "P calls").
describe(sick(X), "X is sick").
```

- Write the phrase as a plain statement in the present tense: "the alarm rings", not "will the alarm ring".
- A capitalized word that is also a variable of the atom is a slot, filled from a constant in the question. The reader also names an open slot in a who or which question after it, so `describe(take(M), ...)` makes the reading `P(take(M) | rain)`.

### Python

`nl.translate(text, world)` returns a `Translation`, or `None` for empty text or a world with nothing to read. `Translation.question` is the `Question`, or `None` when the text could not be read, in which case `problem` says why. `as_action` holds the intervention reading of an ambiguous question. `notation()` returns the notation text, and `trace()` returns one line per matched clause.

```python
from logicalmachine import World
from logicalmachine import nl

w = World.load("sprinkler")
print(nl.translate("what's the chance it rains given the grass is wet?", w))
```

```
I read that as: P(rain | wet_grass)
  pattern: frame
  obs: 'the grass is wet' -> wet_grass (1.04)
  asked: '<qp> it rains' -> rain (1.00)
```

## Fermi estimates

`fermi.py` is a separate language for continuous, uncertain quantities, answered by Monte Carlo sampling. It does not share syntax with world files. The module docstring at the top of `logicalmachine/fermi.py` is its full reference. In summary:

| Element | Syntax |
|---|---|
| Comment | `# ...` |
| Definition | `name = expr`. Each name can be defined once. |
| Report | A bare expression, reported under its own text |
| Probability | `P(condition)`, with a Monte Carlo standard error |
| Numbers | `2.7M`, `3k`, `1.5B`, `2T`, `15%`, `1e-3` |
| Operators | `+ - * / ^`, comparisons `< <= > >= == !=`, and `not`, `and`, `or` |
| 90% interval | `a to b`: lognormal when both ends are positive, normal otherwise |
| Distributions | `normal(mean, sd)`, `lognormal(p5, p95)`, `uniform(a, b)`, `beta(alpha, beta)`, `poisson(lambda)`, `bernoulli(p)`, `triangular(low, mode, high)` |
| Functions | `min`, `max`, `log`, `log10`, `exp`, `sqrt`, `abs`, `mean`, `median`, `sd`, `quantile(x, q)` |

A named quantity is drawn once and shared by every reference. Each distribution written in an expression draws fresh samples. Bundled estimates live in `logicalmachine/estimates/*.fermi`.

```
$ lm fermi --list
  airborne                 How many people are in an airplane right now?
  connection               Will I make a 60-minute flight connection?  A yes/no question answered with P().
  drake                    The Drake equation: how many detectable civilizations are in the Milky Way?
  piano_tuners             How many piano tuners work in Chicago?  The classic Fermi problem.
  startup_arr              Will a seed-stage B2B startup reach $1M ARR within 24 months?
```

With `small.fermi` containing these lines:

```
trips = 2 to 5
cost = 3 to 8
total = trips * cost
P(total > 30)
```

```
$ lm --no-color fermi small.fermi
10,000 samples, seed 0
                 median      mean     90% interval      distribution
trips              3.16      3.29       [2.01, 5]       ▂▃▅▆██████▇▆▅▅▃▃▃▂▂▂▁▁▁▁
cost               4.88      5.13     [3.05, 7.99]      ▂▃▅▆█████▆▆▅▄▄▃▂▂▂▁▁▁▁▁▁
total              15.4      16.9     [8.05, 30.5]      ▃▅▇████▇▆▅▄▄▃▃▂▂▂▁▁▁▁▁▁▁
P(total > 30)  = 5.4%  +/- 0.23% MC std error (537/10,000 draws)

What drives total  (Spearman rank correlation, share of squared correlation)
  cost   +0.71    53%  ███████████
  trips  +0.67    47%  █████████
```

In Python, `fermi.evaluate(text, samples=10000, seed=0)` returns a `Report`, and `fermi.render(report, color=None, ascii=False)` formats it.

## Limits

Each limit below was checked by running the program shown. The error is the exception class and message that `World.ask` raised. The command line prints the same message after `error: `.

The runs used this helper, with the program as the first argument and the question as the second:

```bash
lim() { python3 -c "
from logicalmachine import World
try:
    w = World.from_text('''$1''')
    print(w.ask('''$2''').estimate)
except Exception as e:
    print(type(e).__name__ + ': ' + str(e))
"; }
```

### Probabilistic clauses must be ground when used

The grounder needs every variable of a probabilistic clause bound by the time it uses the clause. Bind the variables in the body, for example with a domain predicate such as `person(X)`, or ask about a ground atom.

| Program | Question | Error |
|---|---|---|
| `0.5::q(X).` `r :- q(_).` | `P(r)` | `GroundingError: probabilistic clause at <text>:1 is not ground when used: q(__236). Bind its variables in the body (e.g. person(X)) or query a ground atom.` |
| `0.5::c.` `h(X) :- c.` `g :- h(_).` | `P(g)` | `GroundingError: h(__236) is not ground after proving its body (<text>:2); probabilistic rules must bind every head variable` |
| `h(X) :- select_uniform(_, [a, b], X).` | `P(h(a))` | `GroundingError: select_uniform: the id and the value list must be ground: select_uniform(__236, [a, b], a)` |

`0.5::p(X).` by itself is fine when you ask about a ground atom such as `P(p(a))`.

### Control over probabilistic goals

Inside a probabilistic predicate, these constructs work only on deterministic goals.

| Construct | Program | Question | Error |
|---|---|---|---|
| Cut | `0.5::c.` `h :- c, !.` | `P(h)` | `GroundingError: cut (!) is not allowed in probabilistic clauses` |
| `findall` | `0.5::c(1). 0.5::c(2).` `n(N) :- findall(X, c(X), L), length(L, N).` | `P(n(1))` | `GroundingError: findall/3 over a probabilistic goal is not supported: findall(X, c(X), L)` |
| Aggregates | `0.5::c(1). 0.5::c(2).` `n(N) :- aggregate_all(count, c(_), N).` | `P(n(1))` | `GroundingError: aggregate_all/3 over a probabilistic goal is not supported: aggregate_all(count, c(__236), 1)` |
| If-then-else | `0.5::c. 0.5::d.` `h :- (c -> d ; true).` | `P(h)` | `GroundingError: the condition of if-then-else must be deterministic: c` |

`forall/2`, `bagof/3`, `setof/3`, `once/1` and `ignore/1` raise the same `<name> over a probabilistic goal is not supported` error. A soft-cut `*->` raises the if-then-else error. An if-then-else whose condition is deterministic can have probabilistic branches. Negation (`\+`, `not`) over a probabilistic goal is supported.

### Negation must be stratified

A probabilistic atom cannot depend on its own negation.

| Program | Question | Error |
|---|---|---|
| `0.5::c.` `a :- c, \+ b.` `b :- c, \+ a.` | `P(a)` | `NotStratified: negation through recursion: b depends negatively on a` |

Deterministic predicates do not get this check. A negative loop between them recurses until the depth limit:

| Program | Question | Error |
|---|---|---|
| `p :- \+ q.` `q :- \+ p.` | `?- p.` | `PrologError: depth limit (40,000) exceeded; is there an infinite recursion? A predicate that recurses through a cycle needs a ':- table name/arity.' declaration` |

### Deep deterministic recursion is slow

Substitutions are immutable dictionaries that are copied on every binding, so the cost of a deterministic recursion grows with the square of its depth. A counting loop of 2,000 steps takes a fraction of a second, and one of 15,000 steps takes about 20 seconds. Built-ins such as `numlist/3`, `length/2`, and `sum_list/2` run in Python and do not have this cost.

### Unsupported syntax and built-ins

| Program | Question | Error |
|---|---|---|
| `greeting --> [hello].` | any | `PrologError: <text>:1: DCG rules (-->) are not supported` |
| `h :- throw(oops).` | `?- h.` | `PrologError: uncaught exception: oops` |

There is no `op/3`, no `assert` or `retract`, and no `{...}` dict syntax.

`=/2` uses the occurs check, so `?- X = f(X).` fails. Head unification does not use it, so a clause such as `p(X, f(X)).` called as `?- p(Y, Y).` builds a cyclic term, and the question fails with a Python `RecursionError`.

### Probabilistic predicates cannot be solved as Prolog

| Program | Question | Error |
|---|---|---|
| `0.5::c.` | `?- c.` | `PrologError: c/0 is probabilistic; ask for its probability with P(c) instead of solving it` |

A directive that calls a probabilistic predicate prints the same message as a load warning.

### Probability values

| Program | Question | Error |
|---|---|---|
| `0.6::a; 0.6::b.` | `P(a)` | `GroundingError: probabilities of an annotated disjunction sum to 1.2 > 1 at <text>:1` |
| `1.5::a.` | `P(a)` | `GroundingError: probability 1.5 out of range at <text>:1` |
| `0.5::a; b.` | any | `PrologError: <text>:1: every head of an annotated disjunction needs a probability` |

These checks run when a clause is first used, except the last one, which runs at load time.

### Program structure

| Program | Question | Error |
|---|---|---|
| `atom(x).` | any | `PrologError: <text>:1: cannot redefine built-in atom/1` |
| `X :- true.` | any | `PrologError: <text>:1: clause head is a variable` |
| `0.5::a.` | `P(b)` | `ExistenceError: unknown procedure b/0` |

### Questions

| Program | Question | Error |
|---|---|---|
| `0.5::a.` | `P(a \| a, not a)` | `InconsistentEvidence: the evidence is impossible in this world model (probability 0)` |
| `0.5::a(1).` | `P(a(1) \| do(a(X)))` | `ParseError: interventions must be ground: a(X)` |

Sampling reports impossible evidence as `none of <N> sampled worlds matched the evidence; it is very unlikely or impossible`. `World.explain` on a query with variables raises `ValueError: explanations need a ground query`.

### Learning

`lm learn` with a model that has no `t(...)` probability prints a Python traceback that ends in this line, and exits with code 1:

```
ValueError: the program has no learnable probabilities; write them as t(0.5)::fact.
```

An example that the model cannot produce raises `InconsistentEvidence: an example is impossible under the model's structure: <literals>`.
