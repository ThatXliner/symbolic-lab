# Brief for paraphrase writers

You are writing test data for a benchmark of English readers. A reader takes an English question about a small probabilistic world model and must produce the question in a formal notation. Your English sentences are the inputs; the notation is the answer key. Nobody will tune a reader to your exact output, so write the way real people ask, not the way a parser would like.

## Inputs

- `reader/bench/menus/<world>.json`: the questions for each world. Each has an `id`, a `kind`, and a `gold` notation. Questions of kind `do` also have an `observe_form`.
- `reader/bench/worlds/<world>.lm`, `logicalmachine/examples/drafted/sourdough.lm`, or `logicalmachine/logicalmachine/worlds/<world>.lm`: the world itself. Read its comments and `describe` facts to learn what each atom means in plain words. `reader/bench/worlds.json` maps each world to its file.

## The notation

- `P(a)`: how likely is a.
- `P(a | b, not c)`: how likely is a, given that we observe b and observe that c is false.
- `P(a | do(b))`: how likely is a if someone makes b happen (an intervention). `do(not b)` means making b not happen.
- `P(a @ not b | a, b)`: a counterfactual. We know a and b both happened. Had b not happened, would a have happened?
- `P(pred(X) | b)`: a distribution. Which value of X, and how likely is each? For example `P(take(X) | rain)` asks how I get to work if it rains.
- `why P(a | b)`: asks for an explanation of the answer, as in "why would a happen if b?"

## What to write

For every question in your assigned worlds, write the number of paraphrases your assignment says, each on its own JSONL line in `reader/bench/data/<writer>/<world>.jsonl`:

```json
{"id": "commute-07", "utterance": "will i be late if it rains tomorrow?", "reading": "gold", "tags": ["casual"]}
```

`reading` says which notation your sentence means:
- `"gold"`: exactly the menu's `gold`.
- For questions of kind `do` only, you may also write sentences that mean the `observe_form` (`"reading": "observe"`), or sentences that are genuinely ambiguous between them (`"reading": "both"`). See the rules below. Aim for a mix: mostly `gold`, some `both`, a few `observe`.

`tags` is a list chosen from: `casual`, `formal`, `terse`, `verbose`, `typo` (contains a misspelling or chat-speak), `synonym` (uses words that do not appear in the predicate names, for example "pours" for `rain`, "tardy" for `late`), `negation`, `question-word` (who, which, how, what), `statement-first` (facts stated before the question, as separate sentences).

## Reading rules (these define the answer key)

- Plain conditions about the world are observations: "given that it rains", "when it rains", "if the train is delayed", "we saw that ...".
- An agent acting, or a hypothetical about a choice, is `do()`: "what if I ...", "if I make sure ...", "suppose I ...", "should I ...", "if we force ...", "what happens if I decide to ...".
- "If I X" with a person as the subject and nothing else to settle it ("will I be late if I take the car?") is ambiguous between observing and acting. Mark it `"both"`.
- "Given that I X" or "knowing that I X" is an observation (`"observe"`).
- A counterfactual uses "had", "would have", "if only", "if ... hadn't". Its sentence must state the facts that are its evidence. For `P(late @ not rain | late, rain)`, say that it rained and I was late, then ask whether I would have been late had it not rained. Do not leave the facts implicit.
- A distribution question asks which value: "how will I get to work if it rains", "which route", "who is likely to be infected on day 3".
- Negated atoms (`not x`) must be expressed as a negation or an antonym in English.

## Style

Vary sentence shape, length, and vocabulary across paraphrases of the same question. Use synonyms the world's author did not write. Make about one in six sentences casual with a typo or chat-speak ("gonna", "prob", "wat", "teh"). Do not copy predicate names with underscores; say them the way a person would. Do not write anything that is not a question about the world.

When a menu question is nonsensical as English (an odd combination), still write the most natural sentence that means it.

Finish by checking that every line parses as JSON and that every `id` exists in the menu.
