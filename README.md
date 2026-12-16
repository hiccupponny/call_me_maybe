*This project has been created as part of the 42 curriculum by nkot.*

# call me maybe

Function calling with a small LLM: natural-language questions in,
validated JSON function calls out, guaranteed by constrained decoding.

---

## Description

Given a question like *"What is the sum of 2 and 3?"* and a list of
available functions, the program does **not** answer `5`. Instead it
decides **which function to call** and **with which arguments**:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

The model used is **Qwen/Qwen3-0.6B**, a small 0.6B-parameter LLM.
On its own it is unreliable at producing structured output: asked to
answer in JSON, it writes prose, lists options, repeats itself or
answers the question directly. This project solves that with
**constrained decoding**: at every generation step, tokens that would
break the JSON structure or the expected type are forbidden, so the
output is always valid JSON that matches the function definitions.

Analogy: a call-center operator (the model) understands what the
caller wants, and our program is the form with fixed boxes; the
operator may only write allowed values in each box.

### Input / output

```
data/input/functions_definition.json    (available functions)
data/input/function_calling_tests.json  (questions)
            │
            ▼
   program + Qwen3-0.6B (via llm_sdk)
            │
            ▼
data/output/function_calls.json         (one function call per question)
```

---

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- ~2 GB free disk space (the model is downloaded on first run, ~1.5 GB)

### Installation

```bash
make install        # or: uv sync
```

### Run

```bash
make run            # or: uv run python -m src
```

With custom paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

> Output file name follows the Central update of 7 December 2026:
> `data/output/function_calls.json` (previously
> `function_calling_results.json`).

The output folder is created automatically if it does not exist.

### Other Makefile rules

| Rule | What it does |
|---|---|
| `make install` | install dependencies with uv |
| `make run` | run the program |
| `make debug` | run the program under `pdb` |
| `make lint` | `flake8 .` + `mypy .` with the flags required by the subject |
| `make lint-strict` | `flake8 .` + `mypy . --strict` |
| `make clean` | remove `__pycache__`, `.mypy_cache` and other caches |


---

## Algorithm explanation

![constrained decoding](docs/constrained_decoding.svg)
### 1. Prompt

For every question, the program builds one text for the model:

```
<|im_start|>system
Convert the request into a function call. Copy argument values exactly as written in the request.

Available functions:
fn_add_numbers(a: number, b: number): Add two numbers together...
...
<|im_end|>
<|im_start|>user
What is the sum of 2 and 3?<|im_end|>
<|im_start|>assistant
<think>

</think>
```

The prompt uses Qwen's chat format (ChatML), written as plain text by
the program (no `apply_chat_template`). The empty `<think>` block tells
Qwen3 to answer directly. With the chat format the model copies values
(file paths, quotes) much more reliably than with a plain-text prompt.

The model only understands token ids, so this text is encoded with
`llm_sdk` (`encode`) into a list of token ids.

### 2. One generation step

```
token ids ──▶ model ──▶ 151 936 scores (logits), one per vocab token
                              │
                              ▼
               MASK: score = -inf for every forbidden token
                              │
                              ▼
               pick the highest remaining score (greedy)
                              │
                              ▼
               append the chosen token id, repeat
```

- The position of a score in the logits list **is** the token id.
- The vocabulary file (`vocab.json`, via `get_path_to_vocab_file()`)
  is inverted into `token id -> text`, so the mask can check the text
  of every candidate token. Byte-level markers are converted once:
  `Ġ` → space, `Ċ` → newline.
- Forbidden tokens get `-inf`, so `max()` can only pick an allowed one.
  The scores of allowed tokens are not changed: **the model still
  makes the choice**, the mask only removes impossible options.

### 3. What the program writes vs. what the model writes

| Part of the answer | Written by |
|---|---|
| `{`, `}`, keys, commas, parameter names | the program (always the same) |
| `"prompt"` value | the program (copied from the input) |
| function name | **the model**, with the name mask |
| parameter values | **the model**, with a mask per type |

Before each value the program builds the JSON written so far, for
example `{"name": "fn_add_numbers", "parameters": {"a": `, and gives
it to the model together with the prompt. The model then only has to
produce the value.

### 4. Masks

| What | Allowed tokens | Stops when |
|---|---|---|
| function name | tokens that keep the text a prefix of one of the function names | the text equals a full function name |
| `number` | digits, `.`, `-` (leading space ignored) | the model picks `,` or `}` (only after at least one character) |
| `string` | anything without a newline and without an unescaped `"` (`\"` is allowed) | the model picks any token starting with `"` (`"`, `",`, `"}`) |
| `boolean` | tokens that keep the text a prefix of `true` / `false` | the word is complete |


The string value written by the model is JSON-escaped (`\\`, `\"`),
so it is decoded with `json.loads` before being stored. When the
results are written with `json.dump`, they are escaped exactly once.


---

## Design decisions


- **pydantic for all classes** (`ValidParameters`, `PromtsInput`,
  `Decoder`), as required by the subject. Input files are validated on
  load, so a wrong structure gives a clear error instead of a crash
  later.
- **`Decoder` holds the model**, which is created only once
  (`Small_LLM_Model()` loads ~1.5 GB) and passed in
  (`arbitrary_types_allowed=True`).
- **Vocabulary as `@cached_property`**: built from `vocab.json` on first
  use and reused for every step and every question.
- **JSON skeleton written by the program, values by the model**: the
  structure is always the same, so there is nothing for the model to
  guess there.
- **Greedy decoding** (always the highest score): the result is the
  same on every run.
- **The LLM chooses the function**: the name mask only restricts the
  output to existing names; which one is picked depends on the model's
  scores, not on keywords or heuristics. If a question matches no
  function, the model still picks the closest one and the program does
  not crash.
- **Step limits computed from data** (e.g. the longest function name),
  not hardcoded, so other input files also work.
- **Errors handled gracefully**: missing files, invalid JSON, wrong
  structure and empty function lists end with a clear message, without
  a traceback.
- **torch** appears in `pyproject.toml` only because `llm_sdk` needs it;
  it is pinned to the CPU build on Linux to avoid downloading CUDA.
  The project code in `src/` never imports torch, transformers or
  huggingface directly.

---


## Challenges faced


- **Tokens are not words.** `fn_add_numbers` is several tokens
  (`fn`, `_add`, `_numbers`), so the name mask works on prefixes, step by
  step.
- **Model output without a mask** was prose, repetitions and invented
  questions. This showed why constrained decoding is needed.
- **Strings did not stop.** The model closes a string with tokens like
  `",` or `"}`, not with a bare `"`. Allowing only `"` made it continue
  until the step limit. Fixed by treating every token that starts with
  `"` as the end of the string.
- **Double escaping.** The model writes JSON-escaped text (`\\s`);
  storing it as-is and dumping it again produced `\\\\s`. Fixed with
  `json.loads` on the generated value.
- **Numbers that never end.** Without stop tokens the number mask
  forced the model to write digits until the limit. Fixed by allowing
  `,` / `}` once the number has at least one character.
- **Environment**: limited disk space on the school computer (torch +
  model), solved with the CPU-only torch build and cleaning caches.

---

## Performance analysis

| Set | Function choice | Full call correct | Time (school PC, CPU) |
|---|---|---|---|
| public (`data/input`, 11 questions) | 11/11 | 9/11 | ~2-3 min |
| private (moulinette, 11 questions) | 11/11 | 11/11 | 2 min 46 s |

- **Reliability**: the output is always valid JSON: the structure is
  written by the program, values are constrained by type.
- **Speed**: one model call per generated token; the model re-reads the
  whole prompt each time (no cache in `llm_sdk`).
- **Accuracy limits**: the two public mistakes are regex questions: the
  model has to invent a pattern instead of copying it.

## Testing strategy

- Public set in `data/input/` (11 questions), checked by hand.
- Private set from the moulinette: `prepare_exercises --set private`,
  then `grade_student_answers` (it runs the functions and compares
  results).
- Error cases: missing file, no read permission, directory instead of
  a file, invalid JSON, wrong structure, empty function list.
- Several runs on the same input give identical output (greedy).
- `make lint`: flake8 and mypy without errors.


## Example usage

```bash
$ uv run python -m src

$ cat data/output/function_calls.json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {
      "name": "shrek"
    }
  },
  ...
]
```

Error example:

```bash
$ uv run python -m src --input missing.json
Error: file not found: missing.json
```

---

## Project structure

```
.
├── Makefile
├── README.md
├── pyproject.toml / uv.lock   dependencies (uv)
├── llm_sdk/                   provided wrapper around Qwen3-0.6B
├── data/input/                example input files
└── src/
    ├── __main__.py            command line arguments, input checks, main loop, saving
    ├── models.py              pydantic models for the input files
    ├── data_loader.py         read input JSON, write output JSON
    └── decoder.py             Decoder: vocab, prompt and another decoding methods
```



## Resources

- [Qwen/Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [LLM Tokens](https://www.geeksforgeeks.org/artificial-intelligence/tokens-and-context-windows-in-llms/)
- [pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Python `json` module](https://docs.python.org/3/library/json.html)
- [Python `re` module (regular expressions)](https://docs.python.org/3/library/re.html)
- [JSON specification](https://www.json.org/)



### How AI was used


- As a **mentor/tutor**: explaining concepts step by step.
- **Debugging help** with environment issues (disk space, uv, CPU-only
  torch).
- Generate **tests** for different cases
- README skeleton, SVG picture
- Docsstrings and fixing mypy/flake8 issues.