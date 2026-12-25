# Preprocessing

Preprocessing modifies code text before lexical, semantic, or code-aware scoring runs.

## Parameter

- `preprocess_mode`
- `code_language` in comparison APIs, or `language` when calling `preprocess_code(...)` directly

## Supported Modes

- `raw`
  Converts CRLF and CR to LF. Keeps leading spaces, indentation, trailing spaces,
  blank lines and the final newline. It operates on decoded source text.
- `trimmed`
  Converts line endings to LF, strips trailing whitespace from each line and
  trims both ends of the entire snippet. Interior blank lines remain.
- `none`
  The legacy default for built-in methods and algorithm modules. It performs
  the same cleanup as `trimmed` and keeps existing benchmark identities stable.
- `normalize`
  Normalizes newlines, trims trailing whitespace, and removes blank lines.
- `basic`
  Removes block comments, removes line comments, drops blank lines, and collapses repeated whitespace.
- `advanced`
  Applies `basic`, strips import-like lines, normalizes string/number literals, canonicalizes identifiers, and collapses whitespace.

## What It Changes

- `/* ... */` block comments are removed for C-like languages.
- `// ...` line comments are removed for C-like languages.
- Lua `--[[ ... ]]` block comments and `-- ...` line comments are removed for Lua.
- `# ...` comments are removed for the generic path and non-Lua language hints, except common C/C++/C# preprocessor directives such as `#include`, `#define`, `#region`, and `#nullable`.
- Comment markers inside quoted string literals are preserved.
- Import-like lines (`import`, `from ... import`, `package`, `#include`, `#import`, `using`, `use`, `require`, `include`, `library(...)`, `source(...)`, and Node/Lua-style `require(...)` assignments) are stripped in `advanced`.
- String and numeric literals are normalized to placeholders in `advanced`.
- Non-keyword identifiers are canonicalized (`id1`, `id2`, ...) in `advanced`.
- Excess whitespace is collapsed in `basic` and `advanced`.

## Language Coverage

Preprocessing is still text-first, but the current regression-tested language set is:

- `java`
- `python`
- `c`
- `cpp`
- `go`
- `javascript`
- `typescript`
- `kotlin`
- `scala`
- `swift`
- `solidity`
- `dart`
- `php`
- `ruby`
- `rust`
- `csharp`
- `lua`
- `julia`
- `r`
- `objc`

The broader tree-sitter parser inventory makes future language additions realistic, but they should land with matching import/comment heuristics and tests before they are treated as officially supported preprocessing targets.

## Order and Tokenization

Preprocessing runs before lexical baselines, semantic embeddings, and code metrics. `advanced` applies the same cleanup as `basic`, then strips import-like lines, normalizes literals, and canonicalizes identifiers.

See [Tokenization and preprocessing limits](tokenization.md) for the token streams used by Winnowing, GST, CrystalBLEU, RUBY, parser-backed metrics, and embedding backends.

## When To Use It

- Use `raw` when formatting and whitespace are meaningful for your task.
- Use `trimmed` to ignore trailing whitespace and padding around the snippet.
- Use `normalize` when you want stable layout without removing comments.
- Use `basic` for most code-similarity runs where comments and formatting should not dominate.
- Use `advanced` when you need stronger normalization across identifier renames and literal changes.

Choose the same explicit mode in Python, the CLI and Gradio when comparing
results. In Gradio, enable **Preprocessing** under **Advanced preparation**
before choosing a mode. Plain Python `scorer=` callbacks receive source text
by default and honor explicit `raw` and `trimmed` selections.

The [research benchmark](research_benchmarks.md) uses `raw` inputs for
Levenshtein and character TF-IDF and `trimmed` for Winnowing. Earlier reports
called both pair methods `none`. To reproduce those scores with generic
evaluation, select the corresponding explicit mode.

## Python Example

```python
from matheel.preprocessing import preprocess_code

cleaned = preprocess_code(
    """
    def add(a, b):  # helper
        return a + b
    """,
    mode="basic",
    language="python",
)
print(cleaned)
```

## CLI Example

```bash
python examples/sample_data.py --output sample_pairs.zip --overwrite
matheel compare sample_pairs.zip \
  --preprocess-mode basic \
  --code-language java
```
