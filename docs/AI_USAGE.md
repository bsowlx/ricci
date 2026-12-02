# AI use in Ricci

## 1. Tools and phases

We used OpenAI Codex to implement and test the lexer and parser, resolve names, check tensor shapes and types, and wire compiler phases into the CLI. We also used it to reproduce and fix an IR lowering bug. [Lexer](https://github.com/bsowlx/ricci/pull/29) · [Parser](https://github.com/bsowlx/ricci/pull/30) · [Names](https://github.com/bsowlx/ricci/pull/31) · [Type checker](https://github.com/bsowlx/ricci/pull/32) · [CLI](https://github.com/bsowlx/ricci/pull/33)

## 2. Where Codex helped

Codex reduced an IR crash to `fn first(x: f32[2]) -> f32 { x[0] }`. Semantic analysis accepted the function, but IR generation exited 1. The fix reuses two IR operations. A slice selects one element and gives an `f32[1]` tensor. A reshape removes that axis to produce the promised scalar `f32`. [PR #39](https://github.com/bsowlx/ricci/pull/39)

## 3. A mistake we caught

The first Codex-assisted lexer tests wrote a multiline input with Python's default newline handling. Windows converted LF to CRLF, so the input differed from the one used to specify the exact diagnostic span. The Windows CI job failed. We made the fixture writer use `encoding="utf-8", newline="\n"` so every runner tested the same bytes. [Correction in PR #29](https://github.com/bsowlx/ricci/commit/b99e0f8449e8fa64786ee37af92156f3619bed4d)

## 4. How we tested

For the matmul error we specified the input and expected result explicitly. Multiplying shapes `[64, 784]` and `[10, 784]` must identify the two inner dimensions, 784 and 10. Pytest compares stderr with the checked-in text and checks exit code 2. For the parser stress test, Codex wrote a test that generates 5,000 zeros in Python, embeds them in Ricci literals and dimensions, and checks their numeric values in the printed tree. [Matmul input](../tests/diag/E0403.ri) · [Expected output](../tests/diag/E0403.txt) · [Diagnostic tests](../tests/test_errors.py) · [Generated input](../tests/test_cli.py)

## 5. Two files for the walkthrough

- [lexer.py](../src/ricci/lexer.py) — Trace `let x = 1;` from the ordered token rules through keyword recognition to a token with a line and column. Then trace `$` to see how the lexer reports E0101 and continues scanning.
- [names.py](../src/ricci/names.py) — Trace `let x = y + 1;` through `bind` and `Scope.lookup`. Each scope checks its declarations before looking in its parent. If no scope contains `y`, the resolver reports E0301 at the use of `y`.
