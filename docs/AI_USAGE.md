# AI use in Ricci

## 1. Tools and phases

**Front end (yeriqqen).** We used OpenAI Codex to implement and test the lexer and parser, resolve names, check tensor shapes and types, and wire compiler phases into the CLI. We also used it to reproduce and fix an IR lowering bug. [Lexer](https://github.com/bsowlx/ricci/pull/29) · [Parser](https://github.com/bsowlx/ricci/pull/30) · [Names](https://github.com/bsowlx/ricci/pull/31) · [Type checker](https://github.com/bsowlx/ricci/pull/32) · [CLI](https://github.com/bsowlx/ricci/pull/33)

**Back end and IR (bsowlx).** Claude Code, for the GPU kernels and PTX emitter, the Tensor IR and its lowering, the `run.sh` interface and the host IR with constant folding. The spec, coding conventions and the full list of stages as issues came first and were given to it as context. Each stage then followed one loop: research agents compared how PyTorch, XLA, MLIR and Triton solve the problem, we discussed the options, I approved one, it implemented it, and I reviewed and tested before merging. Every decision was logged with the alternatives it beat. [Kernels](https://github.com/bsowlx/ricci/pull/22) · [Tensor IR](https://github.com/bsowlx/ricci/pull/27) · [Lowering](https://github.com/bsowlx/ricci/pull/28) · [run.sh](https://github.com/bsowlx/ricci/pull/35) · [Host IR](https://github.com/bsowlx/ricci/pull/37)

## 2. Where it helped

Codex reduced an IR crash to `fn first(x: f32[2]) -> f32 { x[0] }`. Semantic analysis accepted the function, but IR generation exited 1. The fix reuses two IR operations. A slice selects one element and gives an `f32[1]` tensor. A reshape removes that axis to produce the promised scalar `f32`. [PR #39](https://github.com/bsowlx/ricci/pull/39)

For constant folding, Claude Code proposed propagating only variables assigned once. Lowering puts every definition before its uses, so a variable with one definition has one value, and the pass is safe without a data-flow analysis. It also made folded arithmetic match the run time: i32 wraps at 32 bits and `/` rounds towards zero, so `-7 / 2` folds to `-3`. [fold.py](../src/ricci/host/fold.py)

## 3. A mistake we caught

The first Codex-assisted lexer tests wrote a multiline input with Python's default newline handling. Windows converted LF to CRLF, so the input differed from the one used to specify the exact diagnostic span. The Windows CI job failed. We made the fixture writer use `encoding="utf-8", newline="\n"` so every runner tested the same bytes. [Correction in PR #29](https://github.com/bsowlx/ricci/commit/b99e0f8449e8fa64786ee37af92156f3619bed4d)

The first host IR used NumPy to round f32 constants. Every phase imports the IR, so on a Python without NumPy even `./run.sh --phase lex` exited 1. We found it by running the four phases on a bare Python 3.10, and replaced NumPy with the standard library's `struct`, which rounds a float to single precision. [PR #37](https://github.com/bsowlx/ricci/pull/37)

## 4. How we tested

For the matmul error we specified the input and expected result explicitly. Multiplying shapes `[64, 784]` and `[10, 784]` must identify the two inner dimensions, 784 and 10. Pytest compares stderr with the checked-in text and checks exit code 2. For the parser stress test, Codex wrote a test that generates 5,000 zeros in Python, embeds them in Ricci literals and dimensions, and checks their numeric values in the printed tree. [Matmul input](../tests/diag/E0403.ri) · [Expected output](../tests/diag/E0403.txt) · [Diagnostic tests](../tests/test_errors.py) · [Generated input](../tests/test_cli.py)

Every GPU kernel runs on an RTX 4050 and is compared with NumPy, and CI assembles every kernel with `ptxas` for sm_75 to sm_90. The IR of `mlp.ri` is pinned by a snapshot, and the fold pass is tested on hand-written IR in and out. We also ran 6,000 randomly mutated programs through all four phases; none exited 1. [Kernel tests](../tests/test_kernel_elementwise.py) · [IR snapshot](../tests/snapshots/mlp.tac) · [Host IR tests](../tests/test_host.py)

## 5. Files for the walkthrough

- [lexer.py](../src/ricci/lexer.py) — Trace `let x = 1;` from the ordered token rules through keyword recognition to a token with a line and column. Then trace `$` to see how the lexer reports E0101 and continues scanning.
- [names.py](../src/ricci/names.py) — Trace `let x = y + 1;` through `bind` and `Scope.lookup`. Each scope checks its declarations before looking in its parent. If no scope contains `y`, the resolver reports E0301 at the use of `y`.
- [host/lower.py](../src/ricci/host/lower.py) — Trace `for i in 0 .. 3 { print(i); }` to `i = 0`, a label, the test `t1 = i < 3`, `if_false t1 goto L2`, the body, `i = i + 1` and `goto L1`.
- [host/fold.py](../src/ricci/host/fold.py) — Trace `n % (N - B)` with `const N = 60000` and `const B = 64`: `t1 = 60000 - 64` folds to `59936`, the constant replaces `t1` in `n % t1`, and the assignment to `t1` is dropped.
