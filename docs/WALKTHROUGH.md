# Ricci walkthrough

A tour of every phase, run from the repository root. Print the exit code after each command; a pipe to `head` or `less` hides it.

## Setup

```sh
demo=$(mktemp -d)
printf '%s\n' 'fn main() { print(2 + 3 * 4); }' > "$demo/easy.src"
touch "$demo/empty.src"
printf '%s\n' '$?' > "$demo/garbage.src"
./run.sh doctor
```

`doctor` checks the NVIDIA driver and GPU and runs one PTX kernel.

## Each phase

```sh
./run.sh --phase lex "$demo/easy.src"
echo $?
```

| Phase | Easy · exit 0 | Medium · exit 0 | Error · exit 2 |
| --- | --- | --- | --- |
| `lex` | `"$demo/easy.src"` starts with `1:1 FN fn`: line, column, kind and text. | `tests/parser/sample.ri` contains `->`, a float literal and `@`. | `tests/diag/E0101.ri` reports both unknown characters, one per line. |
| `parse` | `"$demo/easy.src"` prints the parse tree with every token, then the AST; both put `binary *` under `binary +`. | `tests/parser/sample.ri` puts unary minus inside matmul, then adds `k`. | `tests/parser/four.ri` reports four syntax errors in one run. |
| `sema` | `"$demo/easy.src"` lists `main` as a global function. | `examples/softmax.ri` shows the generic dimensions and the tensor parameter. | `tests/diag/E0403.ri` reports incompatible inner dimensions. |
| `ir` | `"$demo/easy.src"` emits `call print 14`: the arithmetic is done at compile time. | `examples/loop.ri` writes the loop as labels and jumps, folds `N * 2` to `8` and drops the `if debug` branch. | `tests/diag/E0403.ri` stops at semantic analysis, before any IR. |

## Errors

Each error is one line with its position and code; [errors.md](errors.md) lists every code.

```sh
./run.sh --phase sema tests/diag/E0301.ri   # 2:13, no scope declares `y`
./run.sh --phase sema tests/diag/E0303.ri   # 3:5, `x` is not declared `mut`
./run.sh --phase sema tests/diag/E0403.ri   # 2:13, 784 columns against 10 rows
./run.sh --phase ir "$demo/empty.src"       # E0105 at 1:1
./run.sh --phase ir "$demo/garbage.src"     # E0101 at 1:1 and 1:2
```

All exit 2 with nothing on stdout. Exit 0 means the phase succeeded, 2 means the program has errors, 1 means the compiler failed. For a new input, run it unchanged with the requested phase, then `echo $?`.

## IR

```sh
./run.sh --phase ir examples/softmax.ri
```

`softmax_rows` gets one copy for `N=4, D=10`. In `t3 = sub x, t2 : f32[4, 10]`, `t2` is each row's maximum reshaped to `f32[4, 1]`, which stretches across the ten columns. Subtracting it keeps `exp` from overflowing.

## GPU

```sh
./run.sh --phase run examples/softmax.ri   # NumPy
./run.sh --phase gpu examples/softmax.ri   # our PTX kernels
./run.sh --phase ptx examples/softmax.ri   # the kernels themselves
```

Both runs print the same matrix up to float32 rounding. Each arithmetic step of the IR is one kernel: `max_f32_row`, `sub_f32_full_col`, `exp_f32`, `sum_f32_row`, `div_f32_full_col`. Reshapes stay on the host.

## Ten minutes

| Time | Show |
| --- | --- |
| 0–1 | Ricci checks tensor shapes before anything runs. Show `easy.src` and state the limit: `grad` is checked but not executed. |
| 1–2 | `lex`: read one token aloud. |
| 2–4 | `parse`: the parse tree, then the AST; why `*` nests under `+`; `four.ri` for recovery. |
| 4–6 | [errors.md](errors.md) and the three semantic errors. |
| 6–8 | `ir`: `call print 14`, `loop.ri`, one line of softmax. |
| 8–9 | New inputs, run unchanged. |
| 9–10 | `--phase gpu` against `--phase run`, then questions. |

## Questions

- **Which file checks that a name was declared?** `names.py`: `bind` calls `Scope.lookup`, which walks the scope chain outward; nothing found is E0301.
- **Adding a keyword?** The spelling and grammar in [SPEC.md](../SPEC.md), then `KEYWORDS` in `lexer.py`, a parser method, an AST node in `ast.py` and `build_ast.py`, its meaning in `names.py` and `checker.py`, its IR in `host/lower.py`, and a test at each step.
- **Limits?** IR is emitted per concrete instance, so a generic function nothing calls prints no IR, as with C++ templates. `grad` is not executed, so `examples/mlp.ri` does not train.
- **AI use?** See [AI_USAGE.md](AI_USAGE.md), including the two files each of us walks through.
