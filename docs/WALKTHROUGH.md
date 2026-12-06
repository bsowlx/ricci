# Ricci demo rehearsal

Run the commands from the repository root in the prepared environment. Before the Zoom slot, open the terminal, GitHub source and docs. Both members need to speak and answer questions individually. The checklist asks for the last repository push on December 6.

## Prepare three .src files

```sh
demo=$(mktemp -d)
printf '%s\n' 'fn main() { print(2 + 3 * 4); }' > "$demo/easy.src"
touch "$demo/empty.src"
printf '%s\n' '$?' > "$demo/garbage.src"
```

## Rehearse each phase

Use the phase and path in each cell with `./run.sh --phase`. Print the exit code immediately after each invocation. A pipe to `head` or `less` can hide the compiler's exit status.

```sh
./run.sh --phase lex "$demo/easy.src"
echo $?
```

| Phase | Easy · exit 0 | Medium · exit 0 | Error · exit 2 |
| --- | --- | --- | --- |
| `lex` | `"$demo/easy.src"` starts with `1:1 FN fn`. Point out line, column, kind and text. | `tests/parser/sample.ri` contains `->`, a float literal and `@`. Find their tokens. | `tests/diag/E0101.ri` reports both unknown characters, one per line. |
| `parse` | `"$demo/easy.src"` prints the parse tree with every token, then the AST; both put `binary *` under `binary +`. | `tests/parser/sample.ri` puts unary minus inside matmul, then adds `k`. | `tests/diag/E0201.ri` reports the two missing expressions. |
| `sema` | `"$demo/easy.src"` lists `main` as a global function. | `examples/softmax.ri` shows the generic dimensions and the tensor parameter in the symbol table. | `tests/diag/E0403.ri` reports incompatible inner dimensions. Run the three cases below for the viva. |
| `ir` | `"$demo/easy.src"` emits `call print 14`. The compiler already evaluated the arithmetic. | `examples/softmax.ri` specialises `N=4, D=10`. The reshape to `f32[4, 1]` lets one row maximum broadcast across ten columns. | `tests/diag/E0403.ri` stops at semantic analysis and prints the error before any IR. |

## Three one-line errors

Open [the error catalogue](errors.md) on GitHub first. Run each command, show the source position and explain the failing rule.

```sh
./run.sh --phase sema tests/diag/E0301.ri
echo $?
./run.sh --phase sema tests/diag/E0303.ri
echo $?
./run.sh --phase sema tests/diag/E0403.ri
echo $?
```

- **E0301**, line 2, column 13. No scope declares `y`.
- **E0303**, line 3, column 5. Assignment to `x` needs a mutable declaration.
- **E0403**, line 2, column 13. The left matrix has 784 columns and the right matrix has 10 rows.

## Unseen files and exit codes

```sh
./run.sh --phase ir "$demo/empty.src"
echo $?
./run.sh --phase ir "$demo/garbage.src"
echo $?
```

The empty file produces E0105 at 1:1. The garbage file produces E0101 at 1:1 and 1:2. Both leave stdout empty and exit 2. For an examiner's file, use its actual path and the requested phase, then run `echo $?`. Exit 0 means the requested phase succeeded. Exit 2 means a source error: read its location and code. Exit 1 means the compiler failed: keep the input and output, and acknowledge the failure. A successful lexer run says only that the tokens are valid.

## Ten minutes on screen

| Time | Show |
| --- | --- |
| 0–1 | Introduce Ricci as a tensor language that checks shapes before execution. Show the small source file. Disclose any relevant limitation up front. |
| 1–2 | Run the lexer and read one token aloud. |
| 2–4 | Run the parser on the same file and explain why multiplication nests inside addition. |
| 4–6 | Open the catalogue and run the three semantic errors. |
| 6–8 | Show the folded `call print 14`, then explain one line of softmax IR. |
| 8–9 | Run the examiner's input unchanged. Be ready for two unseen tests. |
| 9–10 | Both members answer code and AI questions. Use [AI_USAGE.md](AI_USAGE.md) to rehearse the two source walkthroughs. |

For the keyword question, start with the spelling and grammar in [SPEC.md](../SPEC.md). Add the spelling to `KEYWORDS` in the lexer and test both the keyword and an identifier with that prefix. If it introduces syntax, trace one example through the parser, AST construction and the phase that gives it meaning.

If asked about current limits, IR is emitted per concrete function instance. Each `const` prints with its folded value. A generic function that nothing calls prints no IR, because no call fixes its dimensions, as with C++ templates. `--phase run` runs everything on NumPy. `--phase gpu` runs the same program with each tensor step on our own PTX kernels: compare the two on `examples/softmax.ri`. `grad` is not implemented, so `mlp.ri` does not train.
