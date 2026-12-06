# Ricci

[![CI](https://github.com/bsowlx/ricci/actions/workflows/ci.yml/badge.svg)](https://github.com/bsowlx/ricci/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ricci)](https://pypi.org/project/ricci/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A tensor language where shape bugs are compile errors, and kernels go straight to NVIDIA PTX.**
No LLVM, no nvcc: the compiler writes GPU assembly itself and loads it through the CUDA driver.

```rust
struct Params { w1: f32[784, 128], b1: f32[128], w2: f32[128, 10], b2: f32[10] }

fn forward<B>(p: Params, x: f32[B, 784]) -> f32[B, 10] {
    let h = relu(x @ p.w1 + p.b1);   // f32[B, 128], checked before anything runs
    h @ p.w2 + p.b2
}
```

Get a dimension wrong and the program never starts:

```
model.ri:2:5: error[E0403]: matmul inner dimensions differ: 784 vs 10
```

## How it works

```mermaid
flowchart LR
    src[".ri source"] --> lex[lexer] --> parse[parser] --> names[names] --> types["types and shapes"]
    types --> host["Host IR<br/>jumps, constant folding"]
    types --> tensor["Tensor IR<br/>one copy per shape"]
    tensor --> kernels["kernel selection"] --> ptx["PTX"] --> gpu["CUDA driver"]
```

- **Symbolic shapes.** `B` stays a symbol until a call fixes it. Dimensions are linear forms, so
  `x[i .. i + 64]` is proven to have length 64 at compile time.
- **Specialisation.** Each call with new shapes gets its own copy: `layer[B=64]`, `layer[B=32]`.
- **Two IRs.** Host code becomes three-address code with labels and jumps; a fold pass propagates
  constants and removes dead code. Tensor code becomes whole-tensor SSA steps with concrete shapes.
- **Hand-written kernels.** Elementwise ops with broadcasting resolved at compile time, warp-shuffle
  row reductions, and a tiled shared-memory matmul, all emitted as PTX from Python.
- **Diagnostics.** One line per error, every phase reports everything it finds, and each of the
  [32 error codes](docs/errors.md) has a program that triggers it.

## Quick start

```sh
pip install ricci
ricci --phase ir model.ri
```

Or from a clone, with no install: `./run.sh --phase ir examples/softmax.ri`.

`--phase <phase>` runs the compiler up to that phase. The front end and both IRs need only
Python 3.10+; running programs needs NumPy, and `gpu` needs an NVIDIA GPU.

| Phase | Prints |
|---|---|
| `lex` | tokens with line and column |
| `parse` | the parse tree with every token, then the AST |
| `sema` | the symbol table with checked shapes |
| `ir` | three-address code for host and tensor functions |
| `ptx` | the GPU assembly the program needs |
| `run` | the program's output, on NumPy |
| `gpu` | the same output, with every tensor step on Ricci's own kernels |

Exit code 0 means valid, 2 means the program has errors, 1 means the compiler failed.
`ricci doctor` checks the driver and GPU.

## A look at the IR

```
fn softmax_rows[N=4, D=10](x: f32[4, 10]) -> f32[4, 10] {
  t1 = max x, axis 1 : f32[4]
  t2 = reshape t1 : f32[4, 1]
  t3 = sub x, t2 : f32[4, 10]
  t4 = exp t3 : f32[4, 10]
  t5 = sum t4, axis 1 : f32[4]
  t6 = reshape t5 : f32[4, 1]
  t7 = div t4, t6 : f32[4, 10]
  return t7
}
```

Each step with arithmetic maps to one kernel: `max_f32_row`, `sub_f32_full_col`, `exp_f32`,
`sum_f32_row`, `div_f32_full_col`.

## Layout

```
src/ricci/
  lexer.py parser.py build_ast.py    syntax
  names.py checker.py shapes.py      semantics
  host/                              host IR and the fold pass
  tensor/                            tensor IR and lowering
  kernel/                            kernel IR and the PTX emitter
  runtime/                           CUDA driver, NumPy and GPU backends
```

The language is specified in [SPEC.md](SPEC.md).

## Development

```sh
pip install -e ".[dev]"
pytest          # GPU tests skip without an NVIDIA GPU
ruff check && pyright
```

CI runs on Linux, macOS and Windows and assembles every kernel with `ptxas`.

## Status

`grad` is parsed and type-checked but not yet executed, so `examples/mlp.ri` compiles without
training. Everything else above runs today.

## The name

Ricci is named after Gregorio Ricci-Curbastro, who created tensor calculus in the 1890s. Einstein
built general relativity on it twenty years later. Ricci programs end in `.ri`.

MIT licensed.
