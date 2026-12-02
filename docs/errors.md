# Errors

Every error is printed on one line, and the compiler exits with code 2:

```
bad.ri:2:13: error[E0403]: matmul inner dimensions differ: 784 vs 10
```

Each phase reports every error it finds, then the compiler stops. Each code below is triggered by
the program `tests/diag/<code>.ri`, and `tests/diag/<code>.txt` holds its exact output.

## Lexer

| Code | Error | Example |
|---|---|---|
| E0101 | Unknown character | `let x = 3 $ 4;` |
| E0102 | Unterminated string | `load_mnist_images("data/train, 100);` |
| E0103 | Unterminated block comment | `/* outer /* inner */` |
| E0104 | Malformed number | `1.2.3`, `1e`, `3abc` |
| E0105 | The file has no code | an empty file, or one with only comments |
| E0106 | Integer too large for i32 | `let n = 3000000000;` |

## Parser

| Code | Error | Example |
|---|---|---|
| E0201 | Expected one token, found another | `let x = ;` |
| E0202 | Unclosed `(`, `[` or `{` | `relu(zeros(3);` |
| E0203 | Malformed tensor type | `f32[2,]` |
| E0204 | Invalid assignment target | `3 = x;` |
| E0205 | `grad` without `wrt` | `grad loss(w)` |
| E0206 | Nested too deeply to compile | 600 nested parentheses |

## Names

| Code | Error | Example |
|---|---|---|
| E0301 | Undeclared name | `y + 1` with no `y` |
| E0302 | Declared twice in one scope | two `let h` in one block |
| E0303 | Assigning to a variable without `mut` | `let x = 1; x = 2;` |
| E0304 | A dimension used as a value, or the reverse | `N` as a value in `fn rows<N>` |

## Types and shapes

| Code | Error | Example |
|---|---|---|
| E0401 | Type mismatch | `1 + 2.0` (i32 and f32) |
| E0402 | Shapes do not broadcast | `f32[64, 10] + f32[784]` |
| E0403 | Matmul inner dimensions differ | `f32[64, 784] @ f32[10, 784]` |
| E0404 | Cannot prove two dimensions equal | `f32[3, N] @ f32[4, 2]` inside `fn f<N>` |
| E0405 | Axis out of range | `sum(x, axis: 2)` on a rank-2 tensor |
| E0406 | Wrong arguments in a call | `scale(x)` when `scale` takes two |
| E0407 | Returned type does not match the signature | declared `f32[2]`, returns `f32[4]` |
| E0408 | A tensor function calls itself | `forever(x)` inside `forever` |
| E0409 | A function calls itself with different dimensions | `grow(zeros(N + 1))` inside `fn grow<N>` |

## Gradients

| Code | Error | Example |
|---|---|---|
| E0501 | `grad` needs a function returning a scalar `f32` | `grad double(x) wrt x` with `double` returning `f32[3]` |
| E0502 | The target cannot be differentiated | `wrt n` with `n: i32` |

## GPU backend (`--phase ptx` and `gpu`)

| Code | Error | Example |
|---|---|---|
| E0601 | No GPU kernel for an operation yet | `x.T` in a tensor function |

## Runtime (`--phase run` and `gpu`)

| Code | Error | Example |
|---|---|---|
| R01 | Slice out of bounds | `x[3 .. 5]` on `f32[4]` |
| R02 | A data file is missing or does not match its declared shape | `load_mnist_labels(path, 2)` on a file with 1 label |
| R03 | Integer division by zero | `10 / n` with `n == 0` |
| R04 | The reference backend cannot run this | `grad`, an `extern` function, no `fn main()` |
