# Ricci language specification

Ricci is a small, statically typed language for deep-learning code. Tensor types carry their shapes,
so shape errors are compile errors. Source files end in `.ri`.

```rust
fn layer<B>(x: f32[B, 784], w: f32[784, 10], b: f32[10]) -> f32[B, 10] {
    let h = x @ w + b;      // f32[B, 10]; b broadcasts over the rows
    relu(h)
}
```

Contents:

1. [Lexical structure](#1-lexical-structure): the regular expressions
2. [Grammar](#2-grammar): the context-free grammar in EBNF
3. [Types](#3-types)
4. [Semantic rules](#4-semantic-rules)
5. [Built-in functions](#5-built-in-functions)
6. [Error catalogue](#6-error-catalogue)
7. [Compiler stages](#7-compiler-stages)

---

## 1. Lexical structure

The lexer is built from the table below. At each position it tries the patterns **in table order**
and takes the first one that matches (all patterns are written so that this gives the longest
token). The lexer compiles these rules from `RULES` in `src/ricci/lexer.py`.
Patterns marked *skip* produce no token.

| # | Token | Regular expression | Notes |
|---|---|---|---|
| 1 | *whitespace* | `[ \t\r\n]+` | skip |
| 2 | *line comment* | `//[^\r\n]*` | skip |
| 3 | *block comment* | `/\*` | skip; see below |
| 4 | `FLOAT` | `[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?\|[0-9]+[eE][+-]?[0-9]+` | `0.05`, `1e-3`, `2.5E4` |
| 5 | `INT` | `[0-9]+` | `784`, `0` |
| 6 | `STRING` | `"[^"\r\n]*"` | file paths only; no escapes |
| 7 | `IDENT` | `[A-Za-z_][A-Za-z0-9_]*` | keywords are looked up after matching |
| 8 | `ARROW` | `->` | |
| 9 | `DOTDOT` | `\.\.` | |
| 10 | `EQEQ` | `==` | |
| 11 | `NE` | `!=` | |
| 12 | `LE` | `<=` | |
| 13 | `GE` | `>=` | |
| 14 | `AND` | `&&` | |
| 15 | `OR` | `[\|][\|]` | |
| 16 | `MINUS` | `-` | |
| 17 | `PLUS` | `\+` | |
| 18 | `STAR` | `\*` | |
| 19 | `SLASH` | `/` | |
| 20 | `PERCENT` | `%` | |
| 21 | `AT` | `@` | |
| 22 | `EQ` | `=` | |
| 23 | `LT` | `<` | |
| 24 | `GT` | `>` | |
| 25 | `BANG` | `!` | |
| 26 | `DOT` | `\.` | |
| 27 | `COMMA` | `,` | |
| 28 | `COLON` | `:` | |
| 29 | `SEMI` | `;` | |
| 30 | `LPAREN` | `\(` | |
| 31 | `RPAREN` | `\)` | |
| 32 | `LBRACKET` | `\[` | |
| 33 | `RBRACKET` | `\]` | |
| 34 | `LBRACE` | `\{` | |
| 35 | `RBRACE` | `\}` | |

**Keywords.** An `IDENT` whose text is one of these takes the uppercase keyword name as its token kind:

```
const struct fn extern let mut if else for in while return grad wrt as
true false f32 i32 bool
```

**Block comments nest**: `/* a /* b */ c */` is one comment. Nested comments are not a regular
language (matching them needs a counter), so this is the one token the lexer handles by hand: after
`/*` it scans forward, counting `/*` and `*/`, until the depth returns to zero.

**Ranges and floats.** `0..5` lexes as `INT DOTDOT INT`, because `FLOAT` needs a digit after the
dot.

**Every token carries a span**: file, line, column (both 1-based) and length in characters.
CRLF, CR and LF each start a new line.
The final `EOF` token has length zero. `ricci build --emit=tokens file.ri` prints one line per
token as `file:line:column+length KIND repr(text)` and writes diagnostics to standard error.

**Lexer errors.** After an error the lexer records it, skips ahead and keeps going, so one run reports
every bad character in the file.

| Code | When | Recovery |
|---|---|---|
| E0101 | No pattern matches, e.g. `$` | Skip one character |
| E0102 | `"` with no closing `"` on the same line | Skip to the end of the line |
| E0103 | `/*` with no matching `*/` | Stop at end of file |
| E0104 | A number directly followed by a letter, `_`, or `.digit`: `1e`, `3abc`, `1.2.3` | Skip the rest of the malformed number |

---

## 2. Grammar

The grammar is context-free and written in EBNF:

| Notation | Meaning |
|---|---|
| `{ x }` | zero or more `x` |
| `[ x ]` | optional `x` |
| `( a \| b )` | `a` or `b` |
| `"x"` | a literal token |
| `UPPER` | a token class from section 1 |

The parser is hand-written recursive descent with **one function per rule**. Expressions use Pratt
parsing, which implements the layered expression rules below with the binding powers in the
precedence table.

### Items

```ebnf
program      = { item } EOF ;
item         = const_item | struct_item | fn_item | extern_item ;

const_item   = "const" IDENT [ ":" type ] "=" expr ";" ;
struct_item  = "struct" IDENT "{" [ field { "," field } [ "," ] ] "}" ;
field        = IDENT ":" type ;
fn_item      = "fn" IDENT [ dim_params ] "(" [ params ] ")" [ "->" type ] block ;
extern_item  = "extern" "fn" IDENT [ dim_params ] "(" [ params ] ")" [ "->" type ] ";" ;
dim_params   = "<" IDENT { "," IDENT } ">" ;
params       = param { "," param } [ "," ] ;
param        = IDENT ":" type ;
```

### Types and dimensions

```ebnf
type         = scalar_type [ shape ] | IDENT ;          (* IDENT: a struct, or the built-in type string *)
scalar_type  = "f32" | "i32" | "bool" ;
shape        = "[" dim [ "," dim ] "]" ;            (* rank 1 or 2 *)
dim          = dim_term { ( "+" | "-" ) dim_term } ;
dim_term     = INT [ "*" dim_atom ] | dim_atom ;
dim_atom     = IDENT | "(" dim ")" ;
```

`dim` only allows **linear** expressions: `n + 1`, `2 * n`, `2 * (n + 1)`. `n * m` is not a
`dim`. A shape with three or more dimensions, or an empty or trailing slot such as `f32[784,]`, is a
syntax error (E0203). `string` is a built-in type name, resolved like a struct name; it is not a
keyword.

### Statements

```ebnf
block        = "{" { stmt } [ expr ] "}" ;          (* a final expr without ";" is the block's value *)
stmt         = let_stmt | if_stmt | for_stmt | while_stmt | return_stmt | simple_stmt ;

let_stmt     = "let" [ "mut" ] IDENT [ ":" type ] "=" expr ";" ;
if_stmt      = "if" expr_no_struct block [ "else" ( if_stmt | block ) ] ;
for_stmt     = "for" IDENT "in" expr_no_struct ".." expr_no_struct block ;
while_stmt   = "while" expr_no_struct block ;
return_stmt  = "return" [ expr ] ";" ;
simple_stmt  = expr [ "=" expr ] ";" ;               (* assignment if "=" follows *)
```

In `simple_stmt`, the left side of `=` must be a **place**, meaning `IDENT { "." IDENT }`, such as `x`
or `p.w1`. Anything else, such as `3 = x`, is E0204.

`expr_no_struct` is `expr` with struct literals disallowed at the top level, the same rule Rust uses.
Without it, `if x { ... }` would be ambiguous with a struct literal `x { ... }`. Inside parentheses,
struct literals are allowed again.

### Expressions

```ebnf
expr         = grad_expr | or_expr ;
grad_expr    = "grad" IDENT call_args "wrt" place ;
place        = IDENT { "." IDENT } ;

or_expr      = and_expr { "||" and_expr } ;
and_expr     = cmp_expr { "&&" cmp_expr } ;
cmp_expr     = add_expr [ cmp_op add_expr ] ;       (* non-associative *)
cmp_op       = "==" | "!=" | "<" | "<=" | ">" | ">=" ;
add_expr     = mul_expr { ( "+" | "-" ) mul_expr } ;
mul_expr     = unary { ( "*" | "/" | "%" | "@" ) unary } ;
unary        = ( "-" | "!" ) unary | postfix ;
postfix      = primary { call_args | index | "." IDENT | "as" scalar_type } ;

call_args    = "(" [ arg { "," arg } [ "," ] ] ")" ;
arg          = [ IDENT ":" ] expr ;                  (* named argument: axis: 1 *)
index        = "[" index_item [ "," index_item ] "]" ;
index_item   = expr [ ".." expr ] ;                  (* x[i] or x[i .. i + 64] *)

primary      = INT | FLOAT | STRING | "true" | "false"
             | IDENT [ struct_lit ]
             | "(" expr ")" ;
struct_lit   = "{" [ field_init { "," field_init } [ "," ] ] "}" ;
field_init   = IDENT ":" expr ;
```

`.T` is ordinary field syntax (`"." IDENT` with the name `T`). The checker gives it the meaning
"transpose" when the left side is a rank-2 tensor.

### Precedence and associativity

From loosest to tightest. The Pratt parser uses these binding powers.

| Level | Operators | Associativity |
|---|---|---|
| 1 | `grad … wrt` | prefix form, whole expression only |
| 2 | `\|\|` | left |
| 3 | `&&` | left |
| 4 | `==` `!=` `<` `<=` `>` `>=` | none: `a < b < c` is a syntax error |
| 5 | `+` `-` | left |
| 6 | `*` `/` `%` `@` | left |
| 7 | unary `-` `!` | right (prefix) |
| 8 | call `f(…)`, index `x[…]`, field `.f`, `as` | left (postfix) |

So `x @ w + b` is `(x @ w) + b`, and `-x as f32` is `-(x as f32)`.

### Syntax errors and recovery

| Code | When |
|---|---|
| E0201 | Expected one token, found another: `let x = ;` |
| E0202 | An unclosed `(`, `[` or `{`; the message points at the opening bracket |
| E0203 | Malformed tensor type: `f32[784,]`, `f32[2, 3, 4]` |
| E0204 | Invalid assignment target: `3 = x;` |
| E0205 | `grad` without `wrt`: `grad loss(p, x, y)` |

**Panic-mode recovery.** On a syntax error the parser records it, then skips tokens until a
synchronising token: `;` or `}` (consumed), or `fn`, `let`, `struct`, `const` (not consumed). It
then resumes at the next statement or item. One run reports every syntax error, numbered. If
lexing or parsing produced any error, the compiler stops before semantic analysis.

---

## 3. Types

| Type | Example | Notes |
|---|---|---|
| Scalars | `f32`, `i32`, `bool` | |
| Tensors | `f32[784]`, `f32[B, 784]`, `i32[B]` | rank 1 or 2; element type `f32`, `i32` or `bool` |
| Structs | `Params` | named fields of any type above |
| `string` | `"data/train"` | literals only; used for file paths |

**Dimensions** are written in the type. A dimension is:

- an integer, such as `784`;
- a `const` with an integer value, such as `H`;
- a dimension parameter of the enclosing function, such as `B`;
- a linear combination of these, such as `n + 1` or `2 * n`.

Integer literals have type `i32`, float literals `f32`. There are **no implicit conversions**:
`x * 2` with `x: f32` is E0401; write `x * 2.0`, or convert with `as` (`i as f32`).

---

## 4. Semantic rules

Semantic analysis runs in four passes over the AST. Each pass reports all of its errors before the
next pass starts.

| Pass | Does | Errors |
|---|---|---|
| 1. Declarations | Records every `const`, `struct`, `fn` and `extern fn`, so code can use a function defined later in the file | E0302 for duplicate items |
| 2. Names | Resolves every identifier and builds the symbol table | E0301–E0304 |
| 3. Types and shapes | Infers and checks every expression's type, including shapes | E0401–E0407 |
| 4. Grad | Checks every `grad` expression | E0501–E0502 |

### Scopes

From outermost to innermost:

1. **Globals:** built-ins, constants, structs, functions.
2. **Dimension parameters** of the function (`B` in `fn f<B>`). These have kind `Dim`.
3. **Parameters.**
4. **Block locals.** Each `{ }` opens a new scope.
5. **Loop variables.**

An inner scope may shadow an outer one. Two declarations with the same name in **one** scope are
E0302. A value used where a dimension is expected, or a dimension used as a value, is E0304.

`ricci build --emit=symbols file.ri` lists declarations with their name, kind,
type and scope. A computed type that needs the type and shape pass is printed as `<inferred>`.

### Mutability

`let` bindings are immutable. Assigning to one, or to one of its fields, is E0303. Use `let mut`.
Parameters are immutable.

### Host functions and tensor functions

A function whose body has only `let` statements followed by a final expression is a **tensor
function**. It cannot use `mut`, assignment, `if`, loops or `print`. Tensor functions are compiled to
GPU kernels.

Every other function, including `main`, is a **host function**, run by the interpreter. Host
functions call tensor functions, and each call with new concrete shapes triggers one compilation
(see specialisation below). `grad` can only differentiate tensor functions.

### Shapes

**Normal form.** Every dimension is normalised to a linear form `c0 + c1*x1 + c2*x2 + …` with the
terms sorted. Two dimensions are equal exactly when their normal forms are equal. For example,
`(i + 64) - i` normalises to `64`, and `2 * (n + 1)` to `2 + 2*n`.

**Generic functions.** Inside `fn f<B>(…)`, `B` is fixed but unknown. The checker can't assume
`B == 784`, and any check that needs it is an error (E0404).

**Calls.** At each call, every dimension parameter gets a fresh variable, and unification solves
them from the argument types. Calling `forward(p, x)` with `x: f32[64, 784]` against the parameter
type `f32[B, 784]` gives `B := 64`. A later conflict, such as a second argument that needs `B = 32`,
is E0406.

**Broadcasting** follows NumPy, aligned from the right, but stricter. Two dimensions are compatible if:

- they are equal, or
- one of them is the literal `1`, or
- one tensor has no dimension at that position (a missing leading axis).

`f32[B, 10] + f32[10]` gives `f32[B, 10]`. `f32[N, D] - f32[N, 1]` gives `f32[N, D]`. But
`f32[B] + f32[H]` is E0402, even if `B` and `H` turn out equal at run time: different symbols never
broadcast silently. Scalars broadcast with everything.

**Slicing.** In `x[a .. b]`, the bounds can be values. The result has length `b - a` along the first
axis, and that length must normalise to a dimension, for example `x[i .. i + 64]` has length `64`.
The bounds themselves are checked at run time (R01).

**Specialisation.** When a host function calls a tensor function with concrete shapes, every
dimension parameter becomes a constant. The compiler lowers one copy of the function per distinct
set of shapes and caches it.

### Grad

In `grad f(args) wrt p`:

- `f` must be a tensor function returning `f32` (a scalar). Otherwise E0501.
- `p` must be a place passed as one of `args`. Its type must be an `f32` tensor or a struct whose
  fields are all `f32` tensors. Otherwise E0502.
- The result has the same type as `p`. For example, `grad loss(p, x, y) wrt p` with `p: Params` has
  type `Params`.

### Error suppression

An expression that already failed gets the type `<error>`. That type is compatible with everything,
so one mistake produces one message, not a cascade.

---

## 5. Built-in functions

`T` stands for `f32`, `i32` or `bool`; `F` for `f32`. Shapes `[s]` mean "any shape"; a scalar is a
tensor of rank 0. Named arguments are written `axis: 1`.

| Built-in | Shape rule | Notes |
|---|---|---|
| `+ - * /` | `T[s] ∘ T[t] -> T[broadcast(s, t)]` | same element type on both sides |
| `%` | `i32[s] % i32[t] -> i32[broadcast(s, t)]` | integers only |
| `== != < <= > >=` | `T ∘ T -> bool` | scalars only |
| `&& \|\| !` | `bool -> bool` | scalars only |
| `@` | `F[m, k] @ F[k, n] -> F[m, n]` | E0403 if the `k`s differ |
| `x.T` | `F[m, n] -> F[n, m]` | |
| `x as T2` | `T[s] -> T2[s]` | element-type conversion |
| `relu exp log tanh sigmoid sqrt` | `F[s] -> F[s]` | elementwise |
| `sum max mean (x)` | `T[s] -> T` | over all elements |
| `sum max mean (x, axis: a)` | removes axis `a` | `a` is an integer literal; E0405 if out of range |
| `sum max mean (x, axis: a, keep: true)` | sets axis `a` to `1` | for broadcasting back, as in softmax |
| `softmax log_softmax (x, axis: a)` | `F[s] -> F[s]` | numerically stable |
| `one_hot(y, k)` | `i32[n] -> F[n, k]` | `k` must be a dimension |
| `zeros(d1[, d2])` | `-> F[d1, d2]` | arguments are dimensions |
| `randn(d1[, d2])` | `-> F[d1, d2]` | normal(0, 1); seeded, so runs are repeatable |
| `load_mnist_images(path, n)` | `-> F[n, 784]` | values scaled to [0, 1]; R03 if the file has a different count |
| `load_mnist_labels(path, n)` | `-> i32[n]` | |
| `print(args…)` | host functions only | |

The checker has one shape rule per built-in, as listed above; built-ins are not written in Ricci.
`extern fn` declares any other function the runtime provides, with an ordinary signature such as
`extern fn clip<N>(x: f32[N], lo: f32, hi: f32) -> f32[N];`.

---

## 6. Error catalogue

Every phase catches its own errors. Each code gets one golden test in `tests/diag/`.

| Phase | Code | Error | Example |
|---|---|---|---|
| Lexer | E0101 | Unknown character | `let x = 3 $ 4;` |
| Lexer | E0102 | Unterminated string | `load_mnist_images("data/train);` |
| Lexer | E0103 | Unterminated block comment | `/* never closed` |
| Lexer | E0104 | Malformed number | `1.2.3`, `1e` |
| Parser | E0201 | Expected one token, found another | `let x = ;` |
| Parser | E0202 | Unclosed `(`, `[` or `{` | `relu(x @ w` |
| Parser | E0203 | Malformed tensor type | `f32[784,]` |
| Parser | E0204 | Invalid assignment target | `3 = x;` |
| Parser | E0205 | `grad` without `wrt` | `grad loss(p, x, y)` |
| Names | E0301 | Undeclared name | `relu(z)` with no `z` |
| Names | E0302 | Declared twice in one scope | two `let h` in one block |
| Names | E0303 | Assigning to a non-`mut` variable | `let x = 1; x = 2;` |
| Names | E0304 | A value used as a dimension, or the reverse | `f32[x, 10]` where `x` is a value |
| Types and shapes | E0401 | Type mismatch | `f32 + i32`; `if 3 { … }` |
| Types and shapes | E0402 | Shapes do not broadcast | `f32[B, 10] + f32[B, 784]` |
| Types and shapes | E0403 | Matmul inner dimensions differ | `x @ p.w2` |
| Types and shapes | E0404 | Cannot prove two dimensions equal | `B == 784` needed inside a generic function |
| Types and shapes | E0405 | Axis out of range | `sum(x, axis: 2)` on a rank-2 tensor |
| Types and shapes | E0406 | Wrong arguments in a call | `forward(p)` |
| Types and shapes | E0407 | Returned type does not match the signature | declared `f32[B, 10]`, returns `f32[B, H]` |
| Autodiff | E0501 | `grad` needs a scalar loss | `grad forward(p, x) wrt p` |
| Autodiff | E0502 | The target cannot be differentiated | `wrt y` with `y: i32[B]` |
| Runtime | R01 | Slice out of bounds | `xs[i .. i + 64]` with `i` too large |
| Runtime | R02 | No GPU available | a notice, then the NumPy backend runs instead |
| Runtime | R03 | A data file does not match its declared shape | `load_mnist_images(path, 60000)` on the test set |

Diagnostics go to standard error in source order. Errors are numbered and followed by a total.
Interactive terminals use colour unless `NO_COLOR` is set. An R02 notice announces the NumPy
fallback and does not count as an error.

```
1. error[E0403]: matmul inner dimensions differ: 784 vs 10
 --> bad.ri:2:13
  |
2 |     let h = x @ w;
  |             ^~~~~ f32[B, 784] @ f32[10, 784]
  = note: f32[m, k] @ f32[k, n] -> f32[m, n]
help: transpose the right operand with .T
1 error
```

---

## 7. Compiler stages

`ricci build --emit <stage> file.ri` writes the selected stage to standard output. PTX is
the default. Use `-o FILE` to write an artifact after a successful build. The TAC, kernel
and PTX stages emit concrete tensor-function specialisations.

| Stage | `--emit` | Output |
|---|---|---|
| Lexer | `tokens` | one token per line with its position |
| Parser | `parse-tree` | the concrete tree, every token included |
| AST | `ast` | the abstract tree as S-expressions, punctuation dropped |
| Semantic analysis | `symbols` | the symbol table: each name with its kind, type and scope |
| Tensor IR | `tac` | three-address code, such as `t3 = matmul t1, t2` |
| Kernel IR | `kernels` | the GPU kernels, as loops over threads |
| Backend | `ptx` | NVIDIA PTX (`.version 7.8`, `.target sm_89`) |

`ricci check file.ri` checks the whole program and exits successfully when it has no diagnostics.
The Python entry point `ricci.checker.check(program, diagnostics)` returns the resolved symbols,
types keyed by AST node identity, and per-call dimension substitutions. Inside a generic caller,
a substitution can be a linear expression in the caller's dimensions.
`ricci run file.ri` checks the program and executes a parameterless `main` on the NumPy
reference backend. GPU execution, external function implementations and gradient execution
depend on their respective backends.
`ricci doctor` checks the GPU.

Example programs: [examples/mlp.ri](examples/mlp.ri) and [examples/softmax.ri](examples/softmax.ri).
