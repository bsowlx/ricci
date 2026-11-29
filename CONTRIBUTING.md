# Contributing

## Setup

```sh
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Run the compiler without installing it:

```sh
./run.sh --phase lex|parse|sema|ir|ptx|run examples/mlp.ri
```

Before pushing:

```sh
ruff format . && ruff check . && pyright && pytest
```

GPU tests are marked `gpu` and skip automatically without an NVIDIA driver.
ptxas tests assemble every generated kernel for several GPU generations. They need no GPU;
ptxas comes with the dev extras everywhere but macOS, where they skip.

## Branches

`type/issue-short-name`, branched from the latest `main`: `feat/3-lexer`, `fix/27-span-off-by-one`.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary`, imperative,
lowercase, no full stop, at most 60 characters.

Types: `feat` `fix` `test` `docs` `refactor` `perf` `chore` `ci`.
Scopes: `lexer` `parser` `sema` `ir` `autodiff` `kernel` `ptx` `runtime` `cli` `diag` `spec`.

## Pull requests

One issue per PR, squash-merged, so the PR title becomes the commit on `main`.
Every PR needs one approval and green CI. A new error code lands with its row in
`docs/errors.md` and a program `tests/diag/<code>.ri` that triggers it.

## Code

- Python 3.10+, fully typed; `pyright --strict` and `ruff` are the style guide.
- AST and IR nodes are frozen dataclasses.
- No `print` outside the CLI: library code returns values or reports diagnostics.
- Error messages: lowercase, no full stop, both sides of a mismatch named.
- `src/ricci/lexer.py` is tested in `tests/test_lexer.py`.
