"""`--phase gpu`: tensor functions on our own kernels must match the NumPy reference."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ricci import ast
from ricci.build_ast import build_ast
from ricci.checker import Checked, check
from ricci.cli import main
from ricci.diagnostics import Diagnostics
from ricci.lexer import lex
from ricci.parser import parse
from ricci.runtime.gpu import Gpu
from ricci.runtime.reference import Reference
from ricci.span import Source

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

SOURCE = """
struct Params { w1: f32[8, 16], b1: f32[16], w2: f32[16, 4], b2: f32[4] }

fn forward<B>(p: Params, x: f32[B, 8]) -> f32[B, 4] {
    relu(x @ p.w1 + p.b1) @ p.w2 + p.b2
}

fn loss<B>(p: Params, x: f32[B, 8], y: i32[B]) -> f32 {
    let lp = log_softmax(forward(p, x), axis: 1);
    -mean(sum(lp * one_hot(y, 4), axis: 1))
}

fn columns(x: f32[5, 3]) -> f32[3] {
    max(x, axis: 0) - mean(x.T, axis: 1) + sigmoid(sum(x)) / 2.0
}

fn main() {}
"""


def checked(text: str) -> Checked:
    diagnostics = Diagnostics()
    program = build_ast(parse(lex(Source("t.ri", text), diagnostics), diagnostics))
    result = check(program, diagnostics)
    assert not list(diagnostics), list(diagnostics)
    return result


def both(name: str, args: dict[str, Any], dims: dict[str, int]) -> tuple[Any, Any]:
    """`name` run on the GPU and on the NumPy reference."""
    program = checked(SOURCE)
    fn = next(f for f in program.symbols.program.items if isinstance(f, ast.Fn) and f.name == name)
    gpu = Gpu(program)
    return gpu.call(fn, args, dims), Reference(program, print).function(fn, args, dims)


@pytest.mark.gpu
def test_loss_matches_reference() -> None:
    rng = np.random.default_rng(0)
    p = {
        "w1": rng.standard_normal((8, 16), np.float32),
        "b1": rng.standard_normal(16, np.float32),
        "w2": rng.standard_normal((16, 4), np.float32),
        "b2": rng.standard_normal(4, np.float32),
    }
    x = rng.standard_normal((32, 8), np.float32)
    y = rng.integers(0, 4, 32).astype(np.int32)
    got, want = both("loss", {"p": p, "x": x, "y": y}, {"B": 32})
    np.testing.assert_allclose(got, want, rtol=1e-4)


@pytest.mark.gpu
def test_column_reductions_and_transpose() -> None:
    x = np.random.default_rng(1).standard_normal((5, 3), np.float32)
    got, want = both("columns", {"x": x}, {})
    np.testing.assert_allclose(got, want, rtol=1e-4)


@pytest.mark.gpu
def test_softmax_example(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--phase", "gpu", str(EXAMPLES / "softmax.ri")]) == 0
    out = capsys.readouterr().out
    values = [float(v) for v in out.replace("[", " ").replace("]", " ").split()]
    rows = [sum(values[i : i + 10]) for i in range(0, 40, 10)]
    assert len(values) == 40 and all(abs(r - 1.0) < 1e-5 for r in rows)


@pytest.mark.gpu
def test_step_without_kernel_is_e0601(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "cast.ri"
    path.write_text("fn f(x: f32[3]) -> i32[3] { x as i32 }\nfn main() { print(f(zeros(3))); }\n")
    assert main(["--phase", "gpu", str(path)]) == 2
    assert "error[E0601]: no GPU kernel for `cast`" in capsys.readouterr().err
