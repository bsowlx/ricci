"""Execute checked host code and tensor operations on the NumPy reference backend."""

from __future__ import annotations

import operator
import struct
from collections import ChainMap
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ricci import ast
from ricci.checker import Checked, tensor_functions

if TYPE_CHECKING:
    from ricci.runtime.gpu import Gpu
from ricci.shapes import Dim
from ricci.span import Span

Env = ChainMap[str, Any]
_DTYPES = {"f32": np.float32, "i32": np.int32, "bool": np.bool_}
_BINARY: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": np.divide,
    "%": np.fmod,
    "@": np.matmul,
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "&&": np.logical_and,
    "||": np.logical_or,
}


class RuntimeFault(Exception):
    def __init__(self, code: str, message: str, span: Span):
        super().__init__(message)
        self.code = code
        self.span = span


class _Return(Exception):
    def __init__(self, value: Any):
        self.value = value


def _mnist(path: str, count: int, images: bool, span: Span) -> Any:
    file = Path(path)
    if not file.is_file():
        file = Path(path + ("-images-idx3-ubyte" if images else "-labels-idx1-ubyte"))
    try:
        data = file.read_bytes()
    except OSError:
        raise RuntimeFault("R02", f"cannot read MNIST data from `{path}`", span) from None
    header = (
        struct.pack(">IIII", 2051, count, 28, 28) if images else struct.pack(">II", 2049, count)
    )
    if not data.startswith(header) or len(data) != len(header) + count * (784 if images else 1):
        raise RuntimeFault(
            "R02", f"MNIST data does not match the declared shape for {count} samples", span
        )
    values: np.ndarray[Any, np.dtype[np.uint8]] = np.ndarray(
        (count, 784) if images else (count,), dtype=np.uint8, buffer=data, offset=len(header)
    )
    if images:
        return values.astype(np.float32) / np.float32(255)
    return values.astype(np.int32)


class Reference:
    """Runs `main`; with `gpu`, tensor functions run on the GPU and the rest here."""

    def __init__(self, checked: Checked, output: Callable[[str], None], gpu: Gpu | None = None):
        self.checked = checked
        self.output = output
        self.gpu = gpu
        self.tensors = tensor_functions(checked.symbols)
        self.random = np.random.default_rng(0)
        self.globals: Env = ChainMap()
        self.functions = {f.name: f for f in checked.symbols.program.items if isinstance(f, ast.Fn)}

    def run(self) -> None:
        main = self.functions.get("main")
        if main is None or main.params or main.dims:
            span = main.span if main else self.checked.symbols.program.span
            raise RuntimeFault("R04", "there is no `fn main()` to run", span)
        with np.errstate(all="ignore"):  # f32 follows IEEE: 1.0 / 0.0 is inf, not an error
            self.function(main, {}, {})

    def function(self, fn: ast.Fn, args: dict[str, Any], dims: dict[str, int]) -> Any:
        if self.gpu and fn.name in self.tensors:
            return self.gpu.call(fn, args, dims)
        try:
            return self.block(fn.body, self.globals.new_child({**dims, **args}), dims)
        except _Return as ret:
            return ret.value

    def block(self, block: ast.Block, env: Env, dims: dict[str, int]) -> Any:
        env = env.new_child()
        for stmt in block.stmts:
            self.stmt(stmt, env, dims)
        return self.expr(block.tail, env, dims) if block.tail else None

    def stmt(self, s: ast.Stmt, env: Env, dims: dict[str, int]) -> None:
        match s:
            case ast.Let(name, _, _, value):
                env[name] = self.expr(value, env, dims)
            case ast.Assign(target, value):
                updated = self.expr(value, env, dims)
                while isinstance(target, ast.Field):
                    record = self.expr(target.target, env, dims).copy()
                    record[target.name] = updated
                    updated, target = record, target.target
                assert isinstance(target, ast.Name)
                scope = next(m for m in env.maps if target.name in m)
                scope[target.name] = updated
            case ast.ExprStmt(value):
                self.expr(value, env, dims)
            case ast.Return(value):
                raise _Return(self.expr(value, env, dims) if value else None)
            case ast.If(cond, then, other):
                if self.expr(cond, env, dims):
                    self.block(then, env, dims)
                elif isinstance(other, ast.Block):
                    self.block(other, env, dims)
                elif other:
                    self.stmt(other, env, dims)
            case ast.While(cond, body):
                while self.expr(cond, env, dims):
                    self.block(body, env, dims)
            case ast.For(var, start, stop, body):
                for i in range(self.expr(start, env, dims), self.expr(stop, env, dims)):
                    self.block(body, env.new_child({var: np.int32(i)}), dims)

    def expr(self, e: ast.Expr, env: Env, dims: dict[str, int]) -> Any:
        match e:
            case ast.Name(name):
                if name not in env:
                    decl = self.checked.symbols.bindings[id(e)].declaration
                    assert isinstance(decl, ast.Const)
                    self.globals[name] = self.expr(decl.value, self.globals, {})
                return env[name]
            case ast.IntLit(v):
                return np.int32(v)
            case ast.FloatLit(v):
                return np.float32(v)
            case ast.BoolLit(v) | ast.StrLit(v):
                return v
            case ast.Unary(op, x):
                value = self.expr(x, env, dims)
                return -value if op == "-" else np.logical_not(value)
            case ast.Binary(op, left, right):
                a, b = self.expr(left, env, dims), self.expr(right, env, dims)
                integer = self.checked.types[id(e)].name == "i32"
                if op in {"/", "%"} and integer and not np.asarray(b).all():
                    raise RuntimeFault("R03", "integer division by zero", e.span)
                value = _BINARY[op](a, b)
                return np.asarray(value).astype(np.int32) if op == "/" and integer else value
            case ast.Cast(x, to):
                return np.asarray(self.expr(x, env, dims), dtype=_DTYPES[to])
            case ast.StructLit(_, fields):
                return {f.name: self.expr(f.value, env, dims) for f in fields}
            case ast.Field(target, name):
                value = self.expr(target, env, dims)
                return (
                    value.T
                    if name == "T" and not isinstance(value, dict)
                    else cast(dict[str, Any], value)[name]
                )
            case ast.Index(target, items):
                data = self.expr(target, env, dims)
                indices: list[int | slice] = []
                for axis, item in enumerate(items):
                    n = data.shape[axis]
                    start = int(self.expr(item.start, env, dims))
                    stop = int(self.expr(item.stop, env, dims)) if item.stop else start + 1
                    if not 0 <= start < stop <= n:
                        raise RuntimeFault(
                            "R01",
                            f"index range {start}..{stop} outside axis of length {n}",
                            item.span,
                        )
                    indices.append(slice(start, stop) if item.stop else start)
                return data[tuple(indices)]
            case ast.Call(ast.Name(name), args):
                values = [self.expr(a.value, env, dims) for a in args]
                if name in self.functions:
                    fn = self.functions[name]
                    actuals = {
                        a.name or fn.params[i].name: v
                        for i, (a, v) in enumerate(zip(args, values, strict=True))
                    }
                    bindings = self.checked.specialisations[id(e)]
                    outer = {k: Dim(v) for k, v in dims.items()}
                    return self.function(
                        fn, actuals, {k: d.substitute(outer).offset for k, d in bindings.items()}
                    )
                return self.builtin(name, args, values, e.span)
            case ast.Grad():
                raise RuntimeFault("R04", "`grad` cannot run on the reference backend", e.span)
            case _:
                raise ValueError("unsupported call in reference backend")

    def builtin(self, name: str, args: tuple[ast.Arg, ...], values: list[Any], span: Span) -> Any:
        if name == "print":
            self.output(" ".join(map(str, values)))
            return None
        keys = ("x", "axis", "keep")
        if name in {"zeros", "randn"}:
            keys = ("d1", "d2")
        elif name == "one_hot":
            keys = ("y", "k")
        elif name in {"load_mnist_images", "load_mnist_labels"}:
            keys = ("path", "n")
        elif name not in {
            "relu",
            "exp",
            "log",
            "sqrt",
            "tanh",
            "sigmoid",
            "softmax",
            "log_softmax",
            "sum",
            "max",
            "mean",
        }:
            raise RuntimeFault("R04", f"extern function `{name}` has no implementation", span)
        v = {a.name or keys[i]: x for i, (a, x) in enumerate(zip(args, values, strict=True))}
        if name in {"zeros", "randn"}:
            shape = tuple(int(v[k]) for k in keys if k in v)
            return (
                np.zeros(shape, dtype=np.float32)
                if name == "zeros"
                else self.random.standard_normal(shape, dtype=np.float32)
            )
        if name.startswith("load_mnist_"):
            return _mnist(v["path"], int(v["n"]), name == "load_mnist_images", span)
        if name == "one_hot":
            return np.equal(v["y"][:, None], np.arange(int(v["k"]), dtype=np.int32)).astype(
                np.float32
            )
        x = v["x"]
        if name == "relu":
            return np.maximum(x, np.float32(0))
        if name == "sigmoid":
            return np.float32(1) / (np.float32(1) + np.exp(-x))
        if name in {"softmax", "log_softmax"}:
            shifted = np.subtract(x, x.max(axis=v["axis"], keepdims=True))
            ex = np.exp(shifted)
            total = ex.sum(axis=v["axis"], keepdims=True)
            return ex / total if name == "softmax" else np.subtract(shifted, np.log(total))
        if name in {"sum", "max", "mean"}:
            reduced = getattr(np, name)(x, axis=v.get("axis"), keepdims=v.get("keep", False))
            return np.asarray(reduced, dtype=np.asarray(x).dtype)
        return getattr(np, name)(x)
