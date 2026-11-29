"""Integer affine dimensions and call-local unification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ricci import ast


@dataclass(frozen=True, slots=True)
class Dim:
    offset: int = 0
    terms: tuple[tuple[str, int], ...] = ()

    @classmethod
    def variable(cls, name: str) -> Dim:
        return cls(0, ((name, 1),))

    def scale(self, n: int) -> Dim:
        return Dim(self.offset * n, tuple((k, v * n) for k, v in self.terms if n))

    def __add__(self, other: Dim) -> Dim:
        terms = dict(self.terms)
        for name, value in other.terms:
            terms[name] = terms.get(name, 0) + value
        return Dim(self.offset + other.offset, tuple(sorted((k, v) for k, v in terms.items() if v)))

    def __sub__(self, other: Dim) -> Dim:
        return self + other.scale(-1)

    def substitute(self, values: Mapping[str, Dim]) -> Dim:
        out = Dim(self.offset)
        for name, n in self.terms:
            out += values[name].scale(n)
        return out

    def __str__(self) -> str:
        parts = [str(self.offset)] if self.offset or not self.terms else []
        for name, n in self.terms:
            parts.append(name if n == 1 else f"{n}*{name}")
        return " + ".join(parts).replace("+ -", "- ")


def linear(
    e: ast.Expr | ast.Dim, lookup: Callable[[ast.Name | ast.DimName], Dim | None]
) -> Dim | None:
    """Normalise a dimension or integer expression using its lexical environment."""
    match e:
        case ast.IntLit(n) | ast.DimInt(n):
            return Dim(n)
        case ast.Name() | ast.DimName():
            return lookup(e)
        case ast.DimScale(_, inner) | ast.Unary("-", inner):
            factor = e.factor if isinstance(e, ast.DimScale) else -1
            value = linear(inner, lookup)
            return value.scale(factor) if value is not None else None
        case ast.Binary(op, left, right) | ast.DimBinary(op, left, right):
            a, b = linear(left, lookup), linear(right, lookup)
            if a is not None and b is not None:
                if op == "+":
                    return a + b
                if op == "-":
                    return a - b
                if op == "*" and not a.terms:
                    return b.scale(a.offset)
                if op == "*" and not b.terms:
                    return a.scale(b.offset)
                if op in {"/", "%"} and not a.terms and not b.terms and b.offset:
                    q = abs(a.offset) // abs(b.offset)
                    if (a.offset < 0) != (b.offset < 0):
                        q = -q
                    return Dim(q if op == "/" else a.offset - q * b.offset)
        case _:
            pass
    return None


def unify(names: Sequence[str], equations: Sequence[tuple[Dim, Dim]]) -> dict[str, Dim] | None:
    """Solve formal = actual with integer elimination. Only formal names are unknowns."""
    rows: list[tuple[list[int], Dim]] = []
    for formal, actual in equations:
        terms = dict(formal.terms)
        rows.append(([terms.get(n, 0) for n in names], actual - Dim(formal.offset)))
    for i in range(len(names)):
        pivot = next((j for j in range(i, len(rows)) if rows[j][0][i]), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        coeff, rhs = rows[i]
        for j, (other, value) in enumerate(rows):
            k = other[i]
            if j != i and k:
                rows[j] = (
                    [a * coeff[i] - b * k for a, b in zip(other, coeff, strict=True)],
                    value.scale(coeff[i]) - rhs.scale(k),
                )
    if any(rhs != Dim() for _, rhs in rows[len(names) :]):
        return None
    solution: dict[str, Dim] = {}
    for i, name in enumerate(names):
        coeff, rhs = rows[i]
        k = coeff[i]
        if rhs.offset % k or any(v % k for _, v in rhs.terms):
            return None
        value = Dim(rhs.offset // k, tuple((n, v // k) for n, v in rhs.terms))
        if not value.terms and value.offset < 1:
            return None
        solution[name] = value
    return solution
