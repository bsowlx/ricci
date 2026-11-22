import pytest

from ricci.diagnostics import Diagnostic, Diagnostics
from ricci.span import Span


def test_collects_in_order_and_sorts_by_position() -> None:
    diags = Diagnostics()
    diags.error("E0403", "matmul inner dimensions differ", Span("a.ri", 2, 13, 5))
    diags.error("E0301", "cannot find `z` in this scope", Span("a.ri", 1, 10, 1))
    assert [d.code for d in diags] == ["E0403", "E0301"]
    assert [d.code for d in diags.sorted()] == ["E0301", "E0403"]
    assert len(diags) == 2


def test_phase() -> None:
    span = Span("a.ri", 1, 1, 1)
    assert Diagnostic("E0101", "unknown character", span).phase == "lexer"
    assert Diagnostic("R01", "slice out of bounds", span).phase == "runtime"


def test_rejects_unknown_codes() -> None:
    with pytest.raises(ValueError):
        Diagnostic("E9999", "?", Span("a.ri", 1, 1, 1))
