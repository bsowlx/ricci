from ricci.span import Source, Span


def test_span_str() -> None:
    assert str(Span("mlp.ri", 2, 13, 5)) == "mlp.ri:2:13"


def test_span_to() -> None:
    start, end = Span("a.ri", 1, 9, 1), Span("a.ri", 1, 13, 1)
    assert start.to(end) == Span("a.ri", 1, 9, 5)


def test_source_line() -> None:
    src = Source("a.ri", "let x = 1;\nlet y = x;\n")
    assert src.line(2) == "let y = x;"
    assert src.line(3) == ""
