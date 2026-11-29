from ricci.span import Span


def test_span_str() -> None:
    assert str(Span("mlp.ri", 2, 13, 5)) == "mlp.ri:2:13"


def test_span_to() -> None:
    start, end = Span("a.ri", 1, 9, 1), Span("a.ri", 1, 13, 1)
    assert start.to(end) == Span("a.ri", 1, 9, 5)
