"""Scan Ricci source using the ordered token rules in SPEC.md, section 1."""

from __future__ import annotations

import re

from ricci.diagnostics import Diagnostics
from ricci.span import Source, Span, Token

KEYWORDS = {
    "const",
    "struct",
    "fn",
    "extern",
    "let",
    "mut",
    "if",
    "else",
    "for",
    "in",
    "while",
    "return",
    "grad",
    "wrt",
    "as",
    "true",
    "false",
    "f32",
    "i32",
    "bool",
}
RULES = {
    "WHITESPACE": r"[ \t\r\n]+",
    "LINE_COMMENT": r"//[^\r\n]*",
    "BLOCK_COMMENT": r"/\*",
    "FLOAT": r"[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+",
    "INT": r"[0-9]+",
    "STRING": r'"[^"\r\n]*"',
    "IDENT": r"[A-Za-z_][A-Za-z0-9_]*",
    "ARROW": r"->",
    "DOTDOT": r"\.\.",
    "EQEQ": r"==",
    "NE": r"!=",
    "LE": r"<=",
    "GE": r">=",
    "AND": r"&&",
    "OR": r"[|][|]",
    "MINUS": r"-",
    "PLUS": r"\+",
    "STAR": r"\*",
    "SLASH": r"/",
    "PERCENT": r"%",
    "AT": r"@",
    "EQ": r"=",
    "LT": r"<",
    "GT": r">",
    "BANG": r"!",
    "DOT": r"\.",
    "COMMA": r",",
    "COLON": r":",
    "SEMI": r";",
    "LPAREN": r"\(",
    "RPAREN": r"\)",
    "LBRACKET": r"\[",
    "RBRACKET": r"\]",
    "LBRACE": r"\{",
    "RBRACE": r"\}",
    "UNCLOSED_STRING": r'"[^"\r\n]*',
    "UNKNOWN": r".",
}
_TOKEN = re.compile("|".join(f"(?P<{kind}>{pattern})" for kind, pattern in RULES.items()))
_COMMENT_MARK = re.compile(r"/\*|\*/")
_NUMBER_TAIL = re.compile(r"(?:[eE][+-]|[A-Za-z_]|\.[0-9])(?:[A-Za-z0-9_]|\.[0-9])*")
I32_MAX = 2**31 - 1


def _fits_i32(digits: str) -> bool:
    digits = digits.lstrip("0")
    return len(digits) <= 10 and int(digits or "0") <= I32_MAX


def lex(source: Source, diagnostics: Diagnostics) -> list[Token]:
    text = source.text
    tokens: list[Token] = []
    start = 0
    line = col = 1
    while start < len(text):
        match = _TOKEN.match(text, start)
        assert match and match.lastgroup
        kind, end = match.lastgroup, match.end()
        error: tuple[str, str] | None = None
        if kind == "BLOCK_COMMENT":
            depth = 1
            for mark in _COMMENT_MARK.finditer(text, end):
                depth += 1 if mark[0] == "/*" else -1
                if depth == 0:
                    end = mark.end()
                    break
            else:
                end = len(text)
                error = ("E0103", "unterminated block comment")
        elif kind == "UNCLOSED_STRING":
            error = ("E0102", "unterminated string")
        elif kind == "UNKNOWN":
            error = ("E0101", f"unknown character {match[0]!r}")
        elif kind in ("INT", "FLOAT") and (tail := _NUMBER_TAIL.match(text, end)):
            end = tail.end()
            error = ("E0104", "malformed number")
        elif kind == "INT" and not _fits_i32(match[0]):
            error = ("E0106", f"integer {match[0]} is larger than the i32 maximum {I32_MAX}")
        elif kind == "IDENT" and match[0] in KEYWORDS:
            kind = match[0].upper()

        span = Span(source.name, line, col, end - start)
        if error:
            diagnostics.error(*error, span)
        elif kind not in ("WHITESPACE", "LINE_COMMENT", "BLOCK_COMMENT"):
            tokens.append(Token(kind, match[0], span))

        consumed = text[start:end].replace("\r\n", "\n").replace("\r", "\n")
        line += consumed.count("\n")
        col = len(consumed) - consumed.rfind("\n") if "\n" in consumed else col + len(consumed)
        start = end

    if not tokens and not diagnostics:
        diagnostics.error("E0105", "the file has no code", Span(source.name, 1, 1, 0))
    tokens.append(Token("EOF", "", Span(source.name, line, col, 0)))
    return tokens


def format_tokens(tokens: list[Token]) -> str:
    """One token per line: line:column, kind, text."""
    return "\n".join(
        f"{f'{t.span.line}:{t.span.col}':<8} {t.kind:<10} {t.text}".rstrip() for t in tokens
    )
