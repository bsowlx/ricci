"""Recursive descent over lexer tokens, with Pratt binding powers for expressions."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import NoReturn

from ricci.diagnostics import Diagnostics
from ricci.span import Span, Token


@dataclass(frozen=True, slots=True)
class Tree:
    kind: str
    children: tuple[Tree | Token, ...]

    @property
    def span(self) -> Span:
        first: Tree | Token = self
        last: Tree | Token = self
        while isinstance(first, Tree):
            first = first.children[0]
        while isinstance(last, Tree):
            last = last.children[-1]
        return first.span.to(last.span)

    def tokens(self) -> Iterator[Token]:
        for child in self.children:
            if isinstance(child, Token):
                yield child
            else:
                yield from child.tokens()

    @property
    def branches(self) -> tuple[Tree, ...]:
        return tuple(c for c in self.children if isinstance(c, Tree))

    def token(self, kind: str) -> Token:
        return next(c for c in self.children if isinstance(c, Token) and c.kind == kind)


def node(kind: str, *children: Tree | Token) -> Tree:
    return Tree(kind, children)


_BINDING = {
    "||": 2,
    "&&": 3,
    "==": 4,
    "!=": 4,
    "<": 4,
    "<=": 4,
    ">": 4,
    ">=": 4,
    "+": 5,
    "-": 5,
    "*": 6,
    "/": 6,
    "%": 6,
    "@": 6,
}
_SCALARS = {"f32", "i32", "bool"}
_ITEMS = {"const", "struct", "fn", "extern"}
_CLOSE = {"(": ")", "[": "]", "{": "}"}
_BOUNDARIES = {"", ";", "}", "]", ")", "{", "->", "let", *_ITEMS}


class _Panic(Exception):
    """Resume at the enclosing statement or item boundary."""


def parse(tokens: Sequence[Token], diagnostics: Diagnostics) -> Tree:
    return _Parser(tokens, diagnostics).program()


def format_tree(tree: Tree | Token, indent: str = "") -> str:
    """The parse tree with every token: one rule or token per line, children indented."""
    if isinstance(tree, Token):
        return f"{indent}{tree.kind} {tree.text}".rstrip()
    return "\n".join([indent + tree.kind, *(format_tree(c, indent + "  ") for c in tree.children)])


class _Parser:
    def __init__(self, tokens: Sequence[Token], diagnostics: Diagnostics):
        self.tokens = tokens
        self.diagnostics = diagnostics
        self.pos = 0

    @property
    def current(self) -> Token:
        return self.tokens[self.pos]

    @property
    def text(self) -> str:
        return self.current.text

    def take(self) -> Token:
        token = self.current
        self.pos += 1
        return token

    def fail(self, code: str, message: str, span: Span | None = None) -> NoReturn:
        self.diagnostics.error(code, message, span or self.current.span)
        raise _Panic

    def expected(self, what: str) -> NoReturn:
        found = repr(self.text) if self.text else "end of file"
        self.fail("E0201", f"expected {what}, found {found}")

    def need(self, text: str) -> Token:
        if self.text != text:
            self.expected(repr(text))
        return self.take()

    def ident(self) -> Token:
        if self.current.kind != "IDENT":
            self.expected("identifier")
        return self.take()

    def opening(self) -> Token:
        token = self.take()
        if self.text in _BOUNDARIES and self.text != _CLOSE[token.text]:
            self.fail("E0202", f"unclosed {token.text!r}", token.span)
        return token

    def close(self, opening: Token) -> Token:
        closing = _CLOSE[opening.text]
        if self.text != closing and (self.text in _BOUNDARIES or self.text == "="):
            self.fail("E0202", f"unclosed {opening.text!r}", opening.span)
        return self.need(closing)

    def recover(self, start: int, *, block: bool) -> Tree:
        # Count braces already consumed so a broken initializer or function header
        # does not turn its remaining fields or statements into spurious errors.
        consumed = self.tokens[start : self.pos]
        depth = sum((t.text == "{") - (t.text == "}") for t in consumed)
        bad_signature = self.tokens[start].kind == "FN" and all(
            t.kind != "LBRACE" for t in consumed
        )
        while self.text:
            if bad_signature and self.text == "{":
                with suppress(_Panic):  # The block records its own diagnostics.
                    self.block()
                break
            if self.pos > start and (self.text in _ITEMS or (block and self.text == "let")):
                break
            if self.text == "}" and depth == 0 and block:
                break  # The enclosing block consumes its own closing brace.
            text = self.take().text
            depth += (text == "{") - (text == "}")
            if depth <= 0 and (
                text == ";" or (text == "}" and not block and self.tokens[start].kind != "CONST")
            ):
                break
        return Tree("error", tuple(self.tokens[start : self.pos]))

    def program(self) -> Tree:
        items: list[Tree] = []
        while self.text:
            start = self.pos
            try:
                items.append(self.item())
            except _Panic:
                items.append(self.recover(start, block=False))
        return node("program", *items, self.take())

    def item(self) -> Tree:
        match self.text:
            case "const":
                return self.const_item()
            case "struct":
                return self.struct_item()
            case "fn":
                return self.fn_item()
            case "extern":
                return self.extern_item()
            case _:
                self.expected("item")

    def annotation(self) -> list[Tree | Token]:
        return [self.take(), self.type()] if self.text == ":" else []

    def const_item(self) -> Tree:
        return node(
            "const",
            self.take(),
            self.ident(),
            *self.annotation(),
            self.need("="),
            self.expr(),
            self.need(";"),
        )

    def comma_list(self, opening: Token, entry: Callable[[], Tree]) -> list[Tree | Token]:
        parts: list[Tree | Token] = [opening]
        while self.text != _CLOSE[opening.text]:
            if self.text in _BOUNDARIES:
                break
            parts.append(entry())
            if self.text != ",":
                break
            parts.append(self.take())
        parts.append(self.close(opening))
        return parts

    def struct_item(self) -> Tree:
        return node(
            "struct", self.take(), self.ident(), *self.comma_list(self.need("{"), self.field)
        )

    def field(self) -> Tree:
        return node("field_decl", self.ident(), self.need(":"), self.type())

    def fn_item(self) -> Tree:
        return node("fn", *self.signature(), self.block())

    def extern_item(self) -> Tree:
        return node("extern", self.take(), *self.signature(), self.need(";"))

    def signature(self) -> list[Tree | Token]:
        parts: list[Tree | Token] = [self.need("fn"), self.ident()]
        if self.text == "<":
            parts.append(self.dim_params())
        parts.append(self.params())
        if self.text == "->":
            parts.extend([self.take(), self.type()])
        return parts

    def dim_params(self) -> Tree:
        parts: list[Token] = [self.take(), self.ident()]
        while self.text == ",":
            parts.extend([self.take(), self.ident()])
        return node("dim_params", *parts, self.need(">"))

    def params(self) -> Tree:
        return node("params", *self.comma_list(self.need("("), self.param))

    def param(self) -> Tree:
        return node("param", self.ident(), self.need(":"), self.type())

    def scalar_type(self) -> Token:
        if self.text not in _SCALARS:
            self.expected("scalar type")
        return self.take()

    def type(self) -> Tree:
        if self.text not in _SCALARS:
            return node("named_type", self.ident())
        scalar = self.scalar_type()
        if self.text == "[":
            return node("tensor_type", scalar, self.shape())
        return node("scalar_type", scalar)

    def shape(self) -> Tree:
        opening = self.opening()
        dims: list[Tree | Token] = [self.dim()]
        if self.text == ",":
            dims.extend([self.take(), self.dim()])
        if self.text != "]" and self.text not in _BOUNDARIES and self.text != "=":
            self.fail("E0203", "malformed tensor shape")
        return node("shape", opening, *dims, self.close(opening))

    def dim(self) -> Tree:
        left = self.dim_term()
        while self.text in {"+", "-"}:
            left = node("dim_binary", left, self.take(), self.dim_term())
        return left

    def dim_term(self) -> Tree:
        if self.current.kind == "INT":
            integer = self.take()
            if self.text == "*":
                return node("dim_scale", integer, self.take(), self.dim_atom())
            return node("dim_int", integer)
        return self.dim_atom()

    def dim_atom(self) -> Tree:
        if self.text == "(":
            opening = self.opening()
            dim = self.dim()
            if self.text not in _BOUNDARIES:
                self.fail("E0203", "malformed dimension")
            return node("dim_group", opening, dim, self.close(opening))
        if self.current.kind != "IDENT":
            self.fail("E0203", "expected dimension")
        return node("dim_name", self.take())

    def block(self) -> Tree:
        opening = self.need("{")
        statements: list[Tree] = []
        while self.text and self.text != "}" and self.text not in _ITEMS:
            start = self.pos
            try:
                statements.append(self.stmt())
            except _Panic:
                statements.append(self.recover(start, block=True))
        return node("block", opening, *statements, self.close(opening))

    def stmt(self) -> Tree:
        match self.text:
            case "let":
                return self.let_stmt()
            case "if":
                return self.if_stmt()
            case "while":
                return self.while_stmt()
            case "for":
                return self.for_stmt()
            case "return":
                return self.return_stmt()
            case _:
                return self.simple_stmt()

    def let_stmt(self) -> Tree:
        let = self.take()
        mut = [self.take()] if self.text == "mut" else []
        return node(
            "let",
            let,
            *mut,
            self.ident(),
            *self.annotation(),
            self.need("="),
            self.expr(),
            self.need(";"),
        )

    def if_stmt(self) -> Tree:
        parts: list[Tree | Token] = [self.take(), self.expr_no_struct(), self.block()]
        if self.text == "else":
            parts.append(self.take())
            parts.append(self.if_stmt() if self.current.kind == "IF" else self.block())
        return node("if", *parts)

    def for_stmt(self) -> Tree:
        return node(
            "for",
            self.take(),
            self.ident(),
            self.need("in"),
            self.expr_no_struct(),
            self.need(".."),
            self.expr_no_struct(),
            self.block(),
        )

    def while_stmt(self) -> Tree:
        return node("while", self.take(), self.expr_no_struct(), self.block())

    def return_stmt(self) -> Tree:
        keyword = self.take()
        value = [] if self.text == ";" else [self.expr()]
        return node("return", keyword, *value, self.need(";"))

    def simple_stmt(self) -> Tree:
        left = self.expr()
        if self.text == "=":
            base = left
            while base.kind == "field":
                base = base.branches[0]
            if base.kind != "name":
                self.fail("E0204", "invalid assignment target", left.span)
            return node("assign", left, self.take(), self.expr(), self.need(";"))
        if self.text in {"}", ""} or self.text in _ITEMS:
            return node("tail", left)
        return node("expr_stmt", left, self.need(";"))

    def expr_no_struct(self) -> Tree:
        return self.expr(structs=False)

    def expr(self, *, structs: bool = True) -> Tree:
        if self.text == "grad":
            return self.grad_expr()
        return self.pratt(0, structs)

    def grad_expr(self) -> Tree:
        keyword, name, args = self.take(), self.ident(), self.call_args()
        if self.text != "wrt":
            self.fail("E0205", "expected 'wrt' after gradient call")
        return node("grad", keyword, name, args, self.take(), self.place())

    def place(self) -> Tree:
        target = node("name", self.ident())
        while self.text == ".":
            target = node("field", target, self.take(), self.ident())
        return target

    def pratt(self, minimum: int, structs: bool) -> Tree:
        left = self.unary(structs)
        while (power := _BINDING.get(self.text, 0)) and power >= minimum:
            left = node("binary", left, self.take(), self.pratt(power + 1, structs))
            if power == 4 and _BINDING.get(self.text) == 4:
                self.fail("E0201", "comparison operators cannot be chained")
        return left

    def unary(self, structs: bool) -> Tree:
        if self.text in {"-", "!"}:
            return node("unary", self.take(), self.unary(structs))
        return self.postfix(structs)

    def postfix(self, structs: bool) -> Tree:
        left = self.primary(structs)
        while True:
            match self.text:
                case "(":
                    left = node("call", left, self.call_args())
                case "[":
                    left = node("index", left, self.index())
                case ".":
                    left = node("field", left, self.take(), self.ident())
                case "as":
                    left = node("cast", left, self.take(), self.scalar_type())
                case _:
                    return left

    def call_args(self) -> Tree:
        return node("args", *self.comma_list(self.need("("), self.arg))

    def arg(self) -> Tree:
        label = []
        if self.current.kind == "IDENT" and self.tokens[self.pos + 1].text == ":":
            label = [self.take(), self.take()]
        return node("arg", *label, self.expr())

    def index(self) -> Tree:
        opening = self.opening()
        parts: list[Tree | Token] = [self.index_item()]
        if self.text == ",":
            parts.extend([self.take(), self.index_item()])
        if self.text == ",":
            self.expected("']'")
        return node("indices", opening, *parts, self.close(opening))

    def index_item(self) -> Tree:
        start = self.expr()
        if self.text == "..":
            return node("slice", start, self.take(), self.expr())
        return node("slice", start)

    def primary(self, structs: bool) -> Tree:
        if self.current.kind in {"INT", "FLOAT", "TRUE", "FALSE", "STRING"}:
            return node("literal", self.take())
        if self.current.kind == "IDENT":
            name = self.take()
            if structs and self.text == "{":
                return self.struct_lit(name)
            return node("name", name)
        if self.text == "(":
            opening = self.opening()
            return node("group", opening, self.expr(), self.close(opening))
        self.expected("expression")

    def struct_lit(self, name: Token) -> Tree:
        return node("struct_lit", name, *self.comma_list(self.take(), self.field_init))

    def field_init(self) -> Tree:
        return node("field_init", self.ident(), self.need(":"), self.expr())
