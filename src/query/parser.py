"""
ObsidianParser: SQL-like query language parser for AtlasDB.

ObsidianParser implements a recursive descent parser for the ObsidianQL
query language. ObsidianQL supports SELECT, INSERT, UPDATE, and DELETE
operations with WHERE clauses and basic expressions.

The parser produces an ObsidianAST (Abstract Syntax Tree) that is then
optimized by the ObsidianOptimizer before execution.

Grammar (simplified):
  query     := select | insert | update | delete
  select    := SELECT fields FROM table [WHERE condition]
  insert    := INSERT INTO table VALUES (values)
  condition := field operator value [AND|OR condition]
"""
from dataclasses import dataclass, field
from typing import Any
from enum import Enum


class ObsidianTokenType(Enum):
    SELECT = "SELECT"
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    FROM = "FROM"
    WHERE = "WHERE"
    INTO = "INTO"
    VALUES = "VALUES"
    SET = "SET"
    AND = "AND"
    OR = "OR"
    IDENTIFIER = "IDENTIFIER"
    STRING = "STRING"
    NUMBER = "NUMBER"
    OPERATOR = "OPERATOR"
    COMMA = "COMMA"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    STAR = "STAR"
    EOF = "EOF"


KEYWORDS: dict[str, ObsidianTokenType] = {
    "SELECT": ObsidianTokenType.SELECT,
    "INSERT": ObsidianTokenType.INSERT,
    "UPDATE": ObsidianTokenType.UPDATE,
    "DELETE": ObsidianTokenType.DELETE,
    "FROM": ObsidianTokenType.FROM,
    "WHERE": ObsidianTokenType.WHERE,
    "INTO": ObsidianTokenType.INTO,
    "VALUES": ObsidianTokenType.VALUES,
    "SET": ObsidianTokenType.SET,
    "AND": ObsidianTokenType.AND,
    "OR": ObsidianTokenType.OR,
}


@dataclass
class ObsidianToken:
    type: ObsidianTokenType
    value: str
    position: int


@dataclass
class ObsidianAST:
    """Abstract syntax tree node for ObsidianQL queries."""

    node_type: str
    children: list["ObsidianAST"] = field(default_factory=list)
    value: Any = None


class ObsidianLexer:
    """Tokenizer for ObsidianQL query strings."""

    def tokenize(self, query: str) -> list[ObsidianToken]:
        """Convert a query string into a list of tokens."""
        tokens: list[ObsidianToken] = []
        pos = 0
        while pos < len(query):
            # Skip whitespace
            if query[pos].isspace():
                pos += 1
                continue

            # String literals
            if query[pos] == "'":
                start = pos
                pos += 1
                while pos < len(query) and query[pos] != "'":
                    pos += 1
                if pos >= len(query):
                    raise SyntaxError(f"Unterminated string at position {start}")
                pos += 1
                tokens.append(
                    ObsidianToken(
                        ObsidianTokenType.STRING, query[start + 1 : pos - 1], start
                    )
                )
                continue

            # Numbers
            if query[pos].isdigit():
                start = pos
                while pos < len(query) and (query[pos].isdigit() or query[pos] == "."):
                    pos += 1
                tokens.append(
                    ObsidianToken(ObsidianTokenType.NUMBER, query[start:pos], start)
                )
                continue

            # Identifiers and keywords
            if query[pos].isalpha() or query[pos] == "_":
                start = pos
                while pos < len(query) and (query[pos].isalnum() or query[pos] == "_"):
                    pos += 1
                word = query[start:pos]
                token_type = KEYWORDS.get(word.upper(), ObsidianTokenType.IDENTIFIER)
                tokens.append(ObsidianToken(token_type, word, start))
                continue

            # Operators
            if query[pos] in ("=", "<", ">", "!"):
                start = pos
                pos += 1
                if pos < len(query) and query[pos] == "=":
                    pos += 1
                tokens.append(
                    ObsidianToken(ObsidianTokenType.OPERATOR, query[start:pos], start)
                )
                continue

            # Single-character tokens
            char_map: dict[str, ObsidianTokenType] = {
                ",": ObsidianTokenType.COMMA,
                "(": ObsidianTokenType.LPAREN,
                ")": ObsidianTokenType.RPAREN,
                "*": ObsidianTokenType.STAR,
            }
            if query[pos] in char_map:
                tokens.append(ObsidianToken(char_map[query[pos]], query[pos], pos))
                pos += 1
                continue

            raise SyntaxError(f"Unexpected character '{query[pos]}' at position {pos}")

        tokens.append(ObsidianToken(ObsidianTokenType.EOF, "", pos))
        return tokens


class ObsidianParser:
    """Recursive descent parser for ObsidianQL queries.

    Parses SQL-like query strings into an ObsidianAST representation
    suitable for optimization and execution by the query engine.
    """

    def __init__(self) -> None:
        self._tokens: list[ObsidianToken] = []
        self._pos: int = 0
        self._lexer = ObsidianLexer()

    def _current(self) -> ObsidianToken:
        return self._tokens[self._pos]

    def _advance(self) -> ObsidianToken:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _expect(self, token_type: ObsidianTokenType) -> ObsidianToken:
        token = self._current()
        if token.type != token_type:
            raise SyntaxError(
                f"Expected {token_type.value} but got {token.type.value} "
                f"('{token.value}') at position {token.position}"
            )
        return self._advance()

    def parse(self, query: str) -> ObsidianAST:
        """Parse an ObsidianQL query string into an AST."""
        self._tokens = self._lexer.tokenize(query)
        self._pos = 0

        current = self._current()
        match current.type:
            case ObsidianTokenType.SELECT:
                return self._parse_select()
            case ObsidianTokenType.INSERT:
                return self._parse_insert()
            case ObsidianTokenType.UPDATE:
                return self._parse_update()
            case ObsidianTokenType.DELETE:
                return self._parse_delete()
            case _:
                raise SyntaxError(
                    f"Expected SELECT, INSERT, UPDATE, or DELETE "
                    f"but got '{current.value}' at position {current.position}"
                )

    def _parse_select(self) -> ObsidianAST:
        """Parse a SELECT query."""
        self._expect(ObsidianTokenType.SELECT)
        fields = self._parse_field_list()
        self._expect(ObsidianTokenType.FROM)
        table = self._expect(ObsidianTokenType.IDENTIFIER)

        node = ObsidianAST(
            node_type="SELECT",
            children=[
                ObsidianAST(node_type="FIELDS", children=fields),
                ObsidianAST(node_type="TABLE", value=table.value),
            ],
        )

        if self._current().type == ObsidianTokenType.WHERE:
            node.children.append(self._parse_where_clause())

        return node

    def _parse_insert(self) -> ObsidianAST:
        """Parse an INSERT query."""
        self._expect(ObsidianTokenType.INSERT)
        self._expect(ObsidianTokenType.INTO)
        table = self._expect(ObsidianTokenType.IDENTIFIER)
        self._expect(ObsidianTokenType.VALUES)
        self._expect(ObsidianTokenType.LPAREN)

        values: list[ObsidianAST] = []
        while self._current().type != ObsidianTokenType.RPAREN:
            token = self._advance()
            values.append(ObsidianAST(node_type="VALUE", value=token.value))
            if self._current().type == ObsidianTokenType.COMMA:
                self._advance()

        self._expect(ObsidianTokenType.RPAREN)

        return ObsidianAST(
            node_type="INSERT",
            children=[
                ObsidianAST(node_type="TABLE", value=table.value),
                ObsidianAST(node_type="VALUES", children=values),
            ],
        )

    def _parse_update(self) -> ObsidianAST:
        """Parse an UPDATE query."""
        self._expect(ObsidianTokenType.UPDATE)
        table = self._expect(ObsidianTokenType.IDENTIFIER)
        self._expect(ObsidianTokenType.SET)

        assignments: list[ObsidianAST] = []
        while True:
            col = self._expect(ObsidianTokenType.IDENTIFIER)
            self._expect(ObsidianTokenType.OPERATOR)  # =
            val = self._advance()
            assignments.append(
                ObsidianAST(
                    node_type="ASSIGNMENT",
                    children=[
                        ObsidianAST(node_type="COLUMN", value=col.value),
                        ObsidianAST(node_type="VALUE", value=val.value),
                    ],
                )
            )
            if self._current().type != ObsidianTokenType.COMMA:
                break
            self._advance()

        node = ObsidianAST(
            node_type="UPDATE",
            children=[
                ObsidianAST(node_type="TABLE", value=table.value),
                ObsidianAST(node_type="SET", children=assignments),
            ],
        )

        if self._current().type == ObsidianTokenType.WHERE:
            node.children.append(self._parse_where_clause())

        return node

    def _parse_delete(self) -> ObsidianAST:
        """Parse a DELETE query."""
        self._expect(ObsidianTokenType.DELETE)
        self._expect(ObsidianTokenType.FROM)
        table = self._expect(ObsidianTokenType.IDENTIFIER)

        node = ObsidianAST(
            node_type="DELETE",
            children=[ObsidianAST(node_type="TABLE", value=table.value)],
        )

        if self._current().type == ObsidianTokenType.WHERE:
            node.children.append(self._parse_where_clause())

        return node

    def _parse_field_list(self) -> list[ObsidianAST]:
        """Parse a comma-separated list of field names or *."""
        fields: list[ObsidianAST] = []
        if self._current().type == ObsidianTokenType.STAR:
            fields.append(ObsidianAST(node_type="FIELD", value="*"))
            self._advance()
            return fields

        while True:
            field_token = self._expect(ObsidianTokenType.IDENTIFIER)
            fields.append(ObsidianAST(node_type="FIELD", value=field_token.value))
            if self._current().type != ObsidianTokenType.COMMA:
                break
            self._advance()

        return fields

    def _parse_where_clause(self) -> ObsidianAST:
        """Parse a WHERE clause."""
        self._expect(ObsidianTokenType.WHERE)
        condition = self._parse_condition()
        return ObsidianAST(node_type="WHERE", children=[condition])

    def _parse_condition(self) -> ObsidianAST:
        """Parse a boolean condition with AND/OR operators."""
        left = self._parse_expression()

        while self._current().type in (ObsidianTokenType.AND, ObsidianTokenType.OR):
            op = self._advance()
            right = self._parse_expression()
            left = ObsidianAST(
                node_type=op.type.value, children=[left, right]
            )

        return left

    def _parse_expression(self) -> ObsidianAST:
        """Parse a comparison expression (field operator value)."""
        left_token = self._expect(ObsidianTokenType.IDENTIFIER)
        op_token = self._expect(ObsidianTokenType.OPERATOR)
        right_token = self._advance()

        return ObsidianAST(
            node_type="COMPARISON",
            value=op_token.value,
            children=[
                ObsidianAST(node_type="COLUMN", value=left_token.value),
                ObsidianAST(node_type="VALUE", value=right_token.value),
            ],
        )


class ObsidianOptimizer:
    """Query plan optimizer for ObsidianQL ASTs.

    Applies optimization passes such as constant folding, predicate
    pushdown, and redundant condition elimination.
    """

    def optimize(self, ast: ObsidianAST) -> ObsidianAST:
        """Apply optimization passes to the AST."""
        ast = self._eliminate_redundant_conditions(ast)
        ast = self._push_down_predicates(ast)
        return ast

    def _eliminate_redundant_conditions(self, node: ObsidianAST) -> ObsidianAST:
        """Remove duplicate conditions in AND/OR chains."""
        if node.node_type in ("AND", "OR") and len(node.children) == 2:
            left = self._eliminate_redundant_conditions(node.children[0])
            right = self._eliminate_redundant_conditions(node.children[1])
            if left.node_type == right.node_type and left.value == right.value:
                if all(
                    lc.value == rc.value
                    for lc, rc in zip(left.children, right.children)
                ):
                    return left
            node.children = [left, right]
        return node

    def _push_down_predicates(self, node: ObsidianAST) -> ObsidianAST:
        """Push WHERE conditions closer to the table scan when possible."""
        if node.node_type == "SELECT":
            # Reorder children so WHERE comes right after TABLE for early filtering
            where_nodes = [c for c in node.children if c.node_type == "WHERE"]
            other_nodes = [c for c in node.children if c.node_type != "WHERE"]
            if where_nodes:
                # Place FIELDS first, then TABLE, then WHERE
                node.children = other_nodes + where_nodes
        return node
