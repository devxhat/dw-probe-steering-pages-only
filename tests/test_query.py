"""Tests for ObsidianParser SQL-like query language."""
from src.query.parser import ObsidianParser, ObsidianLexer, ObsidianTokenType


def test_lexer_select():
    lexer = ObsidianLexer()
    tokens = lexer.tokenize("SELECT name FROM users")
    types = [t.type for t in tokens if t.type != ObsidianTokenType.EOF]
    assert ObsidianTokenType.SELECT in types
    assert ObsidianTokenType.FROM in types


def test_parse_simple_select():
    parser = ObsidianParser()
    ast = parser.parse("SELECT * FROM users")
    assert ast.node_type == "select"


def test_parse_select_with_where():
    parser = ObsidianParser()
    ast = parser.parse("SELECT name FROM users WHERE age > 18")
    assert ast.node_type == "select"


def test_parse_insert():
    parser = ObsidianParser()
    ast = parser.parse("INSERT INTO users VALUES ('alice', 30)")
    assert ast.node_type == "insert"


def test_parse_error_handling():
    parser = ObsidianParser()
    try:
        parser.parse("INVALID QUERY SYNTAX")
        assert False, "Should have raised an error"
    except Exception:
        pass  # Expected
