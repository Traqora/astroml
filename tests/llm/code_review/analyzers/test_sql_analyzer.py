"""Focused tests for astroml.llm.code_review.analyzers.sql_analyzer.

Covers the public contract of SQLAnalyzer: pattern detection via
analyze_code and analyze_diff, the five built-in rules, boundary inputs,
and the diff-line extraction logic.
"""
from __future__ import annotations

import pytest

from astroml.llm.code_review.analyzers.sql_analyzer import SQLAnalyzer
from astroml.llm.code_review.suggestions import (
    Suggestion,
    SuggestionCategory,
    SuggestionSeverity,
)

FILE_PATH = "query.sql"


# ─── fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def analyzer() -> SQLAnalyzer:
    return SQLAnalyzer()


# ─── initialization ──────────────────────────────────────────────────────────


def test_analyzer_exposes_five_patterns(analyzer: SQLAnalyzer) -> None:
    assert len(analyzer.patterns) == 5


def test_pattern_keys_are_expected(analyzer: SQLAnalyzer) -> None:
    expected = {
        "select_star",
        "missing_where",
        "n_plus_one",
        "implicit_join",
        "like_leading_wildcard",
    }
    assert set(analyzer.patterns.keys()) == expected


# ─── analyze_code: clean input returns no suggestions ───────────────────────


def test_analyze_code_clean_sql_returns_empty(analyzer: SQLAnalyzer) -> None:
    sql = "SELECT id, name FROM users WHERE id = 1;"
    result = analyzer.analyze_code(sql, FILE_PATH)
    assert result == []


def test_analyze_code_empty_string_returns_empty(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("", FILE_PATH)
    assert result == []


# ─── analyze_code: select_star rule ─────────────────────────────────────────


def test_select_star_detected(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT * FROM orders;", FILE_PATH)
    _assert_single(result, rule_id="select_star")


def test_select_star_case_insensitive(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("select * from orders;", FILE_PATH)
    _assert_single(result, rule_id="select_star")


def test_select_star_severity_and_category(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT * FROM t;", FILE_PATH)
    s = result[0]
    assert s.severity == SuggestionSeverity.MEDIUM
    assert s.category == SuggestionCategory.PERFORMANCE


def test_select_star_suggestion_fields(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT * FROM t;", FILE_PATH)
    s = result[0]
    assert s.file_path == FILE_PATH
    assert s.line_number == 1
    assert s.message == "SELECT * can impact performance"
    assert s.suggested_fix == "Specify only the columns you need"


# ─── analyze_code: missing_where rule ───────────────────────────────────────


def test_delete_without_where_detected(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("DELETE FROM users u;", FILE_PATH)
    _assert_single(result, rule_id="missing_where")


def test_update_without_where_detected(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("UPDATE users SET active = 0 x;", FILE_PATH)
    _assert_single(result, rule_id="missing_where")


def test_missing_where_severity_and_category(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("DELETE FROM users u;", FILE_PATH)
    s = result[0]
    assert s.severity == SuggestionSeverity.HIGH
    assert s.category == SuggestionCategory.SECURITY


# ─── analyze_code: n_plus_one rule ──────────────────────────────────────────


def test_n_plus_one_detected(analyzer: SQLAnalyzer) -> None:
    sql = "SELECT id FROM orders WHERE customer_id IN (SELECT id FROM customers);"
    result = analyzer.analyze_code(sql, FILE_PATH)
    _assert_single(result, rule_id="n_plus_one")


def test_n_plus_one_case_insensitive(analyzer: SQLAnalyzer) -> None:
    sql = "select id from t where x in (select id from s);"
    result = analyzer.analyze_code(sql, FILE_PATH)
    _assert_single(result, rule_id="n_plus_one")


def test_n_plus_one_severity_and_category(analyzer: SQLAnalyzer) -> None:
    sql = "SELECT id FROM t WHERE x IN (SELECT id FROM s);"
    result = analyzer.analyze_code(sql, FILE_PATH)
    s = result[0]
    assert s.severity == SuggestionSeverity.MEDIUM
    assert s.category == SuggestionCategory.PERFORMANCE


# ─── analyze_code: implicit_join rule ───────────────────────────────────────


def test_implicit_join_detected(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT * FROM orders, customers;", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "implicit_join" in rules


def test_implicit_join_case_insensitive(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("select a from t1, t2;", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "implicit_join" in rules


def test_implicit_join_severity_and_category(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT a FROM t1, t2;", FILE_PATH)
    s = next(s for s in result if s.rule_id == "implicit_join")
    assert s.severity == SuggestionSeverity.LOW
    assert s.category == SuggestionCategory.STYLE


# ─── analyze_code: like_leading_wildcard rule ────────────────────────────────


def test_like_leading_wildcard_detected(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT id FROM t WHERE name LIKE '%smith';", FILE_PATH)
    _assert_single(result, rule_id="like_leading_wildcard")


def test_like_leading_wildcard_case_insensitive(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("select id from t where name like '%smith';", FILE_PATH)
    _assert_single(result, rule_id="like_leading_wildcard")


def test_like_leading_wildcard_severity_and_category(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT id FROM t WHERE name LIKE '%smith';", FILE_PATH)
    s = result[0]
    assert s.severity == SuggestionSeverity.MEDIUM
    assert s.category == SuggestionCategory.PERFORMANCE


def test_like_trailing_wildcard_not_flagged(analyzer: SQLAnalyzer) -> None:
    # Trailing wildcard is fine for index usage; should not trigger the rule.
    result = analyzer.analyze_code("SELECT id FROM t WHERE name LIKE 'smith%';", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "like_leading_wildcard" not in rules


# ─── analyze_code: line numbers ──────────────────────────────────────────────


def test_line_number_matches_position(analyzer: SQLAnalyzer) -> None:
    sql = "SELECT id FROM users;\nSELECT * FROM orders;"
    result = analyzer.analyze_code(sql, FILE_PATH)
    _assert_single(result, rule_id="select_star")
    assert result[0].line_number == 2


def test_line_number_first_line(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT * FROM t;", FILE_PATH)
    assert result[0].line_number == 1


# ─── analyze_code: multiple issues on one line ───────────────────────────────


def test_multiple_rules_fire_on_same_line(analyzer: SQLAnalyzer) -> None:
    # SELECT * triggers select_star; IN (SELECT …) triggers n_plus_one.
    sql = "SELECT * FROM t WHERE x IN (SELECT id FROM s);"
    result = analyzer.analyze_code(sql, FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "select_star" in rules
    assert "n_plus_one" in rules


# ─── analyze_code: return type is list[Suggestion] ───────────────────────────


def test_analyze_code_returns_list(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_code("SELECT * FROM t;", FILE_PATH)
    assert isinstance(result, list)
    assert all(isinstance(s, Suggestion) for s in result)


# ─── analyze_diff: added lines are analyzed ──────────────────────────────────


def test_analyze_diff_added_line_triggers_rule(analyzer: SQLAnalyzer) -> None:
    diff = (
        "@@ -1,0 +1,1 @@\n"
        "+SELECT * FROM orders;\n"
    )
    result = analyzer.analyze_diff(diff, FILE_PATH)
    _assert_single(result, rule_id="select_star")


def test_analyze_diff_removed_line_not_analyzed(analyzer: SQLAnalyzer) -> None:
    diff = (
        "@@ -1,1 +0,0 @@\n"
        "-SELECT * FROM orders;\n"
    )
    result = analyzer.analyze_diff(diff, FILE_PATH)
    assert result == []


def test_analyze_diff_context_line_not_analyzed(analyzer: SQLAnalyzer) -> None:
    diff = (
        "@@ -1,2 +1,2 @@\n"
        " SELECT * FROM orders;\n"  # context line (space prefix)
        "+SELECT id FROM t;\n"
    )
    result = analyzer.analyze_diff(diff, FILE_PATH)
    assert result == []


def test_analyze_diff_line_number_from_hunk_header(analyzer: SQLAnalyzer) -> None:
    diff = (
        "@@ -10,0 +42,1 @@\n"
        "+SELECT * FROM t;\n"
    )
    result = analyzer.analyze_diff(diff, FILE_PATH)
    _assert_single(result, rule_id="select_star")
    assert result[0].line_number == 42


def test_analyze_diff_empty_diff_returns_empty(analyzer: SQLAnalyzer) -> None:
    result = analyzer.analyze_diff("", FILE_PATH)
    assert result == []


def test_analyze_diff_returns_list_of_suggestions(analyzer: SQLAnalyzer) -> None:
    diff = "@@ -1,0 +1,1 @@\n+SELECT * FROM t;\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    assert isinstance(result, list)
    assert all(isinstance(s, Suggestion) for s in result)


def test_analyze_diff_file_header_line_not_analyzed(analyzer: SQLAnalyzer) -> None:
    # +++ lines are file headers and must not be treated as added code.
    diff = (
        "+++ b/query.sql\n"
        "@@ -0,0 +1,1 @@\n"
        "+SELECT id FROM t;\n"
    )
    result = analyzer.analyze_diff(diff, FILE_PATH)
    assert result == []


# ─── analyze_diff: multiple added lines ──────────────────────────────────────


def test_analyze_diff_multiple_added_lines(analyzer: SQLAnalyzer) -> None:
    diff = (
        "@@ -1,0 +1,2 @@\n"
        "+SELECT * FROM orders;\n"
        "+DELETE FROM users u;\n"
    )
    result = analyzer.analyze_diff(diff, FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "select_star" in rules
    assert "missing_where" in rules


# ─── helpers ─────────────────────────────────────────────────────────────────


def _assert_single(suggestions: list[Suggestion], *, rule_id: str) -> None:
    """Assert that exactly one suggestion with the given rule_id is present."""
    matching = [s for s in suggestions if s.rule_id == rule_id]
    assert len(matching) == 1, (
        f"Expected exactly one suggestion with rule_id={rule_id!r}, "
        f"got {len(matching)}: {suggestions}"
    )
