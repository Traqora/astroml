"""Focused tests for astroml.llm.code_review.analyzers.yaml_analyzer.

Covers the public contract of YAMLAnalyzer: pattern detection via
analyze_code and analyze_diff, the four built-in rules, boundary inputs,
and the diff-line extraction logic.
"""
from __future__ import annotations

import pytest

from astroml.llm.code_review.analyzers.yaml_analyzer import YAMLAnalyzer
from astroml.llm.code_review.suggestions import (
    Suggestion,
    SuggestionCategory,
    SuggestionSeverity,
)

FILE_PATH = "config.yaml"


# ─── fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def analyzer() -> YAMLAnalyzer:
    return YAMLAnalyzer()


# ─── initialization ───────────────────────────────────────────────────────────


def test_analyzer_exposes_four_patterns(analyzer: YAMLAnalyzer) -> None:
    assert len(analyzer.patterns) == 4


def test_pattern_keys_are_expected(analyzer: YAMLAnalyzer) -> None:
    expected = {"hardcoded_secret", "debug_enabled", "insecure_port", "missing_quotes"}
    assert set(analyzer.patterns.keys()) == expected


# ─── analyze_code: empty input ────────────────────────────────────────────────


def test_analyze_code_empty_string_returns_empty(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("", FILE_PATH)
    assert result == []


# ─── analyze_code: hardcoded_secret rule ─────────────────────────────────────


def test_hardcoded_secret_password_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("password: supersecret123", FILE_PATH)
    _assert_rule_present(result, "hardcoded_secret")


def test_hardcoded_secret_api_key_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("api_key: abcdefghijk", FILE_PATH)
    _assert_rule_present(result, "hardcoded_secret")


def test_hardcoded_secret_token_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("token: mytoken12345", FILE_PATH)
    _assert_rule_present(result, "hardcoded_secret")


def test_hardcoded_secret_case_insensitive(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("PASSWORD: SUPERSECRET", FILE_PATH)
    _assert_rule_present(result, "hardcoded_secret")


def test_hardcoded_secret_exactly_eight_chars_detected(analyzer: YAMLAnalyzer) -> None:
    # Boundary: pattern requires at least 8 non-whitespace chars in the value.
    result = analyzer.analyze_code("secret: exactly8", FILE_PATH)
    _assert_rule_present(result, "hardcoded_secret")


def test_hardcoded_secret_short_value_not_flagged(analyzer: YAMLAnalyzer) -> None:
    # Value shorter than 8 chars should not trigger the rule.
    result = analyzer.analyze_code("token: short", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "hardcoded_secret" not in rules


def test_hardcoded_secret_short_env_ref_not_flagged(analyzer: YAMLAnalyzer) -> None:
    # ${ENV} is 6 characters — below the threshold.
    result = analyzer.analyze_code("password: ${ENV}", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "hardcoded_secret" not in rules


def test_hardcoded_secret_severity_and_category(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("password: supersecret123", FILE_PATH)
    s = _get_rule(result, "hardcoded_secret")
    assert s.severity == SuggestionSeverity.HIGH
    assert s.category == SuggestionCategory.SECURITY


def test_hardcoded_secret_suggestion_fields(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("password: supersecret123", FILE_PATH)
    s = _get_rule(result, "hardcoded_secret")
    assert s.file_path == FILE_PATH
    assert s.line_number == 1
    assert s.message == "Potentially hardcoded secret in YAML"
    assert s.suggested_fix == "Use environment variable references or secret management"


# ─── analyze_code: debug_enabled rule ────────────────────────────────────────


def test_debug_enabled_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("debug: true", FILE_PATH)
    _assert_rule_present(result, "debug_enabled")


def test_debug_enabled_case_insensitive(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("DEBUG: True", FILE_PATH)
    _assert_rule_present(result, "debug_enabled")


def test_debug_false_not_flagged(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("debug: false", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "debug_enabled" not in rules


def test_debug_enabled_severity_and_category(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("debug: true", FILE_PATH)
    s = _get_rule(result, "debug_enabled")
    assert s.severity == SuggestionSeverity.MEDIUM
    assert s.category == SuggestionCategory.SECURITY


def test_debug_enabled_suggestion_fields(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("debug: true", FILE_PATH)
    s = _get_rule(result, "debug_enabled")
    assert s.message == "Debug mode enabled in configuration"
    assert s.suggested_fix == "Disable debug mode in production configurations"


# ─── analyze_code: insecure_port rule ────────────────────────────────────────


@pytest.mark.parametrize("port", ["80", "8080", "5000"])
def test_insecure_port_detected(analyzer: YAMLAnalyzer, port: str) -> None:
    result = analyzer.analyze_code(f"port: {port}", FILE_PATH)
    _assert_rule_present(result, "insecure_port")


def test_insecure_port_indented_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("  port: 80", FILE_PATH)
    _assert_rule_present(result, "insecure_port")


@pytest.mark.parametrize("port", ["443", "8443", "8081", "9000"])
def test_secure_port_not_flagged(analyzer: YAMLAnalyzer, port: str) -> None:
    result = analyzer.analyze_code(f"port: {port}", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "insecure_port" not in rules


def test_insecure_port_severity_and_category(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("port: 80", FILE_PATH)
    s = _get_rule(result, "insecure_port")
    assert s.severity == SuggestionSeverity.LOW
    assert s.category == SuggestionCategory.SECURITY


def test_insecure_port_suggestion_fields(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("port: 80", FILE_PATH)
    s = _get_rule(result, "insecure_port")
    assert s.message == "Using non-HTTPS port"
    assert s.suggested_fix == "Use HTTPS ports (443, 8443) in production"


# ─── analyze_code: missing_quotes rule ───────────────────────────────────────


def test_missing_quotes_unquoted_string_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("name: myservice", FILE_PATH)
    _assert_rule_present(result, "missing_quotes")


def test_missing_quotes_integer_value_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("retries: 3", FILE_PATH)
    _assert_rule_present(result, "missing_quotes")


def test_missing_quotes_no_value_not_flagged(analyzer: YAMLAnalyzer) -> None:
    # A key with no value (bare key:) should not match.
    result = analyzer.analyze_code("key:", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "missing_quotes" not in rules


def test_missing_quotes_comment_line_not_flagged(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("# just a comment", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "missing_quotes" not in rules


def test_missing_quotes_indented_key_detected(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("  host: localhost", FILE_PATH)
    _assert_rule_present(result, "missing_quotes")


def test_missing_quotes_severity_and_category(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("name: myservice", FILE_PATH)
    s = _get_rule(result, "missing_quotes")
    assert s.severity == SuggestionSeverity.LOW
    assert s.category == SuggestionCategory.STYLE


def test_missing_quotes_suggestion_fields(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("name: myservice", FILE_PATH)
    s = _get_rule(result, "missing_quotes")
    assert s.message == "Unquoted value may cause type ambiguity"
    assert s.suggested_fix == "Quote string values to avoid type ambiguity"


# ─── analyze_code: line numbers ───────────────────────────────────────────────


def test_line_number_starts_at_one(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("debug: true", FILE_PATH)
    s = _get_rule(result, "debug_enabled")
    assert s.line_number == 1


def test_line_number_matches_actual_position(analyzer: YAMLAnalyzer) -> None:
    yaml = "name: myapp\nversion: 1.0\ndebug: true"
    result = analyzer.analyze_code(yaml, FILE_PATH)
    s = _get_rule(result, "debug_enabled")
    assert s.line_number == 3


# ─── analyze_code: return type ────────────────────────────────────────────────


def test_analyze_code_returns_list_of_suggestions(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_code("debug: true", FILE_PATH)
    assert isinstance(result, list)
    assert all(isinstance(s, Suggestion) for s in result)


# ─── analyze_code: multiple rules on one line ─────────────────────────────────


def test_multiple_rules_fire_on_same_line(analyzer: YAMLAnalyzer) -> None:
    # "debug: true" triggers debug_enabled and missing_quotes (unquoted "true").
    result = analyzer.analyze_code("debug: true", FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "debug_enabled" in rules
    assert "missing_quotes" in rules


# ─── analyze_diff: added lines are analyzed ───────────────────────────────────


def test_analyze_diff_added_line_triggers_rule(analyzer: YAMLAnalyzer) -> None:
    diff = "@@ -1,0 +1,1 @@\n+debug: true\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    _assert_rule_present(result, "debug_enabled")


def test_analyze_diff_removed_line_not_analyzed(analyzer: YAMLAnalyzer) -> None:
    diff = "@@ -1,1 +0,0 @@\n-debug: true\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "debug_enabled" not in rules


def test_analyze_diff_context_line_not_analyzed(analyzer: YAMLAnalyzer) -> None:
    # A space-prefixed context line must not be treated as added code.
    diff = "@@ -1,2 +1,2 @@\n debug: true\n+name: myapp\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "debug_enabled" not in rules


def test_analyze_diff_line_number_from_hunk_header(analyzer: YAMLAnalyzer) -> None:
    diff = "@@ -20,0 +15,1 @@\n+debug: true\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    _assert_rule_present(result, "debug_enabled")
    assert _get_rule(result, "debug_enabled").line_number == 15


def test_analyze_diff_empty_diff_returns_empty(analyzer: YAMLAnalyzer) -> None:
    result = analyzer.analyze_diff("", FILE_PATH)
    assert result == []


def test_analyze_diff_file_header_line_not_analyzed(analyzer: YAMLAnalyzer) -> None:
    # +++ lines are diff file headers and must not be treated as added code.
    diff = "+++ b/config.yaml\n@@ -0,0 +1,1 @@\n+name: myapp\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    # Only the genuine added line contributes; the +++ line must not add extras.
    assert all(s.line_number != 0 for s in result)


def test_analyze_diff_returns_list_of_suggestions(analyzer: YAMLAnalyzer) -> None:
    diff = "@@ -1,0 +1,1 @@\n+debug: true\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    assert isinstance(result, list)
    assert all(isinstance(s, Suggestion) for s in result)


def test_analyze_diff_multiple_added_lines(analyzer: YAMLAnalyzer) -> None:
    diff = "@@ -1,0 +1,2 @@\n+debug: true\n+port: 80\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    rules = {s.rule_id for s in result}
    assert "debug_enabled" in rules
    assert "insecure_port" in rules


def test_analyze_diff_line_numbers_increment_across_added_lines(
    analyzer: YAMLAnalyzer,
) -> None:
    diff = "@@ -1,0 +10,2 @@\n+debug: true\n+port: 80\n"
    result = analyzer.analyze_diff(diff, FILE_PATH)
    debug_line = _get_rule(result, "debug_enabled").line_number
    port_line = _get_rule(result, "insecure_port").line_number
    assert debug_line == 10
    assert port_line == 11


# ─── helpers ──────────────────────────────────────────────────────────────────


def _assert_rule_present(suggestions: list[Suggestion], rule_id: str) -> None:
    """Assert that at least one suggestion with the given rule_id exists."""
    matching = [s for s in suggestions if s.rule_id == rule_id]
    assert matching, (
        f"Expected a suggestion with rule_id={rule_id!r} but got none. "
        f"All suggestions: {suggestions}"
    )


def _get_rule(suggestions: list[Suggestion], rule_id: str) -> Suggestion:
    """Return the first suggestion matching rule_id, or fail clearly."""
    for s in suggestions:
        if s.rule_id == rule_id:
            return s
    raise AssertionError(
        f"No suggestion with rule_id={rule_id!r} found. "
        f"All suggestions: {suggestions}"
    )
