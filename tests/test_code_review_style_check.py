"""Focused tests for astroml.llm.code_review.checks.style (#1371)."""

from __future__ import annotations

import pytest

from astroml.llm.code_review.checks.security import BaseCheck
from astroml.llm.code_review.checks.style import StyleCheck
from astroml.llm.code_review.suggestions import SuggestionCategory, SuggestionSeverity


@pytest.fixture()
def check() -> StyleCheck:
    return StyleCheck()


def test_style_check_is_a_base_check(check: StyleCheck) -> None:
    assert isinstance(check, BaseCheck)


def test_clean_short_line_produces_no_suggestions(check: StyleCheck) -> None:
    content = "x = 1\n"
    assert check.check(content, "clean.py") == []


def test_line_too_long_detected(check: StyleCheck) -> None:
    content = "x = " + "a" * 130
    suggestions = check.check(content, "long.py")
    matches = [s for s in suggestions if s.rule_id == "style_line_too_long"]
    assert len(matches) == 1
    assert matches[0].severity == SuggestionSeverity.LOW
    assert matches[0].category == SuggestionCategory.STYLE
    assert matches[0].file_path == "long.py"
    assert matches[0].line_number == 1


def test_short_line_not_flagged_as_too_long(check: StyleCheck) -> None:
    content = "x = 1"
    suggestions = check.check(content, "short.py")
    assert not any(s.rule_id == "style_line_too_long" for s in suggestions)


def test_trailing_whitespace_detected(check: StyleCheck) -> None:
    content = "x = 1   "
    suggestions = check.check(content, "trailing.py")
    assert any(s.rule_id == "style_trailing_whitespace" for s in suggestions)


def test_no_trailing_whitespace_not_flagged(check: StyleCheck) -> None:
    content = "x = 1"
    suggestions = check.check(content, "clean.py")
    assert not any(s.rule_id == "style_trailing_whitespace" for s in suggestions)


def test_magic_number_detected(check: StyleCheck) -> None:
    content = "timeout = 42"
    suggestions = check.check(content, "magic.py")
    assert any(s.rule_id == "style_magic_number" for s in suggestions)


def test_single_digit_not_flagged_as_magic_number(check: StyleCheck) -> None:
    # Pattern requires 2+ consecutive digits.
    content = "count = 5"
    suggestions = check.check(content, "ok.py")
    assert not any(s.rule_id == "style_magic_number" for s in suggestions)


def test_camel_case_variable_detected(check: StyleCheck) -> None:
    content = "myVariable = 1"
    suggestions = check.check(content, "camel.py")
    assert any(s.rule_id == "style_camel_case_variable" for s in suggestions)


def test_snake_case_variable_not_flagged(check: StyleCheck) -> None:
    content = "my_variable = 1"
    suggestions = check.check(content, "snake.py")
    assert not any(s.rule_id == "style_camel_case_variable" for s in suggestions)


def test_unused_import_heuristic_detected(check: StyleCheck) -> None:
    content = "import os"
    suggestions = check.check(content, "imports.py")
    assert any(s.rule_id == "style_unused_import" for s in suggestions)


def test_from_import_not_flagged_by_unused_import_heuristic(check: StyleCheck) -> None:
    # Pattern anchors on `^import\s+\w+`, so `from x import y` should not match.
    content = "from os import path"
    suggestions = check.check(content, "imports.py")
    assert not any(s.rule_id == "style_unused_import" for s in suggestions)


def test_commented_out_code_detected(check: StyleCheck) -> None:
    content = "# x = compute(a, b)"
    suggestions = check.check(content, "commented.py")
    assert any(s.rule_id == "style_commented_code" for s in suggestions)


def test_plain_prose_comment_not_flagged_as_commented_code(check: StyleCheck) -> None:
    content = "# this explains the function below"
    suggestions = check.check(content, "docs.py")
    assert not any(s.rule_id == "style_commented_code" for s in suggestions)


def test_line_numbers_are_one_indexed_and_accurate(check: StyleCheck) -> None:
    content = "a = 1\nb = 2\nmyVariable = 3\n"
    suggestions = check.check(content, "multi.py")
    matches = [s for s in suggestions if s.rule_id == "style_camel_case_variable"]
    assert len(matches) == 1
    assert matches[0].line_number == 3


def test_a_single_line_can_trigger_multiple_rules(check: StyleCheck) -> None:
    # camelCase variable assigned a 2+ digit "magic number".
    content = "myValue = 42"
    suggestions = check.check(content, "multi_rule.py")
    rule_ids = {s.rule_id for s in suggestions}
    assert "style_camel_case_variable" in rule_ids
    assert "style_magic_number" in rule_ids


def test_empty_content_produces_no_suggestions(check: StyleCheck) -> None:
    assert check.check("", "empty.py") == []


def test_every_suggestion_has_a_suggested_fix(check: StyleCheck) -> None:
    content = "myVariable = 42   \n# old_code = 1"
    suggestions = check.check(content, "many.py")
    assert len(suggestions) > 0
    for suggestion in suggestions:
        assert suggestion.suggested_fix
