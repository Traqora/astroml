"""Focused tests for astroml.llm.code_review.checks.security (#1370)."""

from __future__ import annotations

import pytest

from astroml.llm.code_review.checks.security import BaseCheck, SecurityCheck
from astroml.llm.code_review.suggestions import SuggestionCategory, SuggestionSeverity


@pytest.fixture()
def check() -> SecurityCheck:
    return SecurityCheck()


def test_base_check_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseCheck()  # type: ignore[abstract]


def test_clean_content_produces_no_suggestions(check: SecurityCheck) -> None:
    content = "def add(a, b):\n    return a + b\n"
    assert check.check(content, "clean.py") == []


def test_sql_injection_fstring_detected(check: SecurityCheck) -> None:
    content = 'cursor.execute(f"SELECT * FROM users WHERE id = {user_id}")'
    suggestions = check.check(content, "db.py")

    matches = [s for s in suggestions if s.rule_id == "security_sql_injection_fstring"]
    assert len(matches) == 1
    assert matches[0].severity == SuggestionSeverity.HIGH
    assert matches[0].category == SuggestionCategory.SECURITY
    assert matches[0].file_path == "db.py"
    assert matches[0].line_number == 1


def test_xss_render_with_safe_filter_detected(check: SecurityCheck) -> None:
    content = "return render(user_bio | safe)"
    suggestions = check.check(content, "views.py")
    assert any(s.rule_id == "security_xss_render" for s in suggestions)


def test_hardcoded_password_detected(check: SecurityCheck) -> None:
    content = 'password = "super-secret-value"'
    suggestions = check.check(content, "config.py")
    matches = [s for s in suggestions if s.rule_id == "security_hardcoded_password"]
    assert len(matches) == 1


def test_short_password_value_is_not_flagged(check: SecurityCheck) -> None:
    # Pattern requires at least 8 characters inside the quotes.
    content = 'password = "short1"'
    suggestions = check.check(content, "config.py")
    assert not any(s.rule_id == "security_hardcoded_password" for s in suggestions)


def test_weak_hash_md5_detected(check: SecurityCheck) -> None:
    content = "digest = md5(data).hexdigest()"
    suggestions = check.check(content, "hashing.py")
    matches = [s for s in suggestions if s.rule_id == "security_weak_hash"]
    assert len(matches) == 1
    assert matches[0].severity == SuggestionSeverity.MEDIUM


def test_weak_hash_sha1_detected(check: SecurityCheck) -> None:
    content = "digest = sha1(data).hexdigest()"
    suggestions = check.check(content, "hashing.py")
    assert any(s.rule_id == "security_weak_hash" for s in suggestions)


def test_insecure_random_import_detected(check: SecurityCheck) -> None:
    content = "import random\n"
    suggestions = check.check(content, "tokens.py")
    assert any(s.rule_id == "security_random_not_crypto" for s in suggestions)


def test_random_submodule_import_not_flagged(check: SecurityCheck) -> None:
    # Pattern anchors on `import random` at end-of-line; `import random.something`
    # or `from random import choice` should not match.
    content = "from random import choice\n"
    suggestions = check.check(content, "tokens.py")
    assert not any(s.rule_id == "security_random_not_crypto" for s in suggestions)


def test_ssl_verify_disabled_detected(check: SecurityCheck) -> None:
    content = "requests.get(url, verify=False)"
    suggestions = check.check(content, "http_client.py")
    matches = [s for s in suggestions if s.rule_id == "security_verify_disabled_ssl"]
    assert len(matches) == 1
    assert matches[0].severity == SuggestionSeverity.HIGH


def test_pattern_matching_is_case_insensitive(check: SecurityCheck) -> None:
    content = "DIGEST = MD5(data).hexdigest()"
    suggestions = check.check(content, "hashing.py")
    assert any(s.rule_id == "security_weak_hash" for s in suggestions)


def test_line_numbers_are_one_indexed_and_accurate(check: SecurityCheck) -> None:
    content = "x = 1\ny = 2\nrequests.get(url, verify=False)\n"
    suggestions = check.check(content, "multi.py")
    matches = [s for s in suggestions if s.rule_id == "security_verify_disabled_ssl"]
    assert len(matches) == 1
    assert matches[0].line_number == 3


def test_multiple_vulnerabilities_on_different_lines_all_reported(
    check: SecurityCheck,
) -> None:
    content = (
        'password = "hardcoded-secret"\n'
        "digest = md5(data).hexdigest()\n"
        "requests.get(url, verify=False)\n"
    )
    suggestions = check.check(content, "multi.py")
    rule_ids = {s.rule_id for s in suggestions}
    assert "security_hardcoded_password" in rule_ids
    assert "security_weak_hash" in rule_ids
    assert "security_verify_disabled_ssl" in rule_ids


def test_empty_content_produces_no_suggestions(check: SecurityCheck) -> None:
    assert check.check("", "empty.py") == []
