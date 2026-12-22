"""Focused tests for astroml.llm.code_review.analyzers.python_analyzer (issue #1363).

Covers the public contract of CodeContext and PythonAnalyzer: initialization,
security and performance pattern matching, AST complexity and docstring checks,
syntax-error graceful fallback, and git diff line extraction.
"""

from __future__ import annotations

import pytest

from astroml.llm.code_review.analyzers.python_analyzer import (
    CodeContext,
    PythonAnalyzer,
)
from astroml.llm.code_review.suggestions import (
    Suggestion,
    SuggestionCategory,
    SuggestionSeverity,
)

FILE_PATH = "app/service.py"


@pytest.fixture
def analyzer() -> PythonAnalyzer:
    return PythonAnalyzer()


class TestCodeContextAndInit:
    """Dataclass defaults and analyzer rule registry initialization."""

    def test_code_context_defaults_and_custom_offset(self) -> None:
        ctx_default = CodeContext(file_path=FILE_PATH, content="x = 1")
        assert ctx_default.file_path == FILE_PATH
        assert ctx_default.content == "x = 1"
        assert ctx_default.line_offset == 0

        ctx_offset = CodeContext(file_path=FILE_PATH, content="x = 1", line_offset=42)
        assert ctx_offset.line_offset == 42

    def test_security_and_performance_pattern_keys(self, analyzer: PythonAnalyzer) -> None:
        assert set(analyzer.security_patterns.keys()) == {
            "sql_injection",
            "eval_usage",
            "exec_usage",
            "shell_injection",
            "hardcoded_secrets",
        }
        assert set(analyzer.performance_patterns.keys()) == {
            "string_concatenation",
            "global_import",
        }


class TestAnalyzeCodeCleanAndEmpty:
    """Clean documented code and empty strings produce no suggestions."""

    def test_empty_string_returns_empty(self, analyzer: PythonAnalyzer) -> None:
        assert analyzer.analyze_code("", FILE_PATH) == []

    def test_clean_documented_function_returns_empty(self, analyzer: PythonAnalyzer) -> None:
        code = (
            "def add(a: int, b: int) -> int:\n"
            '    """Return the sum of two integers."""\n'
            "    return a + b\n"
        )
        assert analyzer.analyze_code(code, FILE_PATH) == []


class TestSecurityRules:
    """Positive and negative cases for all five security regex rules."""

    @pytest.mark.parametrize(
        "line",
        [
            'cursor.execute(f"SELECT * FROM users WHERE id = {uid}")',
            "cursor.executemany(f'INSERT INTO t VALUES ({val})')",
            'cursor.EXECUTE(f"DELETE FROM t WHERE id = {uid}")',
        ],
    )
    def test_sql_injection_detected(self, analyzer: PythonAnalyzer, line: str) -> None:
        suggestions = analyzer.analyze_code(line, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "sql_injection"]
        assert len(matches) == 1
        s = matches[0]
        assert isinstance(s, Suggestion)
        assert s.category == SuggestionCategory.SECURITY
        assert s.severity == SuggestionSeverity.HIGH
        assert s.file_path == FILE_PATH
        assert s.line_number == 1
        assert "SQL injection" in s.message
        assert "parameterized" in s.suggested_fix

    def test_parameterized_execute_not_flagged_as_sql_injection(
        self, analyzer: PythonAnalyzer
    ) -> None:
        code = 'cursor.execute("SELECT * FROM users WHERE id = %s", (uid,))'
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "sql_injection"]

    @pytest.mark.parametrize("line", ["result = eval(expr)", "EVAL( user_input )"])
    def test_eval_usage_detected(self, analyzer: PythonAnalyzer, line: str) -> None:
        suggestions = analyzer.analyze_code(line, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "eval_usage"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.SECURITY
        assert matches[0].severity == SuggestionSeverity.HIGH
        assert "eval()" in matches[0].message

    def test_literal_eval_not_flagged_by_word_boundary(self, analyzer: PythonAnalyzer) -> None:
        suggestions = analyzer.analyze_code("val = ast.literal_eval(raw)", FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "eval_usage"]

    @pytest.mark.parametrize("line", ["exec(code_str)", "EXEC(payload)"])
    def test_exec_usage_detected(self, analyzer: PythonAnalyzer, line: str) -> None:
        suggestions = analyzer.analyze_code(line, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "exec_usage"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.SECURITY
        assert matches[0].severity == SuggestionSeverity.HIGH
        assert "exec()" in matches[0].message

    def test_execute_not_flagged_as_exec_usage(self, analyzer: PythonAnalyzer) -> None:
        suggestions = analyzer.analyze_code("db.execute('SELECT 1')", FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "exec_usage"]

    @pytest.mark.parametrize(
        "line",
        [
            'os.system(f"rm -rf {target}")',
            'subprocess.call(f"ls {path}", shell=True)',
            'subprocess.run(f"echo {msg}", shell=True)',
            'subprocess.Popen(f"cat {fname}", shell=True)',
        ],
    )
    def test_shell_injection_detected(self, analyzer: PythonAnalyzer, line: str) -> None:
        suggestions = analyzer.analyze_code(line, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "shell_injection"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.SECURITY
        assert matches[0].severity == SuggestionSeverity.HIGH
        assert "Shell injection" in matches[0].message

    def test_subprocess_list_args_not_flagged_as_shell_injection(
        self, analyzer: PythonAnalyzer
    ) -> None:
        suggestions = analyzer.analyze_code('subprocess.run(["ls", path], check=True)', FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "shell_injection"]

    @pytest.mark.parametrize(
        "line",
        [
            'password = "supersecret"',
            "api_key = '12345678'",
            'SECRET = "abcdefghij"',
            'token = "tok_12345678"',
        ],
    )
    def test_hardcoded_secrets_detected_at_8_plus_chars(
        self, analyzer: PythonAnalyzer, line: str
    ) -> None:
        suggestions = analyzer.analyze_code(line, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "hardcoded_secrets"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.SECURITY
        assert matches[0].severity == SuggestionSeverity.HIGH

    def test_hardcoded_secrets_ignores_short_values_under_8_chars(
        self, analyzer: PythonAnalyzer
    ) -> None:
        suggestions = analyzer.analyze_code('password = "1234567"', FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "hardcoded_secrets"]


class TestPerformanceRules:
    """Positive and negative cases for performance patterns."""

    @pytest.mark.parametrize("line", ['out += "abc"', "out += 'xyz'"])
    def test_string_concatenation_detected(self, analyzer: PythonAnalyzer, line: str) -> None:
        suggestions = analyzer.analyze_code(line, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "string_concatenation"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.PERFORMANCE
        assert matches[0].severity == SuggestionSeverity.MEDIUM

    def test_numeric_addition_not_flagged_as_string_concatenation(
        self, analyzer: PythonAnalyzer
    ) -> None:
        suggestions = analyzer.analyze_code("total += 1", FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "string_concatenation"]

    def test_global_import_detected_and_from_import_ignored(self, analyzer: PythonAnalyzer) -> None:
        code = "import os\nfrom pathlib import Path\n"
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "global_import"]
        assert len(matches) == 1
        assert matches[0].line_number == 1
        assert matches[0].category == SuggestionCategory.PERFORMANCE
        assert matches[0].severity == SuggestionSeverity.LOW


class TestAstAnalysis:
    """AST-based cyclomatic complexity, missing docstring, and SyntaxError fallback."""

    def test_missing_docstring_flagged_with_function_line_number(
        self, analyzer: PythonAnalyzer
    ) -> None:
        code = "# header\n\ndef compute(x):\n    return x * 2\n"
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.DOCUMENTATION
        assert matches[0].severity == SuggestionSeverity.LOW
        assert matches[0].line_number == 3
        assert "compute" in matches[0].message

    def test_complexity_at_exact_threshold_10_not_flagged(self, analyzer: PythonAnalyzer) -> None:
        # Base complexity 1 + 9 if-branches == 10 (not > 10)
        branches = "\n".join(f"    if x == {i}:\n        return {i}" for i in range(9))
        code = f'def boundary_fn(x):\n    """Exact threshold."""\n{branches}\n    return -1\n'
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        assert not [s for s in suggestions if s.rule_id == "high_complexity"]
        assert not [s for s in suggestions if s.rule_id == "missing_docstring"]

    def test_complexity_above_10_flagged_across_branch_node_types(
        self, analyzer: PythonAnalyzer
    ) -> None:
        # Base 1 + 7 if + 1 for + 1 while + 1 except + 1 nested if = 12 > 10
        code = (
            "def complex_fn(items):\n"
            '    """Complex function."""\n'
            "    total = 0\n"
            "    for item in items:\n"
            "        while total < 1:\n"
            "            total += 1\n"
            "        try:\n"
            "            if item == 1: total += 1\n"
            "            if item == 2: total += 1\n"
            "            if item == 3: total += 1\n"
            "            if item == 4: total += 1\n"
            "            if item == 5: total += 1\n"
            "            if item == 6: total += 1\n"
            "            if item == 7: total += 1\n"
            "            if item == 8: total += 1\n"
            "        except ValueError:\n"
            "            pass\n"
            "    return total\n"
        )
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        matches = [s for s in suggestions if s.rule_id == "high_complexity"]
        assert len(matches) == 1
        assert matches[0].category == SuggestionCategory.COMPLEXITY
        assert matches[0].severity == SuggestionSeverity.MEDIUM
        assert matches[0].line_number == 1
        assert "complex_fn" in matches[0].message
        assert "(12)" in matches[0].message

    def test_nested_functions_are_both_visited(self, analyzer: PythonAnalyzer) -> None:
        code = "def outer():\n    def inner():\n        return 1\n    return inner()\n"
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        missing = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert {s.line_number for s in missing} == {1, 2}

    def test_syntax_error_skips_ast_but_keeps_line_pattern_suggestions(
        self, analyzer: PythonAnalyzer
    ) -> None:
        code = "def broken(:\n    eval(payload)\n"
        suggestions = analyzer.analyze_code(code, FILE_PATH)
        rule_ids = [s.rule_id for s in suggestions]
        assert "eval_usage" in rule_ids
        assert "missing_docstring" not in rule_ids
        assert "high_complexity" not in rule_ids


class TestAnalyzeDiff:
    """Git diff parsing: added lines, hunk line tracking, removed/header skipping."""

    def test_empty_diff_returns_empty(self, analyzer: PythonAnalyzer) -> None:
        assert analyzer.analyze_diff("", FILE_PATH) == []

    def test_only_added_lines_flagged_with_accurate_hunk_line_numbers(
        self, analyzer: PythonAnalyzer
    ) -> None:
        diff = (
            "--- a/app/service.py\n"
            "+++ b/app/service.py\n"
            "@@ -10,4 +20,5 @@ def run():\n"
            " context_line = eval(old_ignored)\n"
            "-removed_secret = '1234567890'\n"
            "+password = 'topsecret123'\n"
            " safe_context = 1\n"
            "+x = eval(user_input)\n"
            "\\ No newline at end of file\n"
            "+out += 'piece'\n"
        )
        suggestions = analyzer.analyze_diff(diff, FILE_PATH)

        assert [(s.rule_id, s.line_number, s.file_path) for s in suggestions] == [
            ("hardcoded_secrets", 21, FILE_PATH),
            ("eval_usage", 23, FILE_PATH),
            ("string_concatenation", 24, FILE_PATH),
        ]

    def test_multiple_hunks_reset_line_numbers_independently(
        self, analyzer: PythonAnalyzer
    ) -> None:
        diff = "@@ -1,2 +5,2 @@\n+eval(a)\n@@ -40,2 +100,2 @@\n+exec(b)\n"
        suggestions = analyzer.analyze_diff(diff, FILE_PATH)
        assert [(s.rule_id, s.line_number) for s in suggestions] == [
            ("eval_usage", 5),
            ("exec_usage", 100),
        ]
