"""Tests for astroml.llm.code_review.checks.documentation (Issue #1368)."""

from __future__ import annotations

from astroml.llm.code_review.checks.documentation import DocumentationCheck
from astroml.llm.code_review.suggestions import SuggestionCategory, SuggestionSeverity


class TestTodoFixmePatterns:
    """Tests for the regex-based TODO/FIXME checks."""

    def test_todo_without_issue_reference_is_flagged(self) -> None:
        check = DocumentationCheck()
        content = "x = 1  # TODO fix this later\n"

        suggestions = check.check(content, "example.py")

        rule_ids = [s.rule_id for s in suggestions]
        assert "documentation_todo_without_issue" in rule_ids

    def test_todo_with_issue_reference_is_not_flagged(self) -> None:
        check = DocumentationCheck()
        content = "x = 1  # TODO #123 fix this later\n"

        suggestions = check.check(content, "example.py")

        rule_ids = [s.rule_id for s in suggestions]
        assert "documentation_todo_without_issue" not in rule_ids

    def test_fixme_without_issue_reference_is_flagged(self) -> None:
        check = DocumentationCheck()
        content = "x = 1  # FIXME this is broken\n"

        suggestions = check.check(content, "example.py")

        rule_ids = [s.rule_id for s in suggestions]
        assert "documentation_fixme_without_issue" in rule_ids

    def test_fixme_with_issue_reference_is_not_flagged(self) -> None:
        check = DocumentationCheck()
        content = "x = 1  # FIXME #456 this is broken\n"

        suggestions = check.check(content, "example.py")

        rule_ids = [s.rule_id for s in suggestions]
        assert "documentation_fixme_without_issue" not in rule_ids

    def test_line_number_is_reported_correctly(self) -> None:
        check = DocumentationCheck()
        content = "x = 1\ny = 2\n# TODO handle this\n"

        suggestions = check.check(content, "example.py")

        todo_suggestions = [
            s for s in suggestions if s.rule_id == "documentation_todo_without_issue"
        ]
        assert len(todo_suggestions) == 1
        assert todo_suggestions[0].line_number == 3

    def test_multiple_todos_each_flagged_once(self) -> None:
        check = DocumentationCheck()
        content = "# TODO first\n# TODO second\n"

        suggestions = check.check(content, "example.py")

        todo_suggestions = [
            s for s in suggestions if s.rule_id == "documentation_todo_without_issue"
        ]
        assert len(todo_suggestions) == 2

    def test_pattern_suggestion_fields(self) -> None:
        check = DocumentationCheck()
        content = "# TODO cleanup\n"

        suggestions = check.check(content, "my_module.py")

        todo = next(s for s in suggestions if s.rule_id == "documentation_todo_without_issue")
        assert todo.category == SuggestionCategory.DOCUMENTATION
        assert todo.severity == SuggestionSeverity.LOW
        assert todo.file_path == "my_module.py"
        assert todo.suggested_fix == "Add issue reference to TODO comment"

    def test_no_patterns_matched_on_clean_content(self) -> None:
        check = DocumentationCheck()
        content = '"""A clean module."""\n\n\ndef foo() -> None:\n    """Does nothing."""\n'

        suggestions = check.check(content, "clean.py")

        pattern_suggestions = [
            s for s in suggestions if s.rule_id and s.rule_id.startswith("documentation_")
        ]
        assert pattern_suggestions == []


class TestMissingDocstringChecks:
    """Tests for the AST-based missing-docstring checks."""

    def test_function_without_docstring_is_flagged(self) -> None:
        check = DocumentationCheck()
        content = "def foo():\n    return 1\n"

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert len(docstring_suggestions) == 1
        assert "foo" in docstring_suggestions[0].message

    def test_function_with_docstring_is_not_flagged(self) -> None:
        check = DocumentationCheck()
        content = 'def foo():\n    """Does something."""\n    return 1\n'

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert docstring_suggestions == []

    def test_class_without_docstring_is_flagged(self) -> None:
        check = DocumentationCheck()
        content = "class Foo:\n    pass\n"

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert len(docstring_suggestions) == 1
        assert "Foo" in docstring_suggestions[0].message

    def test_async_function_without_docstring_is_flagged(self) -> None:
        check = DocumentationCheck()
        content = "async def foo():\n    return 1\n"

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert len(docstring_suggestions) == 1

    def test_nested_function_without_docstring_is_flagged(self) -> None:
        check = DocumentationCheck()
        content = 'def outer():\n    """Has a docstring."""\n\n    def inner():\n        return 1\n\n    return inner\n'

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert len(docstring_suggestions) == 1
        assert "inner" in docstring_suggestions[0].message

    def test_multiple_missing_docstrings_all_flagged(self) -> None:
        check = DocumentationCheck()
        content = "def foo():\n    pass\n\n\nclass Bar:\n    pass\n"

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        names = {s.message for s in docstring_suggestions}
        assert len(docstring_suggestions) == 2
        assert any("foo" in m for m in names)
        assert any("Bar" in m for m in names)

    def test_docstring_suggestion_fields(self) -> None:
        check = DocumentationCheck()
        content = "def foo():\n    pass\n"

        suggestions = check.check(content, "my_module.py")

        docstring = next(s for s in suggestions if s.rule_id == "missing_docstring")
        assert docstring.category == SuggestionCategory.DOCUMENTATION
        assert docstring.severity == SuggestionSeverity.LOW
        assert docstring.file_path == "my_module.py"
        assert docstring.line_number == 1
        assert docstring.suggested_fix == "Add a docstring to document this function/class"

    def test_module_level_docstring_alone_does_not_satisfy_function(self) -> None:
        """A module docstring is unrelated to ast.get_docstring(FunctionDef)."""
        check = DocumentationCheck()
        content = '"""Module docstring."""\n\n\ndef foo():\n    pass\n'

        suggestions = check.check(content, "example.py")

        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert len(docstring_suggestions) == 1


class TestSyntaxErrorHandling:
    """Tests that invalid Python content is handled gracefully."""

    def test_invalid_syntax_skips_ast_checks_without_raising(self) -> None:
        check = DocumentationCheck()
        content = "def foo(:\n    pass\n"

        suggestions = check.check(content, "broken.py")

        # Should not raise, and should produce no AST-based suggestions.
        docstring_suggestions = [s for s in suggestions if s.rule_id == "missing_docstring"]
        assert docstring_suggestions == []

    def test_invalid_syntax_still_runs_pattern_checks(self) -> None:
        check = DocumentationCheck()
        content = "def foo(:\n    # TODO fix syntax\n"

        suggestions = check.check(content, "broken.py")

        rule_ids = [s.rule_id for s in suggestions]
        assert "documentation_todo_without_issue" in rule_ids


class TestCombinedChecks:
    """Tests combining pattern-based and AST-based results."""

    def test_empty_content_returns_no_suggestions(self) -> None:
        check = DocumentationCheck()
        suggestions = check.check("", "empty.py")
        assert suggestions == []

    def test_combines_pattern_and_docstring_suggestions(self) -> None:
        check = DocumentationCheck()
        content = "# TODO improve this\ndef foo():\n    pass\n"

        suggestions = check.check(content, "example.py")

        rule_ids = {s.rule_id for s in suggestions}
        assert "documentation_todo_without_issue" in rule_ids
        assert "missing_docstring" in rule_ids
