"""Tests for astroml.llm.testing.strategies.code_analysis (#1389)."""

from __future__ import annotations

import pytest

from astroml.llm.testing.strategies.code_analysis import CodeAnalysisStrategy

SAMPLE_SOURCE = '''
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def fetch(url: str) -> dict:
    if not url:
        raise ValueError("url required")
    try:
        return {}
    except OSError:
        raise ConnectionError("failed")
    return None


async def fetch_async(url: str) -> dict:
    if not url:
        raise ValueError("url required")
    return {}


@property
def decorated(self):
    return self._value
'''


class TestInit:
    def test_stores_source_code(self):
        strategy = CodeAnalysisStrategy("x = 1")
        assert strategy.source_code == "x = 1"

    def test_raises_syntax_error_for_invalid_source(self):
        with pytest.raises(SyntaxError):
            CodeAnalysisStrategy("def broken(:")


class TestExtractFunctions:
    def test_extracts_name_args_and_docstring(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        functions = strategy.extract_functions()
        by_name = {f["name"]: f for f in functions}

        assert by_name["add"]["args"] == ["a", "b"]
        assert by_name["add"]["docstring"] == "Add two numbers."
        assert by_name["add"]["returns"] is not None

    def test_extracts_async_functions_too(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        functions = strategy.extract_functions()
        names = [f["name"] for f in functions]
        assert "fetch_async" in names

    def test_function_without_docstring_gets_empty_string(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        functions = strategy.extract_functions()
        by_name = {f["name"]: f for f in functions}
        assert by_name["fetch"]["docstring"] == ""

    def test_function_without_return_annotation_has_none(self):
        source = "def plain():\n    return 1\n"
        strategy = CodeAnalysisStrategy(source)
        functions = strategy.extract_functions()
        assert functions[0]["returns"] is None

    def test_records_decorators(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        functions = strategy.extract_functions()
        by_name = {f["name"]: f for f in functions}
        assert len(by_name["decorated"]["decorators"]) == 1

    def test_returns_empty_list_for_source_with_no_functions(self):
        strategy = CodeAnalysisStrategy("x = 1\ny = 2\n")
        assert strategy.extract_functions() == []


class TestIdentifyBranches:
    def test_finds_if_branch_in_named_function(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        branches = strategy.identify_branches("fetch")
        if_branches = [b for b in branches if "test" in b]
        assert len(if_branches) == 1

    def test_finds_exception_handling_branches(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        branches = strategy.identify_branches("fetch")
        exception_branches = [b for b in branches if b.get("type") == "exception"]
        # Both the Try node and its ExceptHandler are walked and counted.
        assert len(exception_branches) == 2

    def test_returns_empty_list_for_function_with_no_branches(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        assert strategy.identify_branches("add") == []

    def test_returns_empty_list_for_nonexistent_function(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        assert strategy.identify_branches("does_not_exist") == []

    def test_returns_empty_list_for_async_function(self):
        # Only ast.FunctionDef is matched, so an async def with the same
        # branching structure yields no branches. Documents current behavior
        # rather than asserting it is desirable.
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        assert strategy.identify_branches("fetch_async") == []


class TestGetReturnPaths:
    def test_single_return_path(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        paths = strategy.get_return_paths("add")
        assert len(paths) == 1
        assert "None" not in paths

    def test_multiple_return_and_raise_paths(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        paths = strategy.get_return_paths("fetch")
        # `return {}` and `return None` dump their literal AST node
        # (ast.dump of the Dict/Constant value), not the string "None";
        # that fallback is only used when there is no Return/Raise at all.
        assert any(p == "Constant(value=None)" for p in paths)
        assert any(p.startswith("raises:") for p in paths)
        assert len(paths) == 4

    def test_function_with_no_return_or_raise_yields_default_none(self):
        source = "def noop():\n    pass\n"
        strategy = CodeAnalysisStrategy(source)
        assert strategy.get_return_paths("noop") == ["None"]

    def test_nonexistent_function_yields_default_none(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        assert strategy.get_return_paths("does_not_exist") == ["None"]

    def test_bare_raise_in_except_clause_raises_type_error(self):
        # get_return_paths() calls ast.dump(child.exc) unconditionally for
        # every ast.Raise node. A bare `raise` (re-raising inside an except
        # clause) has exc=None, and ast.dump(None) raises TypeError. This
        # documents the current crash rather than asserting it is desired
        # behavior; fixing it is out of scope for this test-only issue.
        source = (
            "def reraise():\n"
            "    try:\n"
            "        pass\n"
            "    except ValueError:\n"
            "        raise\n"
        )
        strategy = CodeAnalysisStrategy(source)
        with pytest.raises(TypeError):
            strategy.get_return_paths("reraise")


class TestGetTypeHints:
    def test_extracts_argument_and_return_hints(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        hints = strategy.get_type_hints("add")
        assert set(hints.keys()) == {"a", "b", "return"}

    def test_function_with_no_annotations_yields_empty_dict(self):
        source = "def plain(a, b):\n    return a\n"
        strategy = CodeAnalysisStrategy(source)
        assert strategy.get_type_hints("plain") == {}

    def test_nonexistent_function_yields_empty_dict(self):
        strategy = CodeAnalysisStrategy(SAMPLE_SOURCE)
        assert strategy.get_type_hints("does_not_exist") == {}

    def test_partially_annotated_function_only_includes_annotated_args(self):
        source = "def mixed(a: int, b):\n    return a\n"
        strategy = CodeAnalysisStrategy(source)
        hints = strategy.get_type_hints("mixed")
        assert "a" in hints
        assert "b" not in hints
        assert "return" not in hints
