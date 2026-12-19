"""Tests for astroml.llm.testing.strategies.docstring (#1390)."""

from __future__ import annotations

from astroml.llm.testing.strategies.docstring import DocstringStrategy


class TestExtractExamples:
    def test_extracts_fenced_python_code_block(self):
        doc = "Does a thing.\n\n```python\nresult = add(1, 2)\n```\n"
        strategy = DocstringStrategy(doc)
        examples = strategy.extract_examples()
        code_blocks = [e for e in examples if e["type"] == "code_block"]
        assert len(code_blocks) == 1
        assert code_blocks[0]["code"] == "result = add(1, 2)"

    def test_extracts_fenced_block_without_language_tag(self):
        doc = "```\nx = 1\n```\n"
        strategy = DocstringStrategy(doc)
        examples = strategy.extract_examples()
        code_blocks = [e for e in examples if e["type"] == "code_block"]
        assert len(code_blocks) == 1

    def test_extracts_doctest_lines(self):
        doc = ">>> add(1, 2)\n3\n"
        strategy = DocstringStrategy(doc)
        examples = strategy.extract_examples()
        doctests = [e for e in examples if e["type"] == "doctest"]
        assert len(doctests) == 1
        assert doctests[0]["code"] == "add(1, 2)"

    def test_extracts_multiline_doctest_with_continuation(self):
        # The capturing group consumes leading whitespace after the ">>>"/
        # "..." marker, so a continuation line's own indentation is not
        # preserved in the extracted code.
        doc = ">>> if True:\n...     pass\n"
        strategy = DocstringStrategy(doc)
        examples = strategy.extract_examples()
        doctests = [e for e in examples if e["type"] == "doctest"]
        assert doctests[0]["code"] == "if True:\npass"

    def test_returns_empty_list_for_docstring_with_no_examples(self):
        strategy = DocstringStrategy("Just a plain description.")
        assert strategy.extract_examples() == []

    def test_extracts_both_code_block_and_doctest_when_both_present(self):
        doc = "```python\nx = 1\n```\n>>> x\n1\n"
        strategy = DocstringStrategy(doc)
        examples = strategy.extract_examples()
        types = {e["type"] for e in examples}
        assert types == {"code_block", "doctest"}


class TestExtractParams:
    def test_extracts_sphinx_style_param(self):
        doc = ":param amount: The amount to add.\n"
        strategy = DocstringStrategy(doc)
        params = strategy.extract_params()
        assert params == [{"name": "amount", "description": "The amount to add."}]

    def test_extracts_multiple_sphinx_style_params(self):
        doc = ":param a: first value\n:param b: second value\n"
        strategy = DocstringStrategy(doc)
        params = strategy.extract_params()
        names = [p["name"] for p in params]
        assert names == ["a", "b"]

    def test_extracts_google_style_args_block(self):
        doc = "Args:\n    amount: The amount to add.\n    label: A name.\n"
        strategy = DocstringStrategy(doc)
        params = strategy.extract_params()
        names = {p["name"] for p in params}
        assert names == {"amount", "label"}

    def test_returns_empty_list_when_no_params_documented(self):
        strategy = DocstringStrategy("Just a plain description.")
        assert strategy.extract_params() == []


class TestExtractReturnDescription:
    def test_extracts_sphinx_style_return(self):
        doc = ":return: The computed sum.\n"
        strategy = DocstringStrategy(doc)
        assert strategy.extract_return_description() == "The computed sum."

    def test_extracts_sphinx_style_returns_alias(self):
        doc = ":returns: The computed sum.\n"
        strategy = DocstringStrategy(doc)
        assert strategy.extract_return_description() == "The computed sum."

    def test_extracts_google_style_returns_block(self):
        doc = "Returns:\n    The computed sum.\n"
        strategy = DocstringStrategy(doc)
        result = strategy.extract_return_description()
        assert result is not None
        assert "computed sum" in result

    def test_returns_none_when_no_return_description(self):
        strategy = DocstringStrategy("Just a plain description.")
        assert strategy.extract_return_description() is None

    def test_prefers_first_matching_pattern(self):
        # Both :return: and :returns: could match the same text; :return:
        # is tried first so it wins when both are present.
        doc = ":return: first\n:returns: second\n"
        strategy = DocstringStrategy(doc)
        assert strategy.extract_return_description() == "first"


class TestExtractRaises:
    def test_extracts_single_raised_exception(self):
        doc = ":raises ValueError: if amount is negative.\n"
        strategy = DocstringStrategy(doc)
        assert strategy.extract_raises() == ["ValueError"]

    def test_extracts_multiple_raised_exceptions(self):
        doc = ":raises ValueError: bad input\n:raises KeyError: missing key\n"
        strategy = DocstringStrategy(doc)
        assert strategy.extract_raises() == ["ValueError", "KeyError"]

    def test_returns_empty_list_when_no_raises_documented(self):
        strategy = DocstringStrategy("Just a plain description.")
        assert strategy.extract_raises() == []


class TestHasDoctests:
    def test_true_when_doctest_marker_present(self):
        strategy = DocstringStrategy("Example:\n>>> add(1, 2)\n3\n")
        assert strategy.has_doctests() is True

    def test_false_when_no_doctest_marker(self):
        strategy = DocstringStrategy("Just a plain description.")
        assert strategy.has_doctests() is False

    def test_false_for_bare_ellipsis_continuation_without_a_doctest_prompt(self):
        # has_doctests() only looks for ">>> ", not "... ", so a docstring
        # with only continuation lines (no opening prompt) is not detected.
        strategy = DocstringStrategy("...     pass\n")
        assert strategy.has_doctests() is False


class TestGetDescription:
    def test_extracts_first_paragraph(self):
        doc = "Add two numbers.\n\nMore details here.\n"
        strategy = DocstringStrategy(doc)
        assert strategy.get_description() == "Add two numbers."

    def test_joins_multiple_lines_in_first_paragraph(self):
        doc = "Add two\nnumbers together.\n\n:param a: first\n"
        strategy = DocstringStrategy(doc)
        assert strategy.get_description() == "Add two numbers together."

    def test_stops_before_param_marker(self):
        doc = "Add two numbers.\n:param a: first\n"
        strategy = DocstringStrategy(doc)
        assert strategy.get_description() == "Add two numbers."

    def test_stops_before_args_block(self):
        doc = "Add two numbers.\nArgs:\n    a: first\n"
        strategy = DocstringStrategy(doc)
        assert strategy.get_description() == "Add two numbers."

    def test_stops_before_returns_block(self):
        doc = "Add two numbers.\nReturns:\n    The sum.\n"
        strategy = DocstringStrategy(doc)
        assert strategy.get_description() == "Add two numbers."

    def test_returns_empty_string_for_empty_docstring(self):
        strategy = DocstringStrategy("")
        assert strategy.get_description() == ""

    def test_returns_empty_string_for_whitespace_only_docstring(self):
        strategy = DocstringStrategy("   \n  \n")
        assert strategy.get_description() == ""
