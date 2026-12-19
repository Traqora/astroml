"""Tests for astroml.llm.testing.assertions.generator (#1387)."""

from __future__ import annotations

import pytest

from astroml.llm.testing.assertions.generator import (
    AssertionGenerator,
    AssertionTemplate,
)


class TestGenerateAssertions:
    """generate_assertions() combines type, equality, and edge-case checks."""

    def test_returns_empty_list_with_no_context(self):
        gen = AssertionGenerator()
        assert gen.generate_assertions("result") == []

    def test_includes_type_assertion_when_return_type_hint_set(self):
        gen = AssertionGenerator(return_type_hint="int")
        assertions = gen.generate_assertions("result")
        assert assertions == ["assert isinstance(result, int)"]

    def test_includes_equality_assertion_when_expected_given(self):
        gen = AssertionGenerator()
        assertions = gen.generate_assertions("result", expected=42)
        assert assertions == ["assert result == 42"]

    def test_includes_edge_case_assertions_when_edge_case_true(self):
        gen = AssertionGenerator(edge_case=True)
        assertions = gen.generate_assertions("result")
        assert assertions == [
            "assert result is not None",
            "assert result is not False",
        ]

    def test_combines_type_equality_and_edge_case_assertions(self):
        gen = AssertionGenerator(return_type_hint="str", edge_case=True)
        assertions = gen.generate_assertions("result", expected="ok")
        assert assertions == [
            "assert isinstance(result, str)",
            "assert result == 'ok'",
            "assert result is not None",
            "assert result is not False",
        ]

    def test_expected_false_is_still_included_since_check_is_not_none(self):
        # `expected=False` is falsy but must still produce an equality
        # assertion, since the generator checks `is not None`, not truthiness.
        gen = AssertionGenerator()
        assertions = gen.generate_assertions("result", expected=False)
        assert assertions == ["assert result == False"]

    def test_approx_equal_tolerance_is_accepted_but_unused_without_float_hint(self):
        # tolerance only affects APPROX_EQUAL, which generate_assertions()
        # never emits directly; this just confirms the parameter is a no-op
        # here rather than raising.
        gen = AssertionGenerator()
        assertions = gen.generate_assertions("result", expected=1.0, tolerance=0.1)
        assert assertions == ["assert result == 1.0"]


class TestTypeToAssertions:
    """_type_to_assertions() maps a return type hint to an isinstance check."""

    @pytest.mark.parametrize(
        "type_hint,expected_type",
        [
            ("int", "int"),
            ("float", "float"),
            ("str", "str"),
            ("bool", "bool"),
            ("list", "list"),
            ("dict", "dict"),
            ("tuple", "tuple"),
            ("set", "set"),
            ("pd.DataFrame", "pd.DataFrame"),
            ("np.ndarray", "np.ndarray"),
        ],
    )
    def test_known_type_hint_maps_to_isinstance_check(self, type_hint, expected_type):
        gen = AssertionGenerator(return_type_hint=type_hint)
        result = gen._type_to_assertions("actual")
        assert result == [f"assert isinstance(actual, {expected_type})"]

    def test_unknown_type_hint_falls_back_to_not_none(self):
        gen = AssertionGenerator(return_type_hint="SomeCustomClass")
        result = gen._type_to_assertions("actual")
        assert result == ["assert actual is not None"]

    def test_compound_type_hint_matches_first_known_substring(self):
        # "Optional[int]" contains "int" as a substring, so the dict-order
        # match picks it up even though the hint isn't a bare "int".
        gen = AssertionGenerator(return_type_hint="Optional[int]")
        result = gen._type_to_assertions("actual")
        assert result == ["assert isinstance(actual, int)"]


class TestEdgeCaseAssertions:
    def test_returns_not_none_and_not_false_checks(self):
        gen = AssertionGenerator()
        result = gen._edge_case_assertions("value")
        assert result == [
            "assert value is not None",
            "assert value is not False",
        ]


class TestGenerateExceptionAssertion:
    def test_defaults_to_value_error(self):
        gen = AssertionGenerator()
        result = gen.generate_exception_assertion("do_thing()")
        assert result == "with pytest.raises(ValueError):\n    do_thing()"

    def test_accepts_a_custom_exception_type(self):
        gen = AssertionGenerator()
        result = gen.generate_exception_assertion("do_thing()", exception_type="KeyError")
        assert result == "with pytest.raises(KeyError):\n    do_thing()"


class TestGenerateTypeAssertion:
    def test_builds_an_isinstance_assertion_string(self):
        gen = AssertionGenerator()
        result = gen.generate_type_assertion("value", "MyType")
        assert result == "assert isinstance(value, MyType)"


class TestAssertionTemplate:
    """Spot-check a few template format strings for the placeholders they promise."""

    def test_equal_template_formats_with_actual_and_expected(self):
        formatted = AssertionTemplate.EQUAL.value.format(actual="a", expected="b")
        assert formatted == "assert a == b"

    def test_approx_equal_template_formats_with_tolerance(self):
        formatted = AssertionTemplate.APPROX_EQUAL.value.format(
            actual="a", expected="b", tolerance="0.01"
        )
        assert formatted == "assert abs(a - b) < 0.01"

    def test_raises_template_formats_with_call_and_expected(self):
        formatted = AssertionTemplate.RAISES.value.format(expected="ValueError", call="fn()")
        assert formatted == "with pytest.raises(ValueError):\n    fn()"
