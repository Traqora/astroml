"""Tests for astroml.llm.testing.strategies.type_based (#1391)."""

from __future__ import annotations

import math

import pytest

from astroml.llm.testing.strategies.type_based import TypeBasedStrategy


class TestSuggestHypothesisStrategies:
    def test_maps_int_hint_to_integers_strategy(self):
        strategy = TypeBasedStrategy({"a": "int"})
        assert strategy.suggest_hypothesis_strategies() == {"a": "st.integers()"}

    def test_maps_multiple_params_independently(self):
        strategy = TypeBasedStrategy({"a": "int", "b": "str"})
        result = strategy.suggest_hypothesis_strategies()
        assert result == {"a": "st.integers()", "b": "st.text()"}

    def test_unrecognized_hint_still_gets_a_fallback_strategy(self):
        strategy = TypeBasedStrategy({"a": "SomeCustomClass"})
        result = strategy.suggest_hypothesis_strategies()
        # _type_to_strategy always returns a non-None default, so every
        # parameter appears in the result even for an unknown hint.
        assert result == {"a": "st.integers()"}

    def test_empty_type_hints_yields_empty_result(self):
        strategy = TypeBasedStrategy({})
        assert strategy.suggest_hypothesis_strategies() == {}


class TestTypeToStrategy:
    @pytest.mark.parametrize(
        "hint,expected",
        [
            ("int", "st.integers()"),
            ("float", "st.floats()"),
            ("str", "st.text()"),
            ("bool", "st.booleans()"),
            ("bytes", "st.binary()"),
            ("list", "st.lists(st.integers())"),
            ("dict", "st.dictionaries(st.text(), st.integers())"),
            ("tuple", "st.tuples(st.integers())"),
            ("set", "st.sets(st.integers())"),
            ("None", "st.none()"),
            ("Any", "st.integers() | st.text() | st.floats() | st.booleans()"),
        ],
    )
    def test_known_type_hint_maps_to_expected_strategy(self, hint, expected):
        strategy = TypeBasedStrategy({})
        assert strategy._type_to_strategy(hint) == expected

    def test_unknown_hint_falls_back_to_integers(self):
        strategy = TypeBasedStrategy({})
        assert strategy._type_to_strategy("SomeCustomClass") == "st.integers()"

    def test_bool_hint_matches_bool_before_a_later_key(self):
        # "bool" contains no other mapping key as a substring, so it should
        # resolve on its own entry rather than falling through.
        strategy = TypeBasedStrategy({})
        assert strategy._type_to_strategy("bool") == "st.booleans()"

    def test_compound_hint_matches_first_key_found_in_mapping_order(self):
        # "int" is checked before "str" in the mapping, and "Optional[int]"
        # contains "int" as a substring, so it matches on "int" even though
        # the hint also isn't literally "int".
        strategy = TypeBasedStrategy({})
        assert strategy._type_to_strategy("Optional[int]") == "st.integers()"

    def test_list_of_str_hint_matches_str_before_list(self):
        # "list[str]" contains both "list" and "str" as substrings; "str"
        # is checked earlier in the mapping's insertion order, so it wins
        # even though the outer type is a list.
        strategy = TypeBasedStrategy({})
        assert strategy._type_to_strategy("list[str]") == "st.text()"


class TestIdentifyBoundaryValues:
    def test_int_boundaries_include_zero_and_extremes(self):
        strategy = TypeBasedStrategy({"a": "int"})
        boundaries = strategy.identify_boundary_values()
        assert 0 in boundaries["a"]
        assert -1 in boundaries["a"]
        assert 2**31 - 1 in boundaries["a"]

    def test_float_boundaries_include_nan_and_infinities(self):
        strategy = TypeBasedStrategy({"a": "float"})
        boundaries = strategy.identify_boundary_values()["a"]
        assert float("inf") in boundaries
        assert float("-inf") in boundaries
        assert any(math.isnan(v) for v in boundaries)

    def test_str_boundaries_include_empty_and_long_strings(self):
        strategy = TypeBasedStrategy({"a": "str"})
        boundaries = strategy.identify_boundary_values()["a"]
        assert "" in boundaries
        assert "A" * 1000 in boundaries

    def test_bool_boundaries_are_both_values(self):
        strategy = TypeBasedStrategy({"a": "bool"})
        boundaries = strategy.identify_boundary_values()["a"]
        assert boundaries == [True, False]

    def test_list_boundaries_include_none_as_an_edge_case(self):
        strategy = TypeBasedStrategy({"a": "list"})
        boundaries = strategy.identify_boundary_values()["a"]
        assert [] in boundaries
        assert None in boundaries

    def test_unrecognized_hint_yields_none_only(self):
        strategy = TypeBasedStrategy({"a": "SomeCustomClass"})
        assert strategy.identify_boundary_values() == {"a": [None]}

    def test_returns_boundaries_for_every_param_independently(self):
        strategy = TypeBasedStrategy({"a": "int", "b": "bool"})
        boundaries = strategy.identify_boundary_values()
        assert set(boundaries.keys()) == {"a", "b"}
        assert boundaries["b"] == [True, False]

    def test_empty_type_hints_yields_empty_result(self):
        strategy = TypeBasedStrategy({})
        assert strategy.identify_boundary_values() == {}


class TestBuiltinTypes:
    def test_builtin_types_set_contains_expected_python_types(self):
        assert TypeBasedStrategy.BUILTIN_TYPES == {
            int,
            float,
            str,
            bool,
            bytes,
            list,
            dict,
            tuple,
            set,
        }
