"""Tests for astroml.llm.explainer (#1374).

Covers FraudExplainer's caching/provider/error-handling behavior and the
model-interpretability helpers (SHAP values, decision tree, attention
visualization, and the combined report).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from astroml.llm.explainer import (
    FraudExplainer,
    TransactionExplainer,
    generate_decision_tree,
    generate_explanation_report,
    get_attention_visualization,
    get_shap_values,
)
from astroml.utils.exceptions import AstroMLError


def _make_transactions():
    return [
        {
            "hash": "abc123",
            "amount": 500,
            "asset_code": "XLM",
            "destination_account": "GDEST1",
            "ledger_sequence": 42,
        },
        {
            "hash": "def456",
            "amount": 250,
            "asset_code": "USDC",
            "destination_account": "GDEST2",
            "ledger_sequence": 43,
        },
    ]


@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.generate.return_value = "This account shows unusual velocity."
    provider.get_token_usage.return_value = {"prompt_tokens": 10, "completion_tokens": 5}
    provider.__class__.__name__ = "MockProvider"
    return provider


@pytest.fixture
def explainer(mock_provider):
    with patch("astroml.llm.explainer.get_llm_provider", return_value=mock_provider):
        with patch("astroml.llm.explainer.SemanticCache") as mock_cache_cls:
            cache = MagicMock()
            cache.get.return_value = None
            mock_cache_cls.return_value = cache
            yield FraudExplainer()


class TestFraudExplainer:
    def test_generate_explanation_returns_provider_response(self, explainer, mock_provider):
        result = explainer.generate_explanation(
            alert_id=1,
            account_id="GACCOUNT1",
            pattern="velocity_spike",
            score=0.87,
            transactions=_make_transactions(),
        )

        assert result == "This account shows unusual velocity."
        mock_provider.generate.assert_called_once()

    def test_generate_explanation_records_usage(self, explainer, mock_provider):
        with patch("astroml.llm.explainer.global_tracker") as tracker:
            explainer.generate_explanation(
                alert_id=1,
                account_id="GACCOUNT1",
                pattern="velocity_spike",
                score=0.87,
                transactions=_make_transactions(),
            )

        tracker.record_usage.assert_called_once()
        call_kwargs = tracker.record_usage.call_args.kwargs
        assert call_kwargs["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}

    def test_generate_explanation_uses_cache_when_present(self, explainer):
        explainer.cache.get.return_value = "cached explanation"

        result = explainer.generate_explanation(
            alert_id=1,
            account_id="GACCOUNT1",
            pattern="velocity_spike",
            score=0.87,
            transactions=_make_transactions(),
        )

        assert result == "cached explanation"
        explainer.provider.generate.assert_not_called()

    def test_generate_explanation_stores_result_in_cache(self, explainer):
        explainer.generate_explanation(
            alert_id=1,
            account_id="GACCOUNT1",
            pattern="velocity_spike",
            score=0.87,
            transactions=_make_transactions(),
        )

        explainer.cache.set.assert_called_once()

    def test_generate_explanation_handles_provider_error(self, explainer, mock_provider):
        mock_provider.generate.side_effect = AstroMLError("provider unavailable")

        with patch("astroml.llm.explainer.global_tracker") as tracker:
            result = explainer.generate_explanation(
                alert_id=1,
                account_id="GACCOUNT1",
                pattern="velocity_spike",
                score=0.87,
                transactions=_make_transactions(),
            )

        assert "Error generating explanation" in result
        assert "provider unavailable" in result
        tracker.record_error.assert_called_once()

    def test_build_prompt_includes_account_pattern_and_score(self, explainer):
        prompt = explainer._build_prompt(
            account_id="GACCOUNT1",
            pattern="velocity_spike",
            score=0.8765,
            transactions=_make_transactions(),
        )

        assert "GACCOUNT1" in prompt
        assert "velocity_spike" in prompt
        assert "0.88" in prompt or "0.8765" in prompt

    def test_build_prompt_truncates_to_first_five_transactions(self, explainer):
        transactions = [
            {
                "hash": f"tx{i}",
                "amount": 100,
                "asset_code": "XLM",
                "destination_account": "GDEST",
                "ledger_sequence": i,
            }
            for i in range(10)
        ]
        prompt = explainer._build_prompt(
            account_id="GACCOUNT1", pattern="velocity_spike", score=0.5, transactions=transactions
        )

        assert prompt.count("Tx tx") == 5
        assert "tx9" not in prompt


class TestTransactionExplainer:
    def test_explain_includes_transaction_details(self):
        explainer = TransactionExplainer()
        result = explainer.explain(
            {
                "id": "tx-1",
                "from_address": "GFROM",
                "to_address": "GTO",
                "amount": "100",
            }
        )

        assert "tx-1" in result
        assert "GFROM" in result
        assert "GTO" in result
        assert "100" in result

    def test_explain_handles_missing_fields(self):
        explainer = TransactionExplainer()
        result = explainer.explain({})

        assert "Unknown" in result
        assert isinstance(result, str)

    def test_explain_truncates_to_100_words(self):
        explainer = TransactionExplainer()
        result = explainer.explain({"id": "tx-1", "from_address": "A", "to_address": "B", "amount": "1"})

        assert len(result.split()) <= 100


class TestGetShapValues:
    def test_positive_deviation_from_baseline(self):
        values = get_shap_values({"amount": 1000.0}, {"amount": 500.0})

        assert values["amount"] == pytest.approx(0.002 * 500.0)

    def test_zero_deviation_yields_zero(self):
        values = get_shap_values({"velocity": 2.0}, {"velocity": 2.0})

        assert values["velocity"] == 0.0

    def test_unknown_feature_uses_default_weight(self):
        values = get_shap_values({"new_feature": 10.0}, {})

        assert values["new_feature"] == pytest.approx(0.05 * 10.0)

    def test_missing_baseline_defaults_to_zero(self):
        values = get_shap_values({"velocity": 4.0}, {})

        assert values["velocity"] == pytest.approx(0.15 * 4.0)


class TestGenerateDecisionTree:
    def test_high_amount_high_velocity_is_fraud_suspected(self):
        result = generate_decision_tree({"amount": 600, "velocity": 5.0, "unique_counterparties": 1})

        assert result["final_decision"] == "Fraud Suspected"
        assert len(result["decision_path"]) == 2

    def test_high_amount_low_velocity_is_manual_review(self):
        result = generate_decision_tree({"amount": 600, "velocity": 1.0, "unique_counterparties": 1})

        assert result["final_decision"] == "Manual Review Required"

    def test_low_amount_high_counterparties_is_sybil(self):
        result = generate_decision_tree({"amount": 100, "velocity": 0.5, "unique_counterparties": 10})

        assert result["final_decision"] == "Fraud Suspected (Sybil)"

    def test_low_amount_low_counterparties_is_legitimate(self):
        result = generate_decision_tree({"amount": 100, "velocity": 0.5, "unique_counterparties": 1})

        assert result["final_decision"] == "Legitimate"

    def test_includes_exportable_dot_graph(self):
        result = generate_decision_tree({"amount": 100, "velocity": 0.5, "unique_counterparties": 1})

        assert "digraph DecisionTree" in result["exportable_dot"]

    def test_missing_features_default_to_zero(self):
        result = generate_decision_tree({})

        assert result["final_decision"] == "Legitimate"


class TestGetAttentionVisualization:
    def test_known_keywords_get_higher_attention(self):
        result = get_attention_visualization("This looks like fraud and suspicious activity")

        fraud_token = next(t for t in result["tokens"] if t["token"].lower().strip(".,;:!?()\"'") == "fraud")
        unknown_token = next(t for t in result["tokens"] if t["token"].lower() == "this")

        assert fraud_token["attention"] == 0.95
        assert unknown_token["attention"] == 0.05

    def test_returns_html_with_spans(self):
        result = get_attention_visualization("risk detected")

        assert "<span" in result["html"]
        assert "<div" in result["html"]

    def test_preserves_token_count(self):
        text = "one two three four"
        result = get_attention_visualization(text)

        assert len(result["tokens"]) == 4

    def test_empty_text_returns_empty_tokens(self):
        result = get_attention_visualization("")

        assert result["tokens"] == []


class TestGenerateExplanationReport:
    def test_report_contains_all_sections(self):
        report = generate_explanation_report(
            alert_id=42,
            account_id="GACCOUNT1",
            features={"amount": 600, "velocity": 4.0, "unique_counterparties": 1},
            baseline={"amount": 100, "velocity": 1.0, "unique_counterparties": 0},
            explanation_text="Suspicious velocity spike detected.",
        )

        assert "Fraud Alert Explanation Report (Alert #42)" in report
        assert "GACCOUNT1" in report
        assert "Feature Importance (SHAP Values)" in report
        assert "Decision Tree Path" in report
        assert "Attention Visualization Heatmap" in report
        assert "Decision Tree Graphic (DOT format)" in report

    def test_report_written_to_output_path_when_given(self, tmp_path):
        output_path = tmp_path / "nested" / "report.md"

        report = generate_explanation_report(
            alert_id=1,
            account_id="GACCOUNT1",
            features={"amount": 100},
            baseline={"amount": 50},
            explanation_text="text",
            output_path=str(output_path),
        )

        assert output_path.exists()
        assert output_path.read_text() == report

    def test_report_not_written_when_no_output_path(self, tmp_path):
        generate_explanation_report(
            alert_id=1,
            account_id="GACCOUNT1",
            features={"amount": 100},
            baseline={"amount": 50},
            explanation_text="text",
        )

        assert list(tmp_path.iterdir()) == []
