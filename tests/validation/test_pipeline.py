"""Focused tests for astroml.validation.pipeline (#1413)."""

from datetime import datetime

import pytest

from astroml.utils.exceptions import AstroMLError
from astroml.validation.pipeline import (
    PipelineResult,
    ValidationPipeline,
    ValidationStage,
    ValidationStageConfig,
    create_account_pipeline,
    create_feature_pipeline,
    create_transaction_pipeline,
)

VALID_PUBKEY = "G" + "A" * 55
VALID_HASH = "a" * 64


def _transaction(**overrides):
    base = {
        "hash": VALID_HASH,
        "ledger_sequence": 1,
        "source_account": VALID_PUBKEY,
        "fee": 100,
        "created_at": datetime(2024, 1, 1),
    }
    base.update(overrides)
    return base


class TestValidationStageConfig:
    def test_defaults(self):
        config = ValidationStageConfig(ValidationStage.SCHEMA)
        assert config.enabled is True
        assert config.fail_on_error is True
        assert config.custom_validator is None


class TestPipelineStageManagement:
    def test_add_stage_returns_self_for_chaining(self):
        pipeline = ValidationPipeline()
        result = pipeline.add_stage(ValidationStageConfig(ValidationStage.SCHEMA))
        assert result is pipeline
        assert ValidationStage.SCHEMA in pipeline.stages

    def test_remove_stage(self):
        pipeline = ValidationPipeline().add_stage(ValidationStageConfig(ValidationStage.SCHEMA))
        pipeline.remove_stage(ValidationStage.SCHEMA)
        assert ValidationStage.SCHEMA not in pipeline.stages

    def test_remove_nonexistent_stage_is_noop(self):
        pipeline = ValidationPipeline()
        pipeline.remove_stage(ValidationStage.SCHEMA)  # should not raise
        assert ValidationStage.SCHEMA not in pipeline.stages

    def test_disable_and_enable_stage(self):
        pipeline = ValidationPipeline().add_stage(ValidationStageConfig(ValidationStage.SCHEMA))
        pipeline.disable_stage(ValidationStage.SCHEMA)
        assert pipeline.stages[ValidationStage.SCHEMA].enabled is False
        pipeline.enable_stage(ValidationStage.SCHEMA)
        assert pipeline.stages[ValidationStage.SCHEMA].enabled is True


class TestPipelineRun:
    def test_valid_transaction_passes_all_stages(self):
        pipeline = create_transaction_pipeline()
        result = pipeline.run(_transaction(), context={"data_type": "transaction"})
        assert isinstance(result, PipelineResult)
        assert result.is_valid is True
        assert result.total_errors == 0

    def test_invalid_schema_fails_pipeline(self):
        pipeline = create_transaction_pipeline()
        payload = _transaction(hash="not-a-hash")
        result = pipeline.run(payload, context={"data_type": "transaction"})
        assert result.is_valid is False
        assert result.total_errors > 0

    def test_disabled_stage_is_skipped(self):
        pipeline = create_transaction_pipeline()
        pipeline.disable_stage(ValidationStage.SCHEMA)
        payload = _transaction(hash="not-a-hash")
        result = pipeline.run(payload, context={"data_type": "transaction"})
        assert ValidationStage.SCHEMA.value not in result.stage_results

    def test_fail_on_error_false_does_not_fail_pipeline(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(
            ValidationStageConfig(ValidationStage.SCHEMA, fail_on_error=False)
        )
        payload = _transaction(hash="not-a-hash")
        result = pipeline.run(payload, context={"data_type": "transaction"})
        assert result.is_valid is True
        assert result.total_errors > 0

    def test_custom_validator_is_invoked(self):
        calls = []

        def custom_validator(data, context):
            calls.append((data, context))
            from astroml.validation.api_validation import ValidationResult

            return ValidationResult(is_valid=True)

        pipeline = ValidationPipeline()
        pipeline.add_stage(
            ValidationStageConfig(ValidationStage.CUSTOM, custom_validator=custom_validator)
        )
        pipeline.run({"x": 1}, context={"y": 2})
        assert len(calls) == 1
        assert calls[0][0] == {"x": 1}
        assert calls[0][1] == {"y": 2}

    def test_stage_raising_astroml_error_is_captured(self):
        def failing_validator(data, context):
            raise AstroMLError("boom")

        pipeline = ValidationPipeline()
        pipeline.add_stage(
            ValidationStageConfig(ValidationStage.CUSTOM, custom_validator=failing_validator)
        )
        result = pipeline.run({})
        assert result.is_valid is False
        stage_result = result.stage_results[ValidationStage.CUSTOM.value]
        assert stage_result.errors[0].error_type == "STAGE_ERROR"

    def test_data_quality_null_critical_field(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(ValidationStageConfig(ValidationStage.DATA_QUALITY))
        result = pipeline.run(
            {"amount": None}, context={"critical_fields": ["amount"]}
        )
        assert result.is_valid is False
        errors = result.get_errors_by_stage(ValidationStage.DATA_QUALITY)
        assert errors[0].error_type == "NULL_CRITICAL_FIELD"

    def test_data_quality_empty_string_field(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(ValidationStageConfig(ValidationStage.DATA_QUALITY))
        result = pipeline.run(
            {"name": "   "}, context={"string_fields": ["name"]}
        )
        assert result.is_valid is False
        errors = result.get_errors_by_stage(ValidationStage.DATA_QUALITY)
        assert errors[0].error_type == "EMPTY_STRING_FIELD"

    def test_business_rules_amount_over_limit(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(ValidationStageConfig(ValidationStage.BUSINESS_RULES))
        result = pipeline.run(
            {"amount": 5_000_000_000}, context={"max_transaction_amount": 1_000_000_000}
        )
        assert result.is_valid is False

    def test_statistical_extreme_value(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(ValidationStageConfig(ValidationStage.STATISTICAL))
        result = pipeline.run(
            {"score": 1e20}, context={"numeric_fields": ["score"]}
        )
        assert result.is_valid is False
        errors = result.get_errors_by_stage(ValidationStage.STATISTICAL)
        assert errors[0].error_type == "EXTREME_VALUE"

    def test_unknown_stage_data_type_passes(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(ValidationStageConfig(ValidationStage.SCHEMA))
        result = pipeline.run({}, context={"data_type": "unknown"})
        assert result.is_valid is True


class TestPipelineResultHelpers:
    def test_get_all_errors_aggregates_across_stages(self):
        pipeline = ValidationPipeline()
        pipeline.add_stage(ValidationStageConfig(ValidationStage.DATA_QUALITY))
        pipeline.add_stage(ValidationStageConfig(ValidationStage.STATISTICAL))
        result = pipeline.run(
            {"amount": None, "score": 1e20},
            context={"critical_fields": ["amount"], "numeric_fields": ["score"]},
        )
        all_errors = result.get_all_errors()
        assert len(all_errors) == 2

    def test_to_dict_contains_expected_keys(self):
        pipeline = create_account_pipeline()
        result = pipeline.run({"account_id": VALID_PUBKEY}, context={"data_type": "account"})
        serialized = result.to_dict()
        assert set(["is_valid", "total_errors", "execution_time_ms", "timestamp", "stage_results"]) <= set(
            serialized.keys()
        )


class TestPipelineMetrics:
    def test_metrics_track_successful_and_failed_runs(self):
        pipeline = create_transaction_pipeline()
        pipeline.run(_transaction(), context={"data_type": "transaction"})
        pipeline.run(_transaction(hash="bad"), context={"data_type": "transaction"})

        metrics = pipeline.get_metrics()
        assert metrics["total_runs"] == 2
        assert metrics["successful_runs"] == 1
        assert metrics["failed_runs"] == 1

    def test_reset_metrics(self):
        pipeline = create_transaction_pipeline()
        pipeline.run(_transaction(), context={"data_type": "transaction"})
        pipeline.reset_metrics()
        metrics = pipeline.get_metrics()
        assert metrics["total_runs"] == 0
        assert metrics["successful_runs"] == 0
        assert metrics["failed_runs"] == 0


class TestDefaultPipelineFactories:
    def test_create_transaction_pipeline_has_expected_stages(self):
        pipeline = create_transaction_pipeline()
        assert set(pipeline.stages.keys()) == {
            ValidationStage.SCHEMA,
            ValidationStage.DATA_QUALITY,
            ValidationStage.BUSINESS_RULES,
        }

    def test_create_account_pipeline_has_expected_stages(self):
        pipeline = create_account_pipeline()
        assert set(pipeline.stages.keys()) == {
            ValidationStage.SCHEMA,
            ValidationStage.DATA_QUALITY,
        }

    def test_create_feature_pipeline_has_expected_stages(self):
        pipeline = create_feature_pipeline()
        assert set(pipeline.stages.keys()) == {
            ValidationStage.SCHEMA,
            ValidationStage.STATISTICAL,
            ValidationStage.BUSINESS_RULES,
        }
