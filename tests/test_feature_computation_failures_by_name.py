"""Focused tests for reporting feature computation failures by name (#1172)."""

from __future__ import annotations

import pandas as pd
import pytest

from astroml.features.feature_engine import (
    BaseFeatureComputer,
    ComputationEngine,
    ComputationStatus,
)


class _StubComputer(BaseFeatureComputer):
    """A minimal, always-succeeding computer, independent of any other
    feature computer's own internal correctness — isolates these tests to
    just the engine's failure-handling and -reporting behavior."""

    def __init__(self) -> None:
        super().__init__("stub_computer")

    def compute(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: object,
    ) -> pd.DataFrame:
        self.validate_input(data, entity_col, timestamp_col)
        return pd.DataFrame({"value": [1.0] * len(data)})


@pytest.fixture()
def engine() -> ComputationEngine:
    eng = ComputationEngine(max_workers=2)
    eng.register_computer(_StubComputer())
    return eng


def _valid_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["a", "a", "b"],
            "timestamp": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-01"]
            ),
        }
    )


class TestGetBatchFailuresEmptyInitially:
    def test_no_failures_before_any_batch_is_run(self, engine: ComputationEngine) -> None:
        assert engine.get_batch_failures() == {}


class TestBatchWithOneFailingFeature:
    def test_failing_feature_does_not_crash_the_batch(
        self, engine: ComputationEngine
    ) -> None:
        data = _valid_data()
        configs = [
            {"name": "good_feature", "computer": "stub_computer"},
            {"name": "bad_feature", "computer": "nonexistent_computer"},
        ]

        results = engine.compute_features_batch(configs, data, parallel=False)

        # The failing feature must not prevent the good one from completing.
        assert "good_feature" in results
        assert "bad_feature" not in results

    def test_failure_is_reported_by_feature_name(self, engine: ComputationEngine) -> None:
        data = _valid_data()
        configs = [
            {"name": "good_feature", "computer": "stub_computer"},
            {"name": "bad_feature", "computer": "nonexistent_computer"},
        ]

        engine.compute_features_batch(configs, data, parallel=False)
        failures = engine.get_batch_failures()

        assert set(failures) == {"bad_feature"}
        assert "nonexistent_computer" in failures["bad_feature"]

    def test_failure_report_includes_validation_errors_not_just_missing_computer(
        self, engine: ComputationEngine
    ) -> None:
        # Missing the timestamp column raises a plain ValueError from
        # BaseFeatureComputer.validate_input, not an AstroMLError — this
        # must still be captured per-feature rather than escaping.
        bad_data = pd.DataFrame({"entity_id": ["a"]})
        configs = [{"name": "missing_timestamp_column", "computer": "stub_computer"}]

        results = engine.compute_features_batch(configs, bad_data, parallel=False)
        failures = engine.get_batch_failures()

        assert results == {}
        assert "missing_timestamp_column" in failures
        assert "timestamp" in failures["missing_timestamp_column"]

    def test_batch_failures_are_cleared_by_a_subsequent_all_success_batch(
        self, engine: ComputationEngine
    ) -> None:
        data = _valid_data()

        engine.compute_features_batch(
            [{"name": "bad_feature", "computer": "nonexistent_computer"}],
            data,
            parallel=False,
        )
        assert engine.get_batch_failures() != {}

        engine.compute_features_batch(
            [{"name": "good_feature", "computer": "stub_computer"}],
            data,
            parallel=False,
        )
        assert engine.get_batch_failures() == {}


class TestBatchWithAllFeaturesSucceeding:
    def test_no_failures_reported_when_everything_succeeds(
        self, engine: ComputationEngine
    ) -> None:
        data = _valid_data()
        configs = [
            {"name": "feature_one", "computer": "stub_computer"},
            {"name": "feature_two", "computer": "stub_computer"},
        ]

        results = engine.compute_features_batch(configs, data, parallel=False)

        assert set(results) == {"feature_one", "feature_two"}
        assert engine.get_batch_failures() == {}


class TestParallelExecutionIsolatesFailures:
    def test_one_failing_feature_does_not_crash_a_parallel_batch(
        self, engine: ComputationEngine
    ) -> None:
        data = _valid_data()
        configs = [
            {"name": "good_feature_1", "computer": "stub_computer"},
            {"name": "good_feature_2", "computer": "stub_computer"},
            {"name": "bad_feature", "computer": "nonexistent_computer"},
        ]

        # Must not raise despite one feature failing.
        results = engine.compute_features_batch(configs, data, parallel=True)

        assert "good_feature_1" in results
        assert "good_feature_2" in results
        failures = engine.get_batch_failures()
        assert set(failures) == {"bad_feature"}


class TestTaskLevelErrorIsAlsoRecorded:
    def test_failed_task_has_error_and_failed_status(
        self, engine: ComputationEngine
    ) -> None:
        data = _valid_data()
        task = engine.create_task(
            feature_name="bad_feature",
            data=data,
            computer_name="nonexistent_computer",
        )
        engine.submit_task(task)
        completed = engine.run_tasks(parallel=False)

        result_task = completed[task.task_id]
        assert result_task.status == ComputationStatus.FAILED
        assert result_task.feature_name == "bad_feature"
        assert "nonexistent_computer" in result_task.error
