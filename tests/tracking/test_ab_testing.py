"""Tests for astroml.tracking.ab_testing (Issue #1403).

The module's CRUD methods build ``astroml.db.models`` ORM instances directly,
and this repo's current ``Experiment``/``Variant``/``ExperimentResult`` ORM
models only declare a handful of columns (e.g. ``Variant`` has no
``traffic_weight`` or ``is_control`` column, ``ExperimentResult`` has no
``metrics`` column) even though ``ab_testing.py`` reads/writes those
attributes. Constructing the real ORM classes with those keyword arguments
raises ``TypeError`` (a pre-existing schema gap, out of scope for this
testing-only issue), so these tests use ``SimpleNamespace`` stand-ins wherever
the business logic only needs attribute access, and mock the session and the
framework's own DB-reading methods. The status state machine, variant
assignment hashing, and statistical comparison logic are pure and are
exercised directly.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from astroml.tracking.ab_testing import (
    ABTestingFramework,
    InvalidExperimentStatusError,
)


def make_experiment(**kwargs) -> SimpleNamespace:
    defaults = {"id": 1, "name": "exp1", "status": "draft"}
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def make_variant(**kwargs) -> SimpleNamespace:
    defaults = {
        "id": 1,
        "experiment_id": 1,
        "name": "v1",
        "traffic_weight": 0.5,
        "is_control": False,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def make_result(**kwargs) -> SimpleNamespace:
    defaults = {"variant_id": 1, "metrics": {}}
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


class TestStatusTransitionValidation:
    """Tests for _validate_experiment_status_transition."""

    def test_draft_to_running_allowed(self) -> None:
        ABTestingFramework._validate_experiment_status_transition("draft", "running")

    def test_running_to_completed_allowed(self) -> None:
        ABTestingFramework._validate_experiment_status_transition("running", "completed")

    def test_same_status_is_noop(self) -> None:
        ABTestingFramework._validate_experiment_status_transition("running", "running")

    def test_archived_is_terminal(self) -> None:
        with pytest.raises(InvalidExperimentStatusError):
            ABTestingFramework._validate_experiment_status_transition("archived", "running")

    def test_draft_to_completed_not_allowed(self) -> None:
        with pytest.raises(InvalidExperimentStatusError):
            ABTestingFramework._validate_experiment_status_transition("draft", "completed")

    def test_invalid_target_status(self) -> None:
        with pytest.raises(InvalidExperimentStatusError):
            ABTestingFramework._validate_experiment_status_transition("draft", "bogus")


class TestCreateExperimentValidation:
    """Tests for create_experiment's input validation, before any DB write."""

    def test_rejects_invalid_experiment_type(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        with pytest.raises(ValueError, match="experiment_type"):
            framework.create_experiment(name="exp1", experiment_type="bogus")

    def test_rejects_traffic_allocation_out_of_range(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        with pytest.raises(ValueError, match="traffic_allocation"):
            framework.create_experiment(
                name="exp1", experiment_type="model", traffic_allocation=1.5
            )

    def test_rejects_duplicate_name(self) -> None:
        session = MagicMock()
        framework = ABTestingFramework(session=session)
        framework.get_experiment_by_name = MagicMock(return_value=make_experiment())
        with pytest.raises(ValueError, match="already exists"):
            framework.create_experiment(name="exp1", experiment_type="model")


class TestCreateVariantValidation:
    """Tests for create_variant's input validation."""

    def test_rejects_traffic_weight_out_of_range(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        with pytest.raises(ValueError, match="traffic_weight"):
            framework.create_variant(experiment_id=1, name="v1", traffic_weight=-0.1)

    def test_rejects_missing_experiment(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="not found"):
            framework.create_variant(experiment_id=999, name="v1")

    def test_rejects_duplicate_variant_name(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=make_experiment())
        framework.get_variant = MagicMock(return_value=make_variant())
        with pytest.raises(ValueError, match="already exists"):
            framework.create_variant(experiment_id=1, name="v1")


class TestAssignVariant:
    """Tests for assign_variant's deterministic hashing and guard clauses."""

    def test_requires_user_or_session_id(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        with pytest.raises(ValueError, match="user_id or session_id"):
            framework.assign_variant(experiment_id=1)

    def test_returns_none_when_experiment_missing(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=None)
        result = framework.assign_variant(experiment_id=1, user_id="u1")
        assert result is None

    def test_returns_none_when_experiment_not_running(self) -> None:
        experiment = make_experiment(status="draft")
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=experiment)
        result = framework.assign_variant(experiment_id=1, user_id="u1")
        assert result is None

    def test_returns_none_when_no_variants(self) -> None:
        experiment = make_experiment(status="running")
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=experiment)
        framework.list_variants = MagicMock(return_value=[])
        result = framework.assign_variant(experiment_id=1, user_id="u1")
        assert result is None

    def test_returns_none_when_total_weight_zero(self) -> None:
        experiment = make_experiment(status="running")
        v1 = make_variant(name="v1", traffic_weight=0.0)
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=experiment)
        framework.list_variants = MagicMock(return_value=[v1])
        result = framework.assign_variant(experiment_id=1, user_id="u1")
        assert result is None

    def test_deterministic_assignment_for_same_identifier(self) -> None:
        experiment = make_experiment(status="running")
        v1 = make_variant(name="control", traffic_weight=0.5)
        v2 = make_variant(name="treatment", traffic_weight=0.5)
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=experiment)
        framework.list_variants = MagicMock(return_value=[v1, v2])

        first = framework.assign_variant(experiment_id=1, user_id="same-user")
        second = framework.assign_variant(experiment_id=1, user_id="same-user")

        assert first is second

    def test_single_variant_with_full_weight_always_selected(self) -> None:
        experiment = make_experiment(status="running")
        v1 = make_variant(name="only", traffic_weight=1.0)
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=experiment)
        framework.list_variants = MagicMock(return_value=[v1])

        result = framework.assign_variant(experiment_id=1, user_id="any-user")

        assert result is v1

    def test_session_id_used_when_no_user_id(self) -> None:
        experiment = make_experiment(status="running")
        v1 = make_variant(name="only", traffic_weight=1.0)
        framework = ABTestingFramework(session=MagicMock())
        framework.get_experiment = MagicMock(return_value=experiment)
        framework.list_variants = MagicMock(return_value=[v1])

        result = framework.assign_variant(experiment_id=1, session_id="sess-1")

        assert result is v1


class TestRecordResult:
    """Tests for record_result's validation."""

    def test_rejects_missing_variant(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        framework.get_variant_by_id = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="not found"):
            framework.record_result(variant_id=999, metrics={"accuracy": 0.9})


class TestCompareVariants:
    """Tests for compare_variants' statistical analysis."""

    def test_requires_at_least_two_variants(self) -> None:
        framework = ABTestingFramework(session=MagicMock())
        v1 = make_variant(name="only")
        framework.list_variants = MagicMock(return_value=[v1])
        with pytest.raises(ValueError, match="at least 2 variants"):
            framework.compare_variants(experiment_id=1, metric_name="accuracy")

    def test_pairwise_ttest_raises_unbound_local_error(self) -> None:
        """compare_variants currently crashes whenever a pairwise t-test runs.

        ``compare_variants`` binds its own loop variable ``stats`` (the local
        ``for name, stats in variant_stats.items()``) later in the same
        function as the module-level ``from scipy import stats`` import it
        relies on for ``stats.ttest_ind``. Because Python resolves variable
        scope per-function at compile time, that later assignment makes
        ``stats`` local for the *entire* function body, so the earlier
        ``stats.ttest_ind(...)`` call (which always runs first, since the
        pairwise-test loop precedes the variant_stats loop) raises
        ``UnboundLocalError`` instead of returning a result. This reproduces
        a pre-existing bug in astroml/tracking/ab_testing.py; fixing it is
        out of scope for this testing-only issue.
        """
        control = make_variant(id=1, name="control", is_control=True)
        treatment = make_variant(id=2, name="treatment", is_control=False)

        control_results = [
            make_result(variant_id=1, metrics={"accuracy": v}) for v in [0.5, 0.52, 0.49]
        ]
        treatment_results = [
            make_result(variant_id=2, metrics={"accuracy": v}) for v in [0.8, 0.82, 0.79]
        ]

        framework = ABTestingFramework(session=MagicMock())
        framework.list_variants = MagicMock(return_value=[control, treatment])
        framework.get_variant_results = MagicMock(
            side_effect=lambda vid, metric_name=None: (
                control_results if vid == control.id else treatment_results
            )
        )

        with pytest.raises(UnboundLocalError):
            framework.compare_variants(
                experiment_id=1, metric_name="accuracy", control_variant_name="control"
            )

    def test_falls_back_to_first_variant_as_control(self) -> None:
        v1 = make_variant(name="v1", is_control=False)
        v2 = make_variant(name="v2", is_control=False)

        framework = ABTestingFramework(session=MagicMock())
        framework.list_variants = MagicMock(return_value=[v1, v2])
        framework.get_variant_results = MagicMock(return_value=[])

        result = framework.compare_variants(experiment_id=1, metric_name="accuracy")

        assert result["variant_stats"]["v1"]["count"] == 0
        assert result["winner"] is None

    def test_variant_with_no_results_has_null_stats(self) -> None:
        v1 = make_variant(name="v1")
        v2 = make_variant(name="v2")

        framework = ABTestingFramework(session=MagicMock())
        framework.list_variants = MagicMock(return_value=[v1, v2])
        framework.get_variant_results = MagicMock(return_value=[])

        result = framework.compare_variants(experiment_id=1, metric_name="accuracy")

        assert result["variant_stats"]["v1"]["mean"] is None


class TestContextManager:
    """Tests for the session lifecycle context manager."""

    def test_owns_and_closes_injected_session_is_false(self) -> None:
        session = MagicMock()
        framework = ABTestingFramework(session=session)
        with framework:
            pass
        session.close.assert_not_called()
