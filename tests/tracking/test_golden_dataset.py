"""Tests for astroml.tracking.golden_dataset (Issue #1404).

Like ab_testing.py (see test_ab_testing.py), this module builds
``astroml.db.models.GoldenDataset``/``GoldenDatasetEntry`` ORM instances
directly, but those ORM models currently only declare ``id``/``name`` and
``id``/``dataset_id`` respectively, while the business logic reads/writes
many more attributes (``description``, ``status``, ``quality_score``, ...).
Constructing the real ORM classes with those keyword arguments raises
``TypeError`` (a pre-existing schema gap, out of scope for this testing-only
issue), so these tests use ``SimpleNamespace`` stand-ins and mock the
session/framework methods wherever the logic only needs attribute access.
The dataset status state machine and quality-score calculation are pure and
are exercised directly.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from astroml.tracking.golden_dataset import (
    GoldenDatasetGenerator,
    InvalidDatasetStatusError,
)


def make_dataset(**kwargs) -> SimpleNamespace:
    defaults = {
        "id": 1,
        "name": "ds1",
        "status": "draft",
        "size": 0,
        "quality_score": None,
        "description": None,
        "source": None,
        "metadata": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def make_entry(**kwargs) -> SimpleNamespace:
    defaults = {
        "id": 1,
        "dataset_id": 1,
        "difficulty": None,
        "confidence": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


class TestStatusTransitionValidation:
    """Tests for _validate_dataset_status_transition."""

    def test_draft_to_review_allowed(self) -> None:
        GoldenDatasetGenerator._validate_dataset_status_transition("draft", "review")

    def test_review_to_approved_allowed(self) -> None:
        GoldenDatasetGenerator._validate_dataset_status_transition("review", "approved")

    def test_review_back_to_draft_allowed(self) -> None:
        GoldenDatasetGenerator._validate_dataset_status_transition("review", "draft")

    def test_same_status_is_noop(self) -> None:
        GoldenDatasetGenerator._validate_dataset_status_transition("review", "review")

    def test_archived_is_terminal(self) -> None:
        with pytest.raises(InvalidDatasetStatusError):
            GoldenDatasetGenerator._validate_dataset_status_transition("archived", "draft")

    def test_draft_to_approved_not_allowed(self) -> None:
        with pytest.raises(InvalidDatasetStatusError):
            GoldenDatasetGenerator._validate_dataset_status_transition("draft", "approved")

    def test_invalid_target_status(self) -> None:
        with pytest.raises(InvalidDatasetStatusError):
            GoldenDatasetGenerator._validate_dataset_status_transition("draft", "bogus")


class TestCreateDatasetValidation:
    """Tests for create_dataset's input validation, before any DB write."""

    def test_rejects_invalid_dataset_type(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        with pytest.raises(ValueError, match="Invalid dataset_type"):
            generator.create_dataset(name="ds1", dataset_type="bogus", task_type="t")

    def test_rejects_duplicate_name_and_version(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset_by_name_version = MagicMock(return_value=make_dataset())
        with pytest.raises(ValueError, match="already exists"):
            generator.create_dataset(name="ds1", dataset_type="classification", task_type="t")


class TestUpdateDataset:
    """Tests for update_dataset's validation and None handling."""

    def test_returns_none_when_dataset_missing(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=None)
        result = generator.update_dataset(dataset_id=999, description="x")
        assert result is None

    def test_rejects_quality_score_out_of_range(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=make_dataset())
        with pytest.raises(ValueError, match="quality_score"):
            generator.update_dataset(dataset_id=1, quality_score=1.5)

    def test_updates_description_in_place(self) -> None:
        dataset = make_dataset()
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.update_dataset(dataset_id=1, description="new description")
        assert dataset.description == "new description"


class TestDatasetLifecycle:
    """Tests for submit_for_review / approve_dataset / reject_dataset / archive_dataset."""

    def test_submit_for_review_returns_none_when_missing(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=None)
        assert generator.submit_for_review(dataset_id=999) is None

    def test_submit_for_review_transitions_draft_to_review(self) -> None:
        dataset = make_dataset(status="draft")
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.submit_for_review(dataset_id=1)
        assert dataset.status == "review"

    def test_approve_dataset_requires_review_status(self) -> None:
        dataset = make_dataset(status="draft")
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        with pytest.raises(InvalidDatasetStatusError):
            generator.approve_dataset(dataset_id=1)

    def test_approve_dataset_from_review(self) -> None:
        dataset = make_dataset(status="review")
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.approve_dataset(dataset_id=1)
        assert dataset.status == "approved"

    def test_reject_dataset_returns_to_draft(self) -> None:
        dataset = make_dataset(status="review")
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.reject_dataset(dataset_id=1)
        assert dataset.status == "draft"

    def test_archive_dataset_from_approved(self) -> None:
        dataset = make_dataset(status="approved")
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.archive_dataset(dataset_id=1)
        assert dataset.status == "archived"


class TestAddEntryValidation:
    """Tests for add_entry's input validation."""

    def test_rejects_missing_dataset(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="not found"):
            generator.add_entry(dataset_id=999, input_data={}, output_data={})

    def test_rejects_difficulty_out_of_range(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=make_dataset())
        with pytest.raises(ValueError, match="difficulty"):
            generator.add_entry(dataset_id=1, input_data={}, output_data={}, difficulty=1.5)

    def test_rejects_confidence_out_of_range(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=make_dataset())
        with pytest.raises(ValueError, match="confidence"):
            generator.add_entry(dataset_id=1, input_data={}, output_data={}, confidence=-0.1)


class TestAddEntriesBatchValidation:
    """Tests for add_entries_batch's guard clauses."""

    def test_rejects_missing_dataset(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="not found"):
            generator.add_entries_batch(dataset_id=999, entries=[])


class TestDeleteEntry:
    """Tests for delete_entry's not-found handling."""

    def test_returns_false_when_entry_missing(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_entry = MagicMock(return_value=None)
        assert generator.delete_entry(entry_id=999) is False


class TestQualityScoreCalculation:
    """Tests for _calculate_quality_score, pure computation over validation_results."""

    def test_zero_entries_scores_zero(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        score = generator._calculate_quality_score({"total_entries": 0})
        assert score == 0.0

    def test_full_coverage_no_issues_scores_one(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        validation_results = {
            "total_entries": 10,
            "issues": [],
            "quality_metrics": {
                "difficulty": {"count": 10},
                "confidence": {"count": 10},
            },
        }
        score = generator._calculate_quality_score(validation_results)
        assert score == 1.0

    def test_partial_coverage_lowers_score(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        validation_results = {
            "total_entries": 10,
            "issues": [],
            "quality_metrics": {"difficulty": {"count": 5}},
        }
        score = generator._calculate_quality_score(validation_results)
        assert 0.0 < score < 1.0

    def test_issues_reduce_score(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        base = {
            "total_entries": 10,
            "issues": [],
            "quality_metrics": {
                "difficulty": {"count": 10},
                "confidence": {"count": 10},
            },
        }
        with_issues = {**base, "issues": ["problem 1", "problem 2"]}
        score_clean = generator._calculate_quality_score(base)
        score_with_issues = generator._calculate_quality_score(with_issues)
        assert score_with_issues < score_clean

    def test_score_is_clamped_between_zero_and_one(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        validation_results = {
            "total_entries": 1,
            "issues": ["a"] * 20,
            "quality_metrics": {},
        }
        score = generator._calculate_quality_score(validation_results)
        assert 0.0 <= score <= 1.0


class TestValidateDataset:
    """Tests for validate_dataset's reporting of empty vs populated datasets."""

    def test_rejects_missing_dataset(self) -> None:
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="not found"):
            generator.validate_dataset(dataset_id=999)

    def test_empty_dataset_is_invalid(self) -> None:
        dataset = make_dataset()
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.list_entries = MagicMock(return_value=[])

        result = generator.validate_dataset(dataset_id=1)

        assert result["is_valid"] is False
        assert "no entries" in result["issues"][0]

    def test_populated_dataset_reports_quality_metrics(self) -> None:
        dataset = make_dataset()
        entries = [
            make_entry(difficulty=0.5, confidence=0.9),
            make_entry(difficulty=0.7, confidence=0.8),
        ]
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.list_entries = MagicMock(return_value=entries)

        result = generator.validate_dataset(dataset_id=1)

        assert result["is_valid"] is True
        assert result["quality_metrics"]["difficulty"]["count"] == 2
        assert result["quality_metrics"]["confidence"]["count"] == 2
        assert dataset.quality_score == result["quality_score"]

    def test_partial_coverage_flagged_as_issue(self) -> None:
        dataset = make_dataset()
        entries = [
            make_entry(difficulty=0.5, confidence=None),
            make_entry(difficulty=None, confidence=0.8),
        ]
        generator = GoldenDatasetGenerator(session=MagicMock())
        generator.get_dataset = MagicMock(return_value=dataset)
        generator.list_entries = MagicMock(return_value=entries)

        result = generator.validate_dataset(dataset_id=1)

        assert any("difficulty scores" in issue for issue in result["issues"])
        assert any("confidence scores" in issue for issue in result["issues"])


class TestContextManager:
    """Tests for the session lifecycle context manager."""

    def test_injected_session_is_not_closed_on_exit(self) -> None:
        session = MagicMock()
        generator = GoldenDatasetGenerator(session=session)
        with generator:
            pass
        session.close.assert_not_called()
