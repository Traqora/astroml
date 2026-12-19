"""Keeps docs/database-backup-restore.md complete and in step with the code (#1143).

The document is the operator-facing contract for backup and restore. This
test fails when a required section disappears or when a documented default
drifts from ``astroml.backup.BackupConfig``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from astroml.backup import BackupConfig

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "database-backup-restore.md"

REQUIRED_SECTIONS = [
    "## Scope",
    "## Recovery objectives",
    "## What must be backed up",
    "## Backup requirements",
    "## Configuration",
    "## Creating a backup",
    "## Restoring",
    "## Failure cases an operator must expect",
    "## Verification expectations",
]

REQUIRED_FAILURE_CASES = [
    "Checksum mismatch",
    "encryption key",
    "Missing metadata",
    "Wrong backup type",
    "Disk exhaustion",
]


def missing_sections(text: str) -> list[str]:
    """Return the required sections absent from ``text`` (empty == valid)."""
    return [section for section in REQUIRED_SECTIONS if section not in text]


@pytest.fixture(scope="module")
def doc_text() -> str:
    assert DOC.exists(), f"missing backup/restore document: {DOC}"
    return DOC.read_text(encoding="utf-8")


def test_document_has_every_required_section(doc_text):
    assert missing_sections(doc_text) == []


def test_validator_rejects_a_document_missing_a_section(doc_text):
    """The failure case: a doc without the restore procedure is not accepted."""
    broken = doc_text.replace("## Restoring", "## Something else")
    assert missing_sections(broken) == ["## Restoring"]


@pytest.mark.parametrize(
    "field_name",
    ["retention_days", "max_backups", "schedule_interval_hours", "verify_after_backup"],
)
def test_documented_defaults_match_backup_config(doc_text, field_name):
    defaults = {f.name: f.default for f in dataclasses.fields(BackupConfig)}
    assert f"`{defaults[field_name]}`" in doc_text, (
        f"docs/database-backup-restore.md does not state the current default "
        f"for {field_name} ({defaults[field_name]!r})"
    )


def test_encryption_key_sources_are_documented(doc_text):
    assert "BACKUP_ENCRYPTION_KEY" in doc_text
    assert "SECRET_KEY" in doc_text


def test_expected_failure_cases_are_documented(doc_text):
    for case in REQUIRED_FAILURE_CASES:
        assert case.lower() in doc_text.lower(), f"failure case not documented: {case}"
