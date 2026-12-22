"""Focused tests for astroml.validation.api_validation (#1410)."""

from datetime import datetime, timedelta

import pytest

from astroml.validation import api_validation as av


VALID_PUBKEY = "G" + "A" * 55
VALID_PUBKEY_2 = "G" + "B" * 55
VALID_HASH = "a" * 64


def _transaction(**overrides):
    base = {
        "hash": VALID_HASH,
        "ledger_sequence": 100,
        "source_account": VALID_PUBKEY,
        "fee": 100,
        "created_at": datetime(2024, 1, 1),
    }
    base.update(overrides)
    return base


class TestTransactionInput:
    def test_valid_transaction_passes(self):
        result = av.validate_transaction_input(_transaction())
        assert result.is_valid is True
        assert result.errors == []

    def test_invalid_hash_rejected(self):
        result = av.validate_transaction_input(_transaction(hash="not-a-hash"))
        assert result.is_valid is False
        assert any(e.field == "hash" for e in result.errors)

    def test_hash_is_lowercased(self):
        tx = av.TransactionInput(**_transaction(hash="A" * 64))
        assert tx.hash == "a" * 64

    def test_invalid_public_key_rejected(self):
        result = av.validate_transaction_input(_transaction(source_account="not-a-valid-key"))
        assert result.is_valid is False

    def test_asset_code_uppercased(self):
        tx = av.TransactionInput(**_transaction(asset_code="usdc"))
        assert tx.asset_code == "USDC"

    def test_invalid_asset_code_rejected(self):
        result = av.validate_transaction_input(_transaction(asset_code="!!!"))
        assert result.is_valid is False

    def test_negative_fee_rejected(self):
        result = av.validate_transaction_input(_transaction(fee=-1))
        assert result.is_valid is False

    def test_invalid_memo_type_rejected(self):
        result = av.validate_transaction_input(_transaction(memo_type="bogus"))
        assert result.is_valid is False

    def test_valid_memo_type_normalized(self):
        tx = av.TransactionInput(**_transaction(memo_type="TEXT"))
        assert tx.memo_type == "text"

    def test_missing_required_field_rejected(self):
        payload = _transaction()
        del payload["hash"]
        result = av.validate_transaction_input(payload)
        assert result.is_valid is False
        assert result.error_count if hasattr(result, "error_count") else True


class TestAccountInput:
    def test_valid_account_passes(self):
        result = av.validate_account_input({"account_id": VALID_PUBKEY})
        assert result.is_valid is True

    def test_invalid_account_id_rejected(self):
        result = av.validate_account_input({"account_id": "bad"})
        assert result.is_valid is False

    def test_negative_balance_rejected(self):
        result = av.validate_account_input({"account_id": VALID_PUBKEY, "balance": -5})
        assert result.is_valid is False

    def test_home_domain_lowercased(self):
        account = av.AccountInput(account_id=VALID_PUBKEY, home_domain="Example")
        assert account.home_domain == "example"


class TestScoreRequestInput:
    def test_valid_score_request_passes(self):
        result = av.validate_score_request({"accounts": [VALID_PUBKEY]})
        assert result.is_valid is True

    def test_empty_accounts_rejected(self):
        result = av.validate_score_request({"accounts": []})
        assert result.is_valid is False

    def test_invalid_account_in_list_rejected(self):
        result = av.validate_score_request({"accounts": [VALID_PUBKEY, "bad-account"]})
        assert result.is_valid is False

    def test_duplicate_accounts_deduplicated(self):
        req = av.ScoreRequestInput(accounts=[VALID_PUBKEY, VALID_PUBKEY])
        assert len(req.accounts) == 1

    def test_edges_validated(self):
        result = av.validate_score_request(
            {
                "accounts": [VALID_PUBKEY],
                "edges": [{"src": VALID_PUBKEY, "dst": VALID_PUBKEY_2, "amount": 10}],
            }
        )
        assert result.is_valid is True

    def test_invalid_edge_account_rejected(self):
        result = av.validate_score_request(
            {
                "accounts": [VALID_PUBKEY],
                "edges": [{"src": "bad", "dst": VALID_PUBKEY_2}],
            }
        )
        assert result.is_valid is False


class TestFeatureDataInput:
    def test_valid_feature_data_passes(self):
        result = av.validate_feature_data(
            {"account_id": "acct-1", "features": {"score": 0.5}}
        )
        assert result.is_valid is True

    def test_empty_features_rejected(self):
        result = av.validate_feature_data({"account_id": "acct-1", "features": {}})
        assert result.is_valid is False

    def test_invalid_feature_name_rejected(self):
        result = av.validate_feature_data(
            {"account_id": "acct-1", "features": {"1bad": 1}}
        )
        assert result.is_valid is False

    def test_nan_feature_rejected(self):
        with pytest.raises(ValueError):
            av.FeatureDataInput(account_id="acct-1", features={"x": float("nan")})

    def test_infinite_feature_rejected(self):
        with pytest.raises(ValueError):
            av.FeatureDataInput(account_id="acct-1", features={"x": float("inf")})

    def test_invalid_account_id_rejected(self):
        result = av.validate_feature_data(
            {"account_id": "bad id!", "features": {"x": 1}}
        )
        assert result.is_valid is False


class TestLedgerInput:
    def test_valid_ledger_passes(self):
        ledger = av.LedgerInput(
            sequence=1,
            hash=VALID_HASH,
            closed_at=datetime(2024, 1, 1),
        )
        assert ledger.sequence == 1

    def test_invalid_hash_rejected(self):
        with pytest.raises(Exception):
            av.LedgerInput(sequence=1, hash="bad", closed_at=datetime(2024, 1, 1))

    def test_hash_lowercased(self):
        ledger = av.LedgerInput(
            sequence=1, hash=VALID_HASH.upper(), closed_at=datetime(2024, 1, 1)
        )
        assert ledger.hash == VALID_HASH


class TestValidationPipeline:
    def test_pipeline_runs_validators_and_passes(self):
        # add_validator's kwargs construct the validator instance directly;
        # the data argument to validate() is re-checked via model_validate.
        pipeline = av.ValidationPipeline()
        pipeline.add_validator(av.AccountInput, account_id=VALID_PUBKEY)
        result = pipeline.validate({"account_id": VALID_PUBKEY})
        assert result.is_valid is True

    def test_pipeline_collects_errors(self):
        pipeline = av.ValidationPipeline()
        pipeline.add_validator(av.AccountInput, account_id=VALID_PUBKEY)
        result = pipeline.validate({"account_id": "bad"})
        assert result.is_valid is False
        assert len(result.errors) > 0

    def test_pipeline_validate_batch(self):
        pipeline = av.ValidationPipeline()
        pipeline.add_validator(av.AccountInput, account_id=VALID_PUBKEY)
        results = pipeline.validate_batch(
            [{"account_id": VALID_PUBKEY}, {"account_id": VALID_PUBKEY_2}]
        )
        assert len(results) == 2
        assert all(r.is_valid for r in results)


class TestCustomValidationRules:
    def test_transaction_limits_within_bound(self):
        result = av.CustomValidationRules.validate_transaction_limits(100)
        assert result.is_valid is True

    def test_transaction_limits_exceeded(self):
        result = av.CustomValidationRules.validate_transaction_limits(
            2_000_000_000, max_amount=1_000_000_000
        )
        assert result.is_valid is False
        assert result.errors[0].error_type == "EXCEEDS_LIMIT"

    def test_account_age_sufficient(self):
        created = datetime.utcnow() - timedelta(days=30)
        result = av.CustomValidationRules.validate_account_age(created, min_age_days=1)
        assert result.is_valid is True

    def test_account_age_insufficient(self):
        created = datetime.utcnow()
        result = av.CustomValidationRules.validate_account_age(created, min_age_days=30)
        assert result.is_valid is False
        assert result.errors[0].error_type == "INSUFFICIENT_AGE"

    def test_feature_range_within_bounds(self):
        result = av.CustomValidationRules.validate_feature_range(
            {"x": 5}, {"x": (0, 10)}
        )
        assert result.is_valid is True

    def test_feature_range_out_of_bounds(self):
        result = av.CustomValidationRules.validate_feature_range(
            {"x": 50}, {"x": (0, 10)}
        )
        assert result.is_valid is False
        assert result.errors[0].error_type == "OUT_OF_RANGE"

    def test_no_negative_features_passes(self):
        result = av.CustomValidationRules.validate_no_negative_features({"x": 5})
        assert result.is_valid is True

    def test_negative_feature_rejected(self):
        result = av.CustomValidationRules.validate_no_negative_features({"x": -5})
        assert result.is_valid is False
        assert result.errors[0].error_type == "NEGATIVE_VALUE"


class TestValidationErrorAndResultSerialization:
    def test_validation_error_to_dict(self):
        error = av.ValidationError(field="x", message="bad", error_type="TYPE", value=1)
        assert error.to_dict() == {
            "field": "x",
            "message": "bad",
            "error_type": "TYPE",
            "value": 1,
        }

    def test_validation_result_to_dict(self):
        result = av.ValidationResult(is_valid=False, errors=[av.ValidationError("x", "bad", "TYPE")])
        serialized = result.to_dict()
        assert serialized["is_valid"] is False
        assert serialized["error_count"] == 1
