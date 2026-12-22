"""Tests for astroml.pipeline.dags.training_pipeline (Issue #1395)."""

from __future__ import annotations

from astroml.pipeline.dags.training_pipeline import (
    compute_features,
    create_training_dag,
    export_checkpoint,
    ingest_training_data,
    train_model,
    validate_data,
)
from astroml.pipeline.orchestrator import DAGDefinition, PipelineTask


class TestIngestTrainingData:
    """Tests for ingest_training_data."""

    def test_returns_ingested_status(self) -> None:
        result = ingest_training_data({})
        assert result["status"] == "ingested"

    def test_returns_record_count(self) -> None:
        result = ingest_training_data({})
        assert result["raw_records_count"] == 10000


class TestValidateData:
    """Tests for validate_data."""

    def test_valid_flag(self) -> None:
        result = validate_data({})
        assert result["is_valid"] is True

    def test_no_anomalies_detected(self) -> None:
        result = validate_data({})
        assert result["anomalies_detected"] == 0


class TestComputeFeatures:
    """Tests for compute_features."""

    def test_feature_list_matches_count(self) -> None:
        result = compute_features({})
        assert len(result["features_computed"]) == result["feature_count"]

    def test_expected_feature_names(self) -> None:
        result = compute_features({})
        assert "tx_rate" in result["features_computed"]
        assert "pagerank" in result["features_computed"]
        assert "degree" in result["features_computed"]


class TestTrainModel:
    """Tests for train_model."""

    def test_returns_model_name(self) -> None:
        result = train_model({})
        assert result["model_name"] == "stellar_gnn_v2"

    def test_returns_positive_epochs(self) -> None:
        result = train_model({})
        assert result["epochs"] > 0

    def test_returns_non_negative_loss(self) -> None:
        result = train_model({})
        assert result["loss"] >= 0.0


class TestExportCheckpoint:
    """Tests for export_checkpoint."""

    def test_returns_saved_status(self) -> None:
        result = export_checkpoint({})
        assert result["status"] == "saved"

    def test_checkpoint_uri_format(self) -> None:
        result = export_checkpoint({})
        assert result["checkpoint_uri"].startswith("s3://")


class TestCreateTrainingDag:
    """Tests for create_training_dag factory."""

    def test_returns_dag_definition(self) -> None:
        dag = create_training_dag()
        assert isinstance(dag, DAGDefinition)
        assert dag.dag_id == "astroml_training_pipeline"

    def test_custom_dag_id(self) -> None:
        dag = create_training_dag(dag_id="custom_training")
        assert dag.dag_id == "custom_training"

    def test_registers_all_tasks(self) -> None:
        dag = create_training_dag()
        for task_id in [
            "ingest_data",
            "validate_data",
            "compute_features",
            "train_model",
            "export_checkpoint",
        ]:
            task = dag.get_task(task_id)
            assert isinstance(task, PipelineTask)

    def test_task_dependency_chain(self) -> None:
        dag = create_training_dag()
        order = dag.topological_sort()
        assert order.index("ingest_data") < order.index("validate_data")
        assert order.index("validate_data") < order.index("compute_features")
        assert order.index("compute_features") < order.index("train_model")
        assert order.index("train_model") < order.index("export_checkpoint")

    def test_metadata(self) -> None:
        dag = create_training_dag()
        assert dag.schedule_interval == "0 2 * * *"
        assert dag.sla_seconds == 3600
        assert "training" in dag.tags
