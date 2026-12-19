"""Tests for astroml.pipeline.dags.evaluation_pipeline (Issue #1394)."""

from __future__ import annotations

from astroml.pipeline.dags.evaluation_pipeline import (
    audit_fairness_bias,
    compare_champion_challenger,
    create_evaluation_dag,
    evaluate_metrics,
    load_candidate_model,
)
from astroml.pipeline.orchestrator import DAGDefinition, PipelineTask


class TestLoadCandidateModel:
    """Tests for load_candidate_model."""

    def test_returns_candidate_metadata(self) -> None:
        result = load_candidate_model({})
        assert result["candidate_id"] == "model_candidate_v2"
        assert result["architecture"] == "GraphSage"

    def test_ignores_context_contents(self) -> None:
        result = load_candidate_model({"unrelated": "value"})
        assert "candidate_id" in result


class TestEvaluateMetrics:
    """Tests for evaluate_metrics."""

    def test_returns_expected_metric_keys(self) -> None:
        result = evaluate_metrics({})
        assert set(result) == {"roc_auc", "f1_score", "precision"}

    def test_metric_values_in_valid_range(self) -> None:
        result = evaluate_metrics({})
        for value in result.values():
            assert 0.0 <= value <= 1.0


class TestAuditFairnessBias:
    """Tests for audit_fairness_bias."""

    def test_fairness_passed_flag(self) -> None:
        result = audit_fairness_bias({})
        assert result["fairness_passed"] is True

    def test_disparate_impact_ratio_present(self) -> None:
        result = audit_fairness_bias({})
        assert result["disparate_impact_ratio"] == 0.98


class TestCompareChampionChallenger:
    """Tests for compare_champion_challenger."""

    def test_promotion_decision(self) -> None:
        result = compare_champion_challenger({})
        assert result["promoted_to_candidate"] is True

    def test_improvement_percentage(self) -> None:
        result = compare_champion_challenger({})
        assert result["improvement_pct"] == 2.4


class TestCreateEvaluationDag:
    """Tests for create_evaluation_dag factory."""

    def test_returns_dag_definition(self) -> None:
        dag = create_evaluation_dag()
        assert isinstance(dag, DAGDefinition)
        assert dag.dag_id == "astroml_evaluation_pipeline"

    def test_custom_dag_id(self) -> None:
        dag = create_evaluation_dag(dag_id="custom_eval")
        assert dag.dag_id == "custom_eval"

    def test_registers_all_tasks(self) -> None:
        dag = create_evaluation_dag()
        for task_id in [
            "load_candidate",
            "evaluate_metrics",
            "audit_fairness",
            "compare_champion",
        ]:
            task = dag.get_task(task_id)
            assert isinstance(task, PipelineTask)

    def test_task_dependency_chain(self) -> None:
        dag = create_evaluation_dag()
        order = dag.topological_sort()
        assert order.index("load_candidate") < order.index("evaluate_metrics")
        assert order.index("evaluate_metrics") < order.index("audit_fairness")
        assert order.index("audit_fairness") < order.index("compare_champion")

    def test_metadata(self) -> None:
        dag = create_evaluation_dag()
        assert dag.schedule_interval == "0 4 * * *"
        assert dag.sla_seconds == 1800
        assert "evaluation" in dag.tags
