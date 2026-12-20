"""Tests for the deployment pipeline DAG and its step functions (Issue #1393)."""

from __future__ import annotations

from astroml.pipeline.dags.deployment_pipeline import (
    create_deployment_dag,
    deploy_canary_endpoint,
    promote_production,
    run_smoke_tests,
    send_deployment_notification,
    validate_deployment_package,
)
from astroml.pipeline.orchestrator import LocalPipelineOrchestrator, PipelineRunStatus, TaskStatus


class TestStepFunctions:
    def test_validate_deployment_package_reports_success(self):
        result = validate_deployment_package({})
        assert result == {"valid_checksum": True, "dependencies_satisfied": True}

    def test_deploy_canary_endpoint_returns_expected_shape(self):
        result = deploy_canary_endpoint({})
        assert result["canary_traffic_pct"] == 10
        assert result["endpoint"].startswith("https://")

    def test_run_smoke_tests_returns_latency_and_error_rate(self):
        result = run_smoke_tests({})
        assert "latency_p99_ms" in result
        assert result["error_rate"] == 0.0

    def test_promote_production_marks_full_traffic(self):
        result = promote_production({})
        assert result["traffic_pct"] == 100
        assert result["status"] == "active_in_production"

    def test_send_deployment_notification_reports_sent(self):
        result = send_deployment_notification({})
        assert result["notification_sent"] is True
        assert result["channel"] == "#mlops-alerts"


class TestCreateDeploymentDag:
    def test_uses_default_dag_id_when_not_given(self):
        dag = create_deployment_dag()
        assert dag.dag_id == "astroml_deployment_pipeline"

    def test_accepts_custom_dag_id(self):
        dag = create_deployment_dag("custom_id")
        assert dag.dag_id == "custom_id"

    def test_registers_all_five_tasks(self):
        dag = create_deployment_dag()
        for task_id in (
            "validate_package",
            "deploy_canary",
            "run_smoke_tests",
            "promote_production",
            "send_notification",
        ):
            assert dag.get_task(task_id) is not None

    def test_tasks_are_chained_in_the_expected_linear_order(self):
        dag = create_deployment_dag()
        order = dag.topological_sort()
        expected = [
            "validate_package",
            "deploy_canary",
            "run_smoke_tests",
            "promote_production",
            "send_notification",
        ]
        assert order == expected

    def test_dag_metadata_matches_deployment_intent(self):
        dag = create_deployment_dag()
        assert dag.sla_seconds == 900
        assert dag.schedule_interval is None
        assert "canary" in dag.tags


class TestDeploymentDagExecution:
    def test_full_pipeline_run_succeeds_end_to_end(self):
        dag = create_deployment_dag()
        orchestrator = LocalPipelineOrchestrator()
        run = orchestrator.run_dag(dag)

        assert run.status == PipelineRunStatus.COMPLETED
        assert len(run.task_results) == 5
        for result in run.task_results.values():
            assert result.status == TaskStatus.SUCCESS

    def test_run_output_is_threaded_into_context_for_downstream_tasks(self):
        dag = create_deployment_dag()
        orchestrator = LocalPipelineOrchestrator()
        run = orchestrator.run_dag(dag)

        assert run.context["validate_package_output"] == {
            "valid_checksum": True,
            "dependencies_satisfied": True,
        }
        assert run.context["promote_production_output"]["status"] == "active_in_production"
