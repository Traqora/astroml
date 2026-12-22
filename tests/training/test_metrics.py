"""Focused tests for astroml.training.metrics Prometheus metric definitions."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

from astroml.training import metrics


class TestMetricTypes:
    def test_training_epochs_total_is_counter(self):
        assert isinstance(metrics.TRAINING_EPOCHS_TOTAL, Counter)

    def test_training_loss_is_gauge(self):
        assert isinstance(metrics.TRAINING_LOSS, Gauge)

    def test_training_accuracy_is_gauge(self):
        assert isinstance(metrics.TRAINING_ACCURACY, Gauge)

    def test_training_duration_is_histogram(self):
        assert isinstance(metrics.TRAINING_DURATION, Histogram)

    def test_model_parameters_is_gauge(self):
        assert isinstance(metrics.MODEL_PARAMETERS, Gauge)

    def test_learning_rate_is_gauge(self):
        assert isinstance(metrics.LEARNING_RATE, Gauge)

    def test_gradient_norm_is_histogram(self):
        assert isinstance(metrics.GRADIENT_NORM, Histogram)

    def test_inference_requests_total_is_counter(self):
        assert isinstance(metrics.INFERENCE_REQUESTS_TOTAL, Counter)

    def test_inference_latency_is_histogram(self):
        assert isinstance(metrics.INFERENCE_LATENCY, Histogram)

    def test_inference_errors_total_is_counter(self):
        assert isinstance(metrics.INFERENCE_ERRORS_TOTAL, Counter)


class TestMetricUsage:
    def test_training_epochs_total_increments_with_labels(self):
        metrics.TRAINING_EPOCHS_TOTAL.labels(model_type="xgboost", dataset="fraud_v1").inc()
        sample_value = metrics.TRAINING_EPOCHS_TOTAL.labels(
            model_type="xgboost", dataset="fraud_v1"
        )._value.get()
        assert sample_value >= 1

    def test_training_loss_set_and_read(self):
        metrics.TRAINING_LOSS.labels(model_type="xgboost", dataset="fraud_v1", phase="train").set(
            0.42
        )
        value = metrics.TRAINING_LOSS.labels(
            model_type="xgboost", dataset="fraud_v1", phase="train"
        )._value.get()
        assert value == 0.42

    def test_training_accuracy_requires_all_labels(self):
        import pytest

        with pytest.raises(ValueError):
            metrics.TRAINING_ACCURACY.labels(model_type="xgboost").set(0.9)

    def test_model_parameters_single_label(self):
        metrics.MODEL_PARAMETERS.labels(model_type="xgboost").set(1024)
        value = metrics.MODEL_PARAMETERS.labels(model_type="xgboost")._value.get()
        assert value == 1024

    def test_gradient_norm_observe(self):
        metrics.GRADIENT_NORM.labels(model_type="xgboost").observe(1.5)
        sample = metrics.GRADIENT_NORM.labels(model_type="xgboost")
        assert sample._sum.get() >= 1.5

    def test_inference_errors_total_increments_with_error_type(self):
        metrics.INFERENCE_ERRORS_TOTAL.labels(model_type="xgboost", error_type="timeout").inc()
        value = metrics.INFERENCE_ERRORS_TOTAL.labels(
            model_type="xgboost", error_type="timeout"
        )._value.get()
        assert value >= 1

    def test_inference_latency_time_context_manager(self):
        with metrics.INFERENCE_LATENCY.labels(model_type="xgboost").time():
            pass
        sample = metrics.INFERENCE_LATENCY.labels(model_type="xgboost")
        assert sample._count.get() >= 1
