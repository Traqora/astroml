"""Tests for astroml.training.metrics_server (Issue #1407)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from astroml.training import metrics_server
from astroml.utils.exceptions import AstroMLError


@pytest.fixture(autouse=True)
def reset_module_state():
    """Reset module-level globals around each test so tests don't leak state."""
    original_running = metrics_server._metrics_server_running
    original_port = metrics_server._metrics_server_port
    metrics_server._metrics_server_running = False
    metrics_server._metrics_server_port = 8000
    yield
    metrics_server._metrics_server_running = original_running
    metrics_server._metrics_server_port = original_port


class TestGetMetricsPort:
    """Tests for get_metrics_port."""

    def test_returns_default_when_no_env_var(self, monkeypatch) -> None:
        monkeypatch.delenv("PROMETHEUS_PORT", raising=False)
        assert metrics_server.get_metrics_port() == 8000

    def test_reads_from_environment_variable(self, monkeypatch) -> None:
        monkeypatch.setenv("PROMETHEUS_PORT", "9999")
        assert metrics_server.get_metrics_port() == 9999

    def test_invalid_env_var_falls_back_to_default(self, monkeypatch) -> None:
        monkeypatch.setenv("PROMETHEUS_PORT", "not-a-number")
        assert metrics_server.get_metrics_port() == 8000

    def test_updates_module_level_port_cache(self, monkeypatch) -> None:
        monkeypatch.setenv("PROMETHEUS_PORT", "9090")
        metrics_server.get_metrics_port()
        assert metrics_server._metrics_server_port == 9090


class TestStartMetricsServer:
    """Tests for start_metrics_server."""

    def test_starts_server_successfully(self) -> None:
        with patch("prometheus_client.start_http_server") as mock_start:
            result = metrics_server.start_metrics_server(port=8001)

        mock_start.assert_called_once_with(8001)
        assert result is True
        assert metrics_server.is_metrics_server_running() is True

    def test_returns_false_when_already_running(self) -> None:
        metrics_server._metrics_server_running = True
        with patch("prometheus_client.start_http_server") as mock_start:
            result = metrics_server.start_metrics_server(port=8002)

        mock_start.assert_not_called()
        assert result is False

    def test_uses_configured_port_when_none_given(self, monkeypatch) -> None:
        monkeypatch.setenv("PROMETHEUS_PORT", "8500")
        with patch("prometheus_client.start_http_server") as mock_start:
            metrics_server.start_metrics_server()

        mock_start.assert_called_once_with(8500)

    def test_port_already_in_use_marks_running_and_returns_false(self) -> None:
        err = OSError()
        err.errno = 48
        with patch("prometheus_client.start_http_server", side_effect=err):
            result = metrics_server.start_metrics_server(port=8001)

        assert result is False
        assert metrics_server.is_metrics_server_running() is True

    def test_port_in_use_errno_98_also_handled(self) -> None:
        err = OSError()
        err.errno = 98
        with patch("prometheus_client.start_http_server", side_effect=err):
            result = metrics_server.start_metrics_server(port=8001)

        assert result is False
        assert metrics_server.is_metrics_server_running() is True

    def test_other_os_error_returns_false_without_marking_running(self) -> None:
        err = OSError()
        err.errno = 13  # Permission denied
        with patch("prometheus_client.start_http_server", side_effect=err):
            result = metrics_server.start_metrics_server(port=8001)

        assert result is False
        assert metrics_server.is_metrics_server_running() is False

    def test_astroml_error_returns_false(self) -> None:
        with patch("prometheus_client.start_http_server", side_effect=AstroMLError("boom")):
            result = metrics_server.start_metrics_server(port=8001)

        assert result is False
        assert metrics_server.is_metrics_server_running() is False


class TestIsMetricsServerRunning:
    """Tests for is_metrics_server_running."""

    def test_false_by_default(self) -> None:
        assert metrics_server.is_metrics_server_running() is False

    def test_true_after_successful_start(self) -> None:
        with patch("prometheus_client.start_http_server"):
            metrics_server.start_metrics_server(port=8001)
        assert metrics_server.is_metrics_server_running() is True


class TestSetMetricsPort:
    """Tests for set_metrics_port."""

    def test_updates_module_level_port(self) -> None:
        metrics_server.set_metrics_port(9500)
        assert metrics_server._metrics_server_port == 9500

    def test_subsequent_start_uses_the_set_port(self) -> None:
        metrics_server.set_metrics_port(9600)
        with patch("prometheus_client.start_http_server") as mock_start:
            metrics_server.start_metrics_server()

        mock_start.assert_called_once_with(9600)
