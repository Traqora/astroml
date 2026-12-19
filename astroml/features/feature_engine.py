"""Feature computation engine for the Feature Store.

This module provides the core computation engine that orchestrates feature
calculation using existing feature modules and manages the computation pipeline.

Implements the FeatureComputer ABC for dependency injection (issue #573).
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from abc import abstractmethod
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import (
    Any,
    Protocol,
    runtime_checkable,
)

import pandas as pd

from astroml.utils.exceptions import AstroMLError

from ..cache import cached_feature
from ..core.abstracts import FeatureComputer as CoreFeatureComputer

logger = logging.getLogger(__name__)


class ComputationStatus(Enum):
    """Status of feature computation."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FeatureDependencyType(Enum):
    """Types of feature dependencies."""

    DATA = "data"  # Depends on raw data
    FEATURE = "feature"  # Depends on another feature
    EXTERNAL = "external"  # Depends on external data source


@dataclass
class FeatureDependency:
    """Definition of a feature dependency.

    Attributes:
        name: Dependency name
        dependency_type: Type of dependency
        parameters: Dependency parameters
        required: Whether this dependency is required
    """

    name: str
    dependency_type: FeatureDependencyType
    parameters: dict[str, Any] = field(default_factory=dict)
    required: bool = True


@dataclass
class ComputationTask:
    """A feature computation task.

    Attributes:
        task_id: Unique task identifier
        feature_name: Feature name to compute
        data: Input data
        parameters: Computation parameters
        dependencies: List of dependencies
        status: Computation status
        created_at: Task creation time
        started_at: Task start time
        completed_at: Task completion time
        error: Error information if failed
        result: Computation result
    """

    task_id: str
    feature_name: str
    data: pd.DataFrame
    parameters: dict[str, Any] = field(default_factory=dict)
    dependencies: list[FeatureDependency] = field(default_factory=list)
    status: ComputationStatus = ComputationStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: str | None = None
    result: pd.DataFrame | None = None

    @property
    def duration(self) -> timedelta | None:
        """Task execution duration."""
        if self.started_at and self.completed_at:
            return self.completed_at - self.started_at
        return None


@runtime_checkable
class FeatureComputer(Protocol):
    """Protocol for feature computation functions."""

    def __call__(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute features from input data.

        Args:
            data: Input DataFrame
            entity_col: Entity identifier column
            timestamp_col: Timestamp column
            **kwargs: Additional parameters

        Returns:
            DataFrame with computed features indexed by entity
        """
        ...

    def get_feature_schema(self) -> dict[str, Any]:
        """Get the schema of features produced by this computer (issue #573).

        Returns:
            Dictionary mapping feature names to their types/descriptions
        """
        return {
            self.name: {
                "type": "float64",
                "description": f"Feature computed by {self.name}",
            }
        }

    def validate_input(self, data: Any) -> bool:
        """Validate input data before computation (issue #573).

        Args:
            data: Input data to validate

        Returns:
            True if data is valid for computation
        """
        if not isinstance(data, pd.DataFrame):
            return False
        return not data.empty


class BaseFeatureComputer(CoreFeatureComputer):
    """Base class for feature computers with common functionality.

    Implements the core FeatureComputer ABC for dependency injection (issue #573).
    """

    def __init__(self, name: str) -> None:
        """Initialize feature computer.

        Args:
            name: Feature computer name
        """
        self.name = name
        self._dependencies: list[FeatureDependency] = []
        self._parameters: dict[str, Any] = {}

    @property
    def dependencies(self) -> list[FeatureDependency]:
        """Get feature dependencies."""
        return self._dependencies.copy()

    @property
    def parameters(self) -> dict[str, Any]:
        """Get feature parameters."""
        return self._parameters.copy()

    def add_dependency(
        self,
        name: str,
        dependency_type: FeatureDependencyType,
        parameters: dict[str, Any] | None = None,
        required: bool = True,
    ) -> None:
        """Add a dependency.

        Args:
            name: Dependency name
            dependency_type: Type of dependency
            parameters: Dependency parameters
            required: Whether dependency is required
        """
        dependency = FeatureDependency(
            name=name,
            dependency_type=dependency_type,
            parameters=parameters or {},
            required=required,
        )
        self._dependencies.append(dependency)

    def set_parameter(self, name: str, value: Any) -> None:
        """Set a parameter.

        Args:
            name: Parameter name
            value: Parameter value
        """
        self._parameters[name] = value

    @abstractmethod
    @cached_feature(ttl_seconds=900)
    def compute(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute the feature.

        Args:
            data: Input data
            entity_col: Entity identifier column
            timestamp_col: Timestamp column
            **kwargs: Additional parameters

        Returns:
            DataFrame with computed features
        """
        pass

    def get_feature_schema(self) -> dict[str, Any]:
        """Get the schema of features produced by this computer (issue #573).

        Returns:
            Dictionary mapping feature names to their types/descriptions
        """
        return {
            self.name: {
                "type": "float64",
                "description": f"Feature computed by {self.name}",
            }
        }

    def validate_input(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
    ) -> None:
        """Validate input data.

        Args:
            data: Input data
            entity_col: Entity identifier column
            timestamp_col: Timestamp column

        Raises:
            ValueError: If validation fails
        """
        required_cols = [entity_col, timestamp_col]
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        if data[entity_col].isna().any():
            raise ValueError(f"Entity column '{entity_col}' contains null values")

        if data[timestamp_col].isna().any():
            raise ValueError(f"Timestamp column '{timestamp_col}' contains null values")


class FrequencyFeatureComputer(BaseFeatureComputer):
    """Computer for frequency-based features."""

    def __init__(self) -> Any:
        super().__init__("frequency_features")

        # Add data dependencies
        self.add_dependency(
            "transaction_data",
            FeatureDependencyType.DATA,
            {"columns": ["entity_id", "timestamp", "amount"]},
        )

    def compute(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute frequency features."""
        self.validate_input(data, entity_col, timestamp_col)

        try:
            from astroml.features.frequency import (
                compute_burstiness,
                compute_daily_transaction_counts,
            )

            # Compute daily transaction counts
            daily_counts = compute_daily_transaction_counts(
                data, entity_col=entity_col, timestamp_col=timestamp_col, **kwargs
            )

            # Compute burstiness
            burstiness = compute_burstiness(
                data, entity_col=entity_col, timestamp_col=timestamp_col, **kwargs
            )

            # Combine results
            result = pd.concat([daily_counts, burstiness], axis=1)
            result.columns = ["daily_transaction_count", "burstiness"]

            return result

        except ImportError as e:
            logger.error(f"Could not import frequency module: {e}")
            raise


class StructuralFeatureComputer(BaseFeatureComputer):
    """Computer for structural graph features."""

    def __init__(self) -> Any:
        super().__init__("structural_features")

        # Add data dependencies
        self.add_dependency(
            "edge_data",
            FeatureDependencyType.DATA,
            {"columns": ["src", "dst", "amount", "timestamp"]},
        )

    def compute(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute structural features."""
        self.validate_input(data, entity_col, timestamp_col)

        try:
            from astroml.features.structural_importance import (
                compute_betweenness_centrality,
                compute_degree_centrality,
                compute_pagerank,
            )

            # Convert data to edge format
            edges = data.to_dict("records")

            # Compute centrality measures
            degree_centrality = compute_degree_centrality(edges, **kwargs)
            betweenness_centrality = compute_betweenness_centrality(edges, **kwargs)
            pagerank = compute_pagerank(edges, **kwargs)

            # Combine results
            result = pd.DataFrame(
                {
                    "degree_centrality": degree_centrality,
                    "betweenness_centrality": betweenness_centrality,
                    "pagerank": pagerank,
                }
            )

            return result

        except ImportError as e:
            logger.error(f"Could not import structural importance module: {e}")
            raise


class NodeFeatureComputer(BaseFeatureComputer):
    """Computer for basic node features."""

    def __init__(self) -> Any:
        super().__init__("node_features")

        # Add data dependencies
        self.add_dependency(
            "edge_data",
            FeatureDependencyType.DATA,
            {"columns": ["src", "dst", "amount", "timestamp"]},
        )

    def compute(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute node features."""
        self.validate_input(data, entity_col, timestamp_col)

        try:
            from astroml.features.node_features import compute_node_features

            # Convert data to edge format
            edges = data.to_dict("records")

            # Compute node features
            result = compute_node_features(edges, **kwargs)

            return result

        except ImportError as e:
            logger.error(f"Could not import node features module: {e}")
            raise


class AssetFeatureComputer(BaseFeatureComputer):
    """Computer for asset-related features."""

    def __init__(self) -> Any:
        super().__init__("asset_features")

        # Add data dependencies
        self.add_dependency(
            "transaction_data",
            FeatureDependencyType.DATA,
            {"columns": ["entity_id", "asset", "amount", "timestamp"]},
        )

    def compute(
        self,
        data: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute asset features."""
        self.validate_input(data, entity_col, timestamp_col)

        try:
            from astroml.features.asset_diversity import compute_asset_diversity

            # Compute asset diversity
            result = compute_asset_diversity(data, **kwargs)

            return result

        except ImportError as e:
            logger.error(f"Could not import asset diversity module: {e}")
            raise


class ComputationEngine:
    """Feature computation engine.

    Orchestrates feature computation with support for parallel processing,
    dependency resolution, and error handling.
    """

    def __init__(self, max_workers: int = 4) -> None:
        """Initialize computation engine.

        Args:
            max_workers: Maximum number of parallel workers
        """
        self.max_workers = max_workers
        self._computers: dict[str, BaseFeatureComputer] = {}
        self._plugin_computers: dict[str, str] = {}
        self._task_queue: list[ComputationTask] = []
        self._running_tasks: dict[str, ComputationTask] = {}
        self._completed_tasks: dict[str, ComputationTask] = {}
        self._last_batch_failures: dict[str, str] = {}
        self._lock = threading.Lock()
        self._register_builtin_computers()
        self._discover_plugin_computers()

    def _register_builtin_computers(self) -> None:
        """Register built-in feature computers."""
        self.register_computer(FrequencyFeatureComputer())
        self.register_computer(StructuralFeatureComputer())
        self.register_computer(NodeFeatureComputer())
        self.register_computer(AssetFeatureComputer())

        logger.info("Registered built-in feature computers")

    def _discover_plugin_computers(self) -> None:
        """Discover and register plugin computers via entry points."""
        try:
            from importlib.metadata import entry_points

            plugins = entry_points(group="astroml.feature_computers")
            for ep in plugins:
                try:
                    plugin_cls = ep.load()
                    self._validate_plugin_computer(plugin_cls)
                    if hasattr(plugin_cls, "compute"):
                        if issubclass(plugin_cls, BaseFeatureComputer):
                            computer = plugin_cls()
                            self.register_computer(computer)
                            self._plugin_computers[computer.name] = ep.module or ep.name
                        else:
                            logger.warning(
                                f"Plugin {ep.name} does not subclass BaseFeatureComputer"
                            )
                    elif callable(plugin_cls):
                        logger.info(
                            f"Plugin {ep.name} is a callable; register via the feature registry"
                        )
                except AstroMLError as e:
                    logger.warning(f"Failed to load plugin '{ep.name}': {e}")
        except ImportError:
            logger.debug("importlib.metadata not available for plugin discovery")
        except AstroMLError as e:
            logger.warning(f"Plugin discovery failed: {e}")

    def _validate_plugin_computer(self, plugin_cls: type) -> None:
        """Validate that a plugin computer has the required interface.

        Args:
            plugin_cls: Plugin class to validate

        Raises:
            TypeError: If validation fails
        """
        if hasattr(plugin_cls, "compute"):
            if not callable(plugin_cls.compute):
                raise TypeError(f"Plugin {plugin_cls.__name__}.compute must be callable")
        if hasattr(plugin_cls, "validate_input"):
            if not callable(plugin_cls.validate_input):
                raise TypeError(f"Plugin {plugin_cls.__name__}.validate_input must be callable")
        if hasattr(plugin_cls, "dependencies"):
            if not hasattr(plugin_cls, "add_dependency"):
                raise TypeError(
                    f"Plugin {plugin_cls.__name__} has dependencies property "
                    f"but missing add_dependency method"
                )

    def register_computer(self, computer: BaseFeatureComputer) -> None:
        """Register a feature computer.

        Args:
            computer: Feature computer to register
        """
        self._computers[computer.name] = computer
        logger.info(f"Registered feature computer: {computer.name}")

    def get_computer(self, name: str) -> BaseFeatureComputer | None:
        """Get a registered computer.

        Args:
            name: Computer name

        Returns:
            Computer if found, None otherwise
        """
        return self._computers.get(name)

    def list_computers(self) -> list[str]:
        """List all registered computers."""
        return list(self._computers.keys())

    def list_plugin_computers(self) -> dict[str, str]:
        """List all plugin-registered computers with their source modules.

        Returns:
            Dict mapping computer name to source module
        """
        return dict(self._plugin_computers)

    def create_task(
        self,
        feature_name: str,
        data: pd.DataFrame,
        computer_name: str,
        entity_col: str = "entity_id",
        timestamp_col: str = "timestamp",
        **kwargs: Any,
    ) -> ComputationTask:
        """Create a computation task.

        Args:
            feature_name: Feature name
            data: Input data
            computer_name: Computer to use
            entity_col: Entity identifier column
            timestamp_col: Timestamp column
            **kwargs: Additional parameters

        Returns:
            Created computation task
        """
        import uuid

        task = ComputationTask(
            task_id=str(uuid.uuid4()),
            feature_name=feature_name,
            data=data,
            parameters={
                "computer_name": computer_name,
                "entity_col": entity_col,
                "timestamp_col": timestamp_col,
                **kwargs,
            },
        )

        # Add computer dependencies
        computer = self.get_computer(computer_name)
        if computer:
            task.dependencies = computer.dependencies

        return task

    def submit_task(self, task: ComputationTask) -> None:
        """Submit a task for computation.

        Args:
            task: Task to submit
        """
        with self._lock:
            self._task_queue.append(task)

        logger.info(f"Submitted task {task.task_id} for feature {task.feature_name}")

    def submit_tasks(self, tasks: list[ComputationTask]) -> None:
        """Submit multiple tasks for computation.

        Args:
            tasks: Tasks to submit
        """
        with self._lock:
            self._task_queue.extend(tasks)

        logger.info(f"Submitted {len(tasks)} tasks for computation")

    def _execute_task(self, task: ComputationTask) -> None:
        """Execute a single task.

        Args:
            task: Task to execute
        """
        try:
            task.status = ComputationStatus.RUNNING
            task.started_at = datetime.utcnow()

            # Get computer
            computer_name = task.parameters.get("computer_name")
            computer = self.get_computer(computer_name)

            if not computer:
                raise ValueError(f"Computer '{computer_name}' not found")

            # Execute computation
            entity_col = task.parameters.get("entity_col", "entity_id")
            timestamp_col = task.parameters.get("timestamp_col", "timestamp")
            computation_kwargs = {
                k: v
                for k, v in task.parameters.items()
                if k not in ["computer_name", "entity_col", "timestamp_col"]
            }

            result = computer.compute(
                task.data, entity_col=entity_col, timestamp_col=timestamp_col, **computation_kwargs
            )

            task.result = result
            task.status = ComputationStatus.COMPLETED

            logger.info(f"Completed task {task.task_id} for feature {task.feature_name}")

        except Exception as e:
            # Deliberately broad (#1172): a computer can raise ValueError,
            # TypeError, ImportError, etc. (see FrequencyFeatureComputer and
            # friends below, and the "Computer not found" case above) — none
            # of those are AstroMLError. Catching only AstroMLError here let
            # one feature's ordinary validation failure escape this
            # per-task boundary and crash the whole batch (run_tasks /
            # compute_features_batch) instead of being recorded against its
            # own feature_name.
            task.error = str(e)
            task.status = ComputationStatus.FAILED
            logger.error(f"Task {task.task_id} for feature '{task.feature_name}' failed: {e}")

        finally:
            task.completed_at = datetime.utcnow()

    def run_tasks(self, parallel: bool = True) -> dict[str, ComputationTask]:
        """Run all submitted tasks.

        Args:
            parallel: Whether to run tasks in parallel

        Returns:
            Dictionary of completed tasks
        """
        with self._lock:
            tasks = self._task_queue.copy()
            self._task_queue.clear()

        if not tasks:
            logger.info("No tasks to run")
            return {}

        logger.info(f"Running {len(tasks)} tasks (parallel={parallel})")

        if parallel and len(tasks) > 1:
            # Run tasks in parallel
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {executor.submit(self._execute_task, task): task for task in tasks}

                for future in concurrent.futures.as_completed(futures):
                    task = futures[future]
                    try:
                        future.result()  # Wait for completion
                        self._completed_tasks[task.task_id] = task
                    except Exception as e:
                        # Defense in depth: _execute_task already catches
                        # Exception and records task.error/status itself, so
                        # this only fires if something escapes that (#1172).
                        task.error = task.error or str(e)
                        task.status = ComputationStatus.FAILED
                        logger.error(
                            f"Task {task.task_id} for feature '{task.feature_name}' "
                            f"execution error: {e}"
                        )
                        self._completed_tasks[task.task_id] = task
        else:
            # Run tasks sequentially
            for task in tasks:
                self._execute_task(task)
                self._completed_tasks[task.task_id] = task

        logger.info(f"Completed {len(self._completed_tasks)} tasks")
        return self._completed_tasks.copy()

    def get_task(self, task_id: str) -> ComputationTask | None:
        """Get a task by ID.

        Args:
            task_id: Task ID

        Returns:
            Task if found, None otherwise
        """
        return self._completed_tasks.get(task_id)

    def get_task_status(self, task_id: str) -> ComputationStatus | None:
        """Get task status.

        Args:
            task_id: Task ID

        Returns:
            Task status if found, None otherwise
        """
        task = self.get_task(task_id)
        return task.status if task else None

    def clear_completed_tasks(self) -> None:
        """Clear completed tasks."""
        with self._lock:
            self._completed_tasks.clear()

        logger.info("Cleared completed tasks")

    @contextmanager
    def computation_context(self) -> Any:
        """Context manager for computation operations."""
        try:
            yield self
        finally:
            self.clear_completed_tasks()

    def compute_feature(
        self,
        feature_name: str,
        data: pd.DataFrame,
        computer_name: str,
        entity_col: str = "entity_id",
        timestamp_col: str = "timestamp",
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Compute a single feature.

        Args:
            feature_name: Feature name
            data: Input data
            computer_name: Computer to use
            entity_col: Entity identifier column
            timestamp_col: Timestamp column
            **kwargs: Additional parameters

        Returns:
            Computed feature values
        """
        task = self.create_task(
            feature_name=feature_name,
            data=data,
            computer_name=computer_name,
            entity_col=entity_col,
            timestamp_col=timestamp_col,
            **kwargs,
        )

        from astroml.observability.metrics import FEATURE_COMPUTE_TIME

        self.submit_task(task)
        # Feature computation time (issue #567).
        with FEATURE_COMPUTE_TIME.labels(feature_name).time():
            completed_tasks = self.run_tasks(parallel=False)

        if task.task_id not in completed_tasks:
            raise RuntimeError(f"Task {task.task_id} not found in completed tasks")

        completed_task = completed_tasks[task.task_id]

        if completed_task.status != ComputationStatus.COMPLETED:
            raise RuntimeError(f"Task failed: {completed_task.error}")

        return completed_task.result

    def compute_features_batch(
        self,
        feature_configs: list[dict[str, Any]],
        data: pd.DataFrame,
        parallel: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Compute multiple features in batch.

        Args:
            feature_configs: List of feature configuration dictionaries
            data: Input data
            parallel: Whether to run in parallel

        Returns:
            Dictionary of feature names to computed values. A feature that
            failed to compute is omitted here; call :meth:`get_batch_failures`
            immediately after this call to see which features failed and why,
            keyed by feature name (#1172).
        """
        tasks = []

        for config in feature_configs:
            task = self.create_task(
                feature_name=config["name"],
                data=data,
                computer_name=config["computer"],
                entity_col=config.get("entity_col", "entity_id"),
                timestamp_col=config.get("timestamp_col", "timestamp"),
                **config.get("parameters", {}),
            )
            tasks.append(task)

        self.submit_tasks(tasks)
        completed_tasks = self.run_tasks(parallel=parallel)

        results = {}
        failures: dict[str, str] = {}
        for task in tasks:
            if task.task_id in completed_tasks:
                completed_task = completed_tasks[task.task_id]
                if completed_task.status == ComputationStatus.COMPLETED:
                    results[task.feature_name] = completed_task.result
                else:
                    error_message = completed_task.error or "unknown error"
                    failures[task.feature_name] = error_message
                    logger.error(
                        f"Feature '{task.feature_name}' computation failed "
                        f"(task {task.task_id}): {error_message}"
                    )
            else:
                failures[task.feature_name] = "task did not complete"
                logger.error(
                    f"Feature '{task.feature_name}' computation did not complete "
                    f"(task {task.task_id})"
                )

        self._last_batch_failures = failures
        if failures:
            logger.error(
                "Batch feature computation failed for %d of %d feature(s): %s",
                len(failures),
                len(tasks),
                ", ".join(sorted(failures)),
            )

        return results

    def get_batch_failures(self) -> dict[str, str]:
        """Return the failures from the most recent `compute_features_batch` call.

        Returns:
            Dict mapping feature name to its error message, for every
            feature that failed or did not complete in the most recent
            `compute_features_batch` call. Empty if that call had no
            failures, or if `compute_features_batch` has not been called
            on this engine instance yet (#1172).
        """
        return dict(self._last_batch_failures)


# Decorator for feature computation functions


def feature_computer(
    name: str,
    dependencies: list[dict[str, Any]] | None = None,
    parameters: dict[str, Any] | None = None,
):
    """Decorator to create feature computers from functions.

    Args:
        name: Feature computer name
        dependencies: List of dependency specifications
        parameters: Default parameters
    """

    def decorator(func: Callable) -> BaseFeatureComputer:
        class DecoratedComputer(BaseFeatureComputer):
            def __init__(self) -> Any:
                super().__init__(name)

                # Add dependencies
                if dependencies:
                    for dep_config in dependencies:
                        self.add_dependency(
                            dep_config["name"],
                            FeatureDependencyType(dep_config["type"]),
                            dep_config.get("parameters", {}),
                            dep_config.get("required", True),
                        )

                # Set parameters
                if parameters:
                    for param_name, param_value in parameters.items():
                        self.set_parameter(param_name, param_value)

            def compute(
                self,
                data: pd.DataFrame,
                entity_col: str,
                timestamp_col: str,
                **kwargs: Any,
            ) -> pd.DataFrame:
                return func(data, entity_col, timestamp_col, **kwargs)

        return DecoratedComputer()

    return decorator


# Convenience functions


def create_computation_engine(max_workers: int = 4) -> ComputationEngine:
    """Create a computation engine instance.

    Args:
        max_workers: Maximum number of parallel workers

    Returns:
        Computation engine instance
    """
    return ComputationEngine(max_workers=max_workers)


def compute_feature(
    feature_name: str,
    data: pd.DataFrame,
    computer_name: str,
    **kwargs: Any,
) -> pd.DataFrame:
    """Compute a single feature using the default engine.

    Args:
        feature_name: Feature name
        data: Input data
        computer_name: Computer to use
        **kwargs: Additional parameters

    Returns:
        Computed feature values
    """
    engine = create_computation_engine()
    return engine.compute_feature(feature_name, data, computer_name, **kwargs)
