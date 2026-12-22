"""Quick start module for AstroML.

Provides a single entry point to wire sample data through the complete
ingestion → graph → train pipeline to produce baseline results.

Usage:
    python -m astroml.quick_start
    # or
    make quickstart
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sqlalchemy.exc import SQLAlchemyError

from .benchmarking.core import BenchmarkConfig, BenchmarkResult
from .db.schema import Account, Asset, Ledger, Operation, Transaction
from .db.session import get_session
from .features.graph.snapshot import Edge
from .features.graph_validation import validate_graph
from .tasks.link_prediction_task import LinkPredictionTask
from .utils.exceptions import AstroMLError
from .training.temporal_split import temporal_graph_split

logger = logging.getLogger(__name__)


class QuickStartConfig:
    """Configuration for quick start demo."""

    # Sample data parameters
    NUM_SAMPLE_LEDGERS = 100
    NUM_ACCOUNTS = 50
    NUM_ASSETS = 5
    TRANSACTIONS_PER_LEDGER = 20

    # Training parameters
    TRAIN_EPOCHS = 10
    BATCH_SIZE = 16
    LEARNING_RATE = 0.01
    RANDOM_SEED = 42

    # Output
    OUTPUT_DIR = Path("./benchmark_results/quickstart")
    STATE_DIR = Path("./.astroml_state_quickstart")


def set_random_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    logger.info(f"Random seeds set to {seed}")


def generate_sample_ledgers(
    session,
    num_ledgers: int = QuickStartConfig.NUM_SAMPLE_LEDGERS,
    num_accounts: int = QuickStartConfig.NUM_ACCOUNTS,
    num_assets: int = QuickStartConfig.NUM_ASSETS,
    txns_per_ledger: int = QuickStartConfig.TRANSACTIONS_PER_LEDGER,
) -> tuple[list[int], list[str]]:
    """Generate synthetic sample ledgers and transactions.

    Returns:
        Tuple of (ledger_sequences, account_ids)
    """
    logger.info(f"Generating {num_ledgers} sample ledgers...")

    # Create sample assets
    asset_codes = [f"ASSET{i}" for i in range(num_assets)]
    assets = []
    for code in asset_codes:
        asset = Asset(
            asset_type="credit_alphanum4",
            asset_code=code,
            asset_issuer="GBRPYHIL2CI3WHZDTOOQFC6EB4RRJC3XNSOLXAUJVLW7IJVUFSZ7ZZXZ",
        )
        session.add(asset)
        assets.append(asset)
    session.commit()

    # Create sample accounts
    account_ids = [f"GACCOUNT{i:06d}" for i in range(num_accounts)]
    accounts = []
    for account_id in account_ids:
        account = Account(
            account_id=account_id,
            balance=1000.0,
            sequence=0,
            flags=0,
            last_modified_ledger=1,
        )
        session.add(account)
        accounts.append(account)
    session.commit()

    # Create sample ledgers and transactions
    ledger_sequences = []
    base_time = datetime.utcnow() - timedelta(days=num_ledgers)

    for ledger_seq in range(1, num_ledgers + 1):
        ledger = Ledger(
            sequence=ledger_seq,
            hash=f"hash_{ledger_seq:08d}",
            prev_hash=f"hash_{ledger_seq-1:08d}" if ledger_seq > 1 else None,
            closed_at=base_time + timedelta(seconds=ledger_seq * 5),
            successful_transaction_count=txns_per_ledger,
            failed_transaction_count=0,
            operation_count=txns_per_ledger,
        )
        session.add(ledger)
        session.flush()
        ledger_sequences.append(ledger_seq)

        # Create transactions for this ledger
        for txn_idx in range(txns_per_ledger):
            src_account = random.choice(account_ids)
            dst_account = random.choice(account_ids)

            # Avoid self-loops
            while dst_account == src_account:
                dst_account = random.choice(account_ids)

            txn = Transaction(
                hash=f"txn_{ledger_seq}_{txn_idx}",
                ledger_sequence=ledger_seq,
                source_account=src_account,
                created_at=ledger.closed_at,
                fee=100,
                operation_count=1,
                successful=True,
                memo=f"sample_txn_{txn_idx}",
            )
            session.add(txn)
            session.flush()

            # Create operation (edge)
            asset = random.choice(assets)
            operation = Operation(
                transaction_hash=txn.hash,
                application_order=1,
                type="payment",
                source_account=src_account,
                destination_account=dst_account,
                amount=random.uniform(1, 100),
                asset_code=asset.asset_code,
                asset_issuer=asset.asset_issuer,
                created_at=ledger.closed_at,
            )
            session.add(operation)

    session.commit()
    logger.info(f"Generated {len(ledger_sequences)} ledgers with {len(account_ids)} accounts")

    return ledger_sequences, account_ids


def build_sample_graph(
    session,
    ledger_sequences: list[int],
    account_ids: list[str],
) -> tuple[list[Edge], dict]:
    """Build a sample transaction graph from generated ledgers.

    Returns:
        Tuple of (edges, node_index)
    """
    logger.info("Building sample transaction graph...")

    # Query all operations
    operations = session.query(Operation).all()

    # Convert to Edge objects
    edges = []
    for op in operations:
        edge = Edge(
            src=op.source_account,
            dst=op.destination_account,
            timestamp=int(op.created_at.timestamp()),
        )
        edges.append(edge)

    # Create node index
    node_index = {account_id: idx for idx, account_id in enumerate(account_ids)}

    logger.info(f"Built graph with {len(edges)} edges and {len(node_index)} nodes")

    # Validate graph
    try:
        # The sample generator can repeat a (source, target) pair; the validator
        # rejects duplicate pairs, so keep the first occurrence of each.
        unique_pairs = list(dict.fromkeys((e.src, e.dst) for e in edges))
        edge_frame = pd.DataFrame(
            {"source": [src for src, _ in unique_pairs], "target": [dst for _, dst in unique_pairs]}
        )
        stats = validate_graph(edge_frame, set(node_index))
        logger.info(f"Graph validation: {stats}")
    except AstroMLError as e:
        logger.warning(f"Graph validation warning: {e}")

    return edges, node_index


def train_baseline_model(
    edges: list[Edge],
    node_index: dict[str, int],
    config: BenchmarkConfig,
) -> BenchmarkResult:
    """Train a LinkPredictor over the temporal windows of *edges*.

    Node features are not part of the sample pipeline, so each node gets a
    seeded random feature vector of width ``FEATURE_DIM``. The result's notes
    say so.
    """
    import resource
    import sys as _sys
    import time as _time

    from .models.link_prediction import LinkPredictor

    feature_dim = 8
    device = torch.device("cpu")
    task = LinkPredictionTask(edges, n_future=10, seed=config.random_seed)
    splits = task.build_splits()
    if not splits:
        raise AstroMLError("No (context, future) windows could be built from the sample edges")

    gen = torch.Generator().manual_seed(config.random_seed)
    node_features = torch.randn(len(node_index), feature_dim, generator=gen, device=device)

    model = LinkPredictor(
        input_dim=feature_dim,
        hidden_dims=list(config.model_params.get("hidden_dims", [16])),
        embedding_dim=int(config.model_params.get("embedding_dim", 16)),
        decoder="dot",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    train_losses: list[float] = []
    started = _time.monotonic()
    for _epoch in range(config.epochs):
        epoch_losses = [
            task.train_step(model, optimizer, split, node_features) for split in splits
        ]
        train_losses.append(sum(epoch_losses) / len(epoch_losses))
    train_time = _time.monotonic() - started

    per_split = [task.evaluate(model, split, node_features) for split in splits]
    metrics = {
        name: sum(m[name] for m in per_split) / len(per_split)
        for name in per_split[0]
    }

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_memory_mb = max_rss / (1024 * 1024) if _sys.platform == "darwin" else max_rss / 1024

    return BenchmarkResult(
        model_name=config.model_name,
        model_params=config.model_params,
        timestamp=_time.time(),
        device=str(device),
        random_seed=config.random_seed,
        total_nodes=len(node_index),
        total_edges=len(edges),
        train_nodes=len(node_index),
        val_nodes=0,
        test_nodes=0,
        train_time=train_time,
        epochs_trained=config.epochs,
        best_epoch=int(min(range(len(train_losses)), key=lambda i: train_losses[i])),
        train_losses=train_losses,
        val_losses=[],
        metrics=metrics,
        peak_memory_mb=peak_memory_mb,
        notes=(
            f"{len(splits)} temporal windows; node features are seeded random "
            f"vectors (dim {feature_dim}); no validation split."
        ),
    )


def save_benchmark_config(
    config: BenchmarkConfig,
    result: BenchmarkResult,
    output_dir: Path,
) -> None:
    """Save benchmark configuration and results for reproducibility.

    Stores:
    - config.json: Full benchmark configuration with seeds
    - result.json: Benchmark results with metadata
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config_dict = asdict(config)
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2, default=str)
    logger.info(f"Saved config to {config_path}")

    # Save result
    result_dict = asdict(result)
    result_path = output_dir / "result.json"
    with open(result_path, "w") as f:
        json.dump(result_dict, f, indent=2, default=str)
    logger.info(f"Saved result to {result_path}")

    # Save metadata
    metadata = {
        "timestamp": datetime.utcnow().isoformat(),
        "config_file": str(config_path),
        "result_file": str(result_path),
        "random_seed": config.random_seed,
        "model_name": config.model_name,
        "epochs": config.epochs,
    }
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {metadata_path}")


def run_quickstart() -> int:
    """Run the complete quick start pipeline.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    from astroml.utils.logging import configure_logging

    configure_logging()

    logger.info("=" * 80)
    logger.info("AstroML Quick Start: Ingestion → Graph → Train Pipeline")
    logger.info("=" * 80)

    session = None
    try:
        # Set random seeds
        set_random_seeds(QuickStartConfig.RANDOM_SEED)

        # Step 1: Generate sample data
        logger.info("\n[Step 1/5] Generating sample ledger data...")
        session = get_session()
        ledger_sequences, account_ids = generate_sample_ledgers(
            session,
            num_ledgers=QuickStartConfig.NUM_SAMPLE_LEDGERS,
            num_accounts=QuickStartConfig.NUM_ACCOUNTS,
            num_assets=QuickStartConfig.NUM_ASSETS,
            txns_per_ledger=QuickStartConfig.TRANSACTIONS_PER_LEDGER,
        )

        # Step 2: Build graph
        logger.info("\n[Step 2/5] Building transaction graph...")
        edges, node_index = build_sample_graph(session, ledger_sequences, account_ids)

        # Step 3: Create benchmark config
        logger.info("\n[Step 3/5] Creating benchmark configuration...")
        config = BenchmarkConfig(
            model_name="LinkPredictor",
            model_params={"hidden_dim": 64, "num_layers": 2},
            epochs=QuickStartConfig.TRAIN_EPOCHS,
            batch_size=QuickStartConfig.BATCH_SIZE,
            learning_rate=QuickStartConfig.LEARNING_RATE,
            random_seed=QuickStartConfig.RANDOM_SEED,
            output_dir=str(QuickStartConfig.OUTPUT_DIR),
        )

        # Step 4: Train model
        logger.info("\n[Step 4/5] Training baseline model...")
        result = train_baseline_model(edges, node_index, config)

        # Step 5: Save results
        logger.info("\n[Step 5/5] Saving benchmark results...")
        save_benchmark_config(config, result, QuickStartConfig.OUTPUT_DIR)

        logger.info("\n" + "=" * 80)
        logger.info("✓ Quick start completed successfully!")
        logger.info(f"Results saved to: {QuickStartConfig.OUTPUT_DIR}")
        logger.info("=" * 80)

        return 0

    except (AstroMLError, SQLAlchemyError) as e:
        logger.error(f"Quick start failed: {e}", exc_info=True)
        return 1
    finally:
        if session is not None:
            session.close()


def _positive_int(value: str) -> int:
    """Parse an argparse integer that must be greater than zero."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def main(argv: list[str] | None = None) -> int:
    """Run the quick-start module with command-line parameters."""
    parser = argparse.ArgumentParser(
        description="AstroML quick start: generate sample data, build a graph, and train",
    )
    parser.add_argument("--num-ledgers", type=_positive_int, default=100)
    parser.add_argument("--num-accounts", type=_positive_int, default=50)
    parser.add_argument("--epochs", type=_positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    QuickStartConfig.NUM_SAMPLE_LEDGERS = args.num_ledgers
    QuickStartConfig.NUM_ACCOUNTS = args.num_accounts
    QuickStartConfig.TRAIN_EPOCHS = args.epochs
    QuickStartConfig.RANDOM_SEED = args.seed
    return run_quickstart()


if __name__ == "__main__":
    sys.exit(main())
