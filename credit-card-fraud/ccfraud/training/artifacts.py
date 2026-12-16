"""What a training run logs besides its model: the set's keys, the drift reference and the snapshot tags."""

import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from ccfraud.core import config
from ccfraud.stores import iceberg

SET_KEYS = "training_set_keys.parquet"
REFERENCE = "reference.parquet"


def tag_snapshots(snapshots: dict[str, int], run_id: str) -> None:
    """Tags the Iceberg snapshots the run read, so that snapshot expiry keeps them."""
    for name, snapshot in snapshots.items():
        if snapshot:
            iceberg.load(name).manage_snapshots().create_tag(
                snapshot, f"ccfraud-train-{run_id[:8]}"
            ).commit()


def log_set_keys(frame: pd.DataFrame, label: pd.Series) -> None:
    """Logs each row's transaction id, event time, read time and label, so a check can audit the set."""
    keys = frame[
        ["txn_id", "card_id", "event_time", config.EVENT_COLUMN, "day"]
    ].assign(label=label.to_numpy())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / SET_KEYS
        keys.to_parquet(path)
        mlflow.log_artifact(str(path))


def log_reference(frame: pd.DataFrame, features: list[str], score: np.ndarray) -> None:
    """Logs the reference of the drift reports: the validation blocks' features, out-of-fold scores and labels.

    A day's drift is compared with rows that no model had seen when it scored them, as the day's
    rows are. Scores of the training rows themselves would differ from any day's by overfitting alone.

    Args:
        frame: The validation blocks' rows, with the label.
        features: The features to compare.
        score: The calibrated out-of-fold score of each row.
    """
    reference = frame[features].copy()
    reference["score"] = score
    reference[config.LABEL] = frame[config.LABEL].to_numpy()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / REFERENCE
        reference.to_parquet(path)
        mlflow.log_artifact(str(path))
