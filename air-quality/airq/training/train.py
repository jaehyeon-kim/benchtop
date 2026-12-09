"""Trains one version of the PM2.5 model and registers it in MLflow.

python -m airq.training.train --version v1   # weather only, becomes the champion
python -m airq.training.train --version v2   # weather and the weekend flag, becomes the challenger
python -m airq.training.train --show v2      # the scores of the latest v2 run, trained in Airflow
"""

import argparse
import logging
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from airq.core import config
from airq.stores import iceberg, model_registry
from airq.training import dataset

logger = logging.getLogger(__name__)

TEST_SHARE = 0.2
ROLE_OF_VERSION = {"v1": "champion", "v2": "challenger"}


@dataclass(frozen=True)
class Trained:
    """The result of one training run."""

    run_id: str
    model_version: int
    role: str
    scores: dict[str, float]


def scores(
    measured: pd.Series, predicted: pd.Series | list[float], prefix: str = ""
) -> dict[str, float]:
    """Returns the mean absolute error, the root mean squared error and R squared of a prediction."""
    return {
        f"{prefix}mae": float(mean_absolute_error(measured, predicted)),
        f"{prefix}rmse": float(root_mean_squared_error(measured, predicted)),
        f"{prefix}r2": float(r2_score(measured, predicted)),
    }


def importance_chart(model: XGBRegressor, columns: tuple[str, ...]) -> plt.Figure:
    """Draws the model's feature importances as a bar chart in the project's chart style."""
    with (
        plt.xkcd(scale=0.5, length=100, randomness=2),
        plt.rc_context({"font.family": "Comic Sans MS"}),
    ):
        figure, axes = plt.subplots(figsize=(6, 3 + 0.3 * len(columns)))
        axes.barh(
            list(columns),
            model.feature_importances_,
            color="#dae8fc",
            edgecolor="#6c8ebf",
            hatch="//",
        )
        axes.set_xlabel("Importance")
        axes.set_title("What the model relies on", fontweight="bold")
        figure.tight_layout()
    return figure


def tag_snapshots(snapshots: dataset.Snapshots, run_id: str) -> None:
    """Tags the Iceberg snapshots the run read, so that snapshot expiry keeps them."""
    for name, snapshot in snapshots.after.items():
        if snapshot is not None:
            iceberg.load(name).manage_snapshots().create_tag(
                snapshot, f"airq-train-{run_id[:8]}"
            ).commit()


def fit_and_score(
    frame: pd.DataFrame, columns: tuple[str, ...]
) -> tuple[XGBRegressor, pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, float]]:
    """Fits the model on the first 80% of the days and scores it on the last 20%, with the baseline.

    The split keeps the days in order, so the model never trains on a day after one it is tested on.

    Returns:
        The model, the training days, the test days, the test predictions and the scores of the
        model and of the baseline (yesterday's PM2.5, prefixed `baseline_`).
    """
    train_set, test_set = train_test_split(frame, test_size=TEST_SHARE, shuffle=False)
    model = XGBRegressor()
    model.fit(train_set[list(columns)], train_set["pm2_5"])
    predicted = model.predict(test_set[list(columns)])
    result = {
        **scores(test_set["pm2_5"], predicted),
        **scores(test_set["pm2_5"], test_set["pm2_5_lag1"], prefix="baseline_"),
    }
    return model, train_set, test_set, predicted, result


def train(version: str) -> Trained:
    """Trains a version, logs it to MLflow and gives it its alias.

    Args:
        version: `v1` (weather) or `v2` (weather and the weekend flag).

    Returns:
        The run id, the registered model version number, its alias and its test scores.

    Raises:
        KeyError: When `version` is not a known feature set.
    """
    views, columns = dataset.FEATURE_SETS[version]
    frame, snapshots = dataset.training_frame(version)
    model, train_set, test_set, predicted, result = fit_and_score(frame, columns)
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name=f"xgboost-{version}") as run:
        mlflow.log_params(
            {
                "version": version,
                "feature_set": ",".join(views),
                "features": ",".join(columns),
                "train_days": len(train_set),
                "test_days": len(test_set),
                "test_first_day": str(test_set["day"].min().date()),
                "snapshots_before": snapshots.before,
                "snapshots_after": snapshots.after,
            }
        )
        mlflow.log_metrics(result)
        mlflow.log_figure(importance_chart(model, columns), "feature_importance.png")
        info = mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(test_set[list(columns)], predicted),
            registered_model_name=config.MODEL_NAME,
        )
        tag_snapshots(snapshots, run.info.run_id)
    if not snapshots.stable:
        logger.warning(
            "A table changed while the features were read, so the snapshot ids are approximate"
        )
    number = int(info.registered_model_version)
    client = model_registry.client()
    client.set_model_version_tag(
        config.MODEL_NAME, str(number), model_registry.FEATURE_SET_TAG, ",".join(views)
    )
    role = ROLE_OF_VERSION[version]
    model_registry.set_alias(role, number)
    return Trained(run.info.run_id, number, role, result)


def logged_scores(version: str) -> dict[str, float]:
    """Returns the test scores of the latest training run of a version, as MLflow logged them.

    Raises:
        LookupError: When the version has not been trained.
    """
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    runs = mlflow.search_runs(
        experiment_names=[config.EXPERIMENT],
        filter_string=f"attributes.run_name = 'xgboost-{version}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise LookupError(f"version {version} has not been trained")
    row = runs.iloc[0]
    names = ["mae", "rmse", "r2", "baseline_mae", "baseline_rmse", "baseline_r2"]
    return {name: float(row[f"metrics.{name}"]) for name in names}


def print_scores(values: dict[str, float]) -> None:
    for name, value in values.items():
        print(f"{name:14s}{value:8.3f}")


def main() -> None:
    """Parses the command line, then trains a version and prints its scores, or shows them."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--version", choices=sorted(ROLE_OF_VERSION), help="train this version"
    )
    action.add_argument(
        "--show",
        choices=sorted(ROLE_OF_VERSION),
        help="print the scores of its latest run",
    )
    args = parser.parse_args()
    if args.show:
        print_scores(logged_scores(args.show))
        return
    trained = train(args.version)
    print(f"model version {trained.model_version} is the {trained.role}")
    print_scores(trained.scores)


if __name__ == "__main__":
    main()
