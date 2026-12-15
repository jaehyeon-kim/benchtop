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

_logger = logging.getLogger(__name__)

_ROLE_OF_VERSION = {"v1": "champion", "v2": "challenger"}


@dataclass(frozen=True)
class _Trained:
    """The result of one training run."""

    run_id: str
    model_version: int
    role: str
    scores: dict[str, float]


@dataclass(frozen=True)
class _Fit:
    """A fitted model with the days it was fitted and tested on, its predictions and its scores."""

    model: XGBRegressor
    train_set: pd.DataFrame
    test_set: pd.DataFrame
    predicted: np.ndarray
    scores: dict[str, float]


def _scores(
    measured: pd.Series, predicted: pd.Series | list[float], prefix: str = ""
) -> dict[str, float]:
    """Returns the mean absolute error, the root mean squared error and R squared of a prediction."""
    return {
        f"{prefix}mae": float(mean_absolute_error(measured, predicted)),
        f"{prefix}rmse": float(root_mean_squared_error(measured, predicted)),
        f"{prefix}r2": float(r2_score(measured, predicted)),
    }


def _importance_chart(model: XGBRegressor, columns: tuple[str, ...]) -> plt.Figure:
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


def _tag_snapshots(snapshots: dataset.Snapshots, run_id: str) -> None:
    """Tags the Iceberg snapshots the run read, so that snapshot expiry keeps them."""
    for name, snapshot in snapshots.after.items():
        if snapshot is not None:
            iceberg.load(name).manage_snapshots().create_tag(
                snapshot, f"airq-train-{run_id[:8]}"
            ).commit()


def fit_and_score(frame: pd.DataFrame, columns: tuple[str, ...]) -> _Fit:
    """Fits the model on the first 80% of the days and scores it on the last 20%, with the baseline.

    The split keeps the days in order, so the model never trains on a day after one it is tested on.

    Args:
        frame: The training frame, one row for each day.
        columns: The model's input columns.

    Returns:
        The model, the training days, the test days, the test predictions and the scores of the
        model and of the baseline (yesterday's PM2.5, prefixed `baseline_`).
    """
    train_set, test_set = train_test_split(
        frame, test_size=config.TEST_SHARE, shuffle=False
    )
    model = XGBRegressor()
    model.fit(train_set[list(columns)], train_set["pm2_5"])
    predicted = model.predict(test_set[list(columns)])
    result = {
        **_scores(test_set["pm2_5"], predicted),
        **_scores(test_set["pm2_5"], test_set["pm2_5_lag1"], prefix="baseline_"),
    }
    return _Fit(model, train_set, test_set, predicted, result)


def _log_run(
    version: str,
    feature_set: dataset.FeatureSet,
    snapshots: dataset.Snapshots,
    fit: _Fit,
):
    """Logs the parameters, scores, importance chart and model of one training run, in the active run.

    Returns:
        The MLflow model info, which holds the registered model version.
    """
    columns = feature_set.columns
    mlflow.log_params(
        {
            "version": version,
            "feature_set": ",".join(feature_set.views),
            "features": ",".join(columns),
            "train_days": len(fit.train_set),
            "test_days": len(fit.test_set),
            "test_first_day": str(fit.test_set["day"].min().date()),
            "snapshots_before": snapshots.before,
            "snapshots_after": snapshots.after,
        }
    )
    mlflow.log_metrics(fit.scores)
    mlflow.log_figure(_importance_chart(fit.model, columns), "feature_importance.png")
    return mlflow.xgboost.log_model(
        fit.model,
        name="model",
        signature=infer_signature(fit.test_set[list(columns)], fit.predicted),
        registered_model_name=config.MODEL_NAME,
    )


def train(version: str) -> _Trained:
    """Trains a version, logs it to MLflow and gives it its alias.

    Args:
        version: `v1` (weather) or `v2` (weather and the weekend flag).

    Returns:
        The run id, the registered model version number, its alias and its test scores.

    Raises:
        KeyError: When `version` is not a known feature set.
    """
    feature_set = dataset.FEATURE_SETS[version]
    data = dataset.training_frame(version)
    fit = fit_and_score(data.frame, feature_set.columns)
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name=f"xgboost-{version}") as run:
        info = _log_run(version, feature_set, data.snapshots, fit)
        _tag_snapshots(data.snapshots, run.info.run_id)
    if not data.snapshots.stable:
        _logger.warning(
            "A table changed while the features were read, so the snapshot ids are approximate"
        )
    number = int(info.registered_model_version)
    client = model_registry.client()
    client.set_model_version_tag(
        config.MODEL_NAME,
        str(number),
        config.FEATURE_SET_TAG,
        ",".join(feature_set.views),
    )
    role = _ROLE_OF_VERSION[version]
    model_registry.set_alias(role, number)
    return _Trained(run.info.run_id, number, role, fit.scores)


def _logged_scores(version: str) -> dict[str, float]:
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


def _print_scores(values: dict[str, float]) -> None:
    """Prints each score on its own line."""
    for name, value in values.items():
        print(f"{name:14s}{value:8.3f}")


def main() -> None:
    """Parses the command line, then trains a version and prints its scores, or shows them."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--version", choices=sorted(_ROLE_OF_VERSION), help="train this version"
    )
    action.add_argument(
        "--show",
        choices=sorted(_ROLE_OF_VERSION),
        help="print the scores of its latest run",
    )
    args = parser.parse_args()
    if args.show:
        _print_scores(_logged_scores(args.show))
        return
    trained = train(args.version)
    print(f"model version {trained.model_version} is the {trained.role}")
    _print_scores(trained.scores)


if __name__ == "__main__":
    main()
