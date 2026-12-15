"""Chooses the features of v2: which extra input lowers the error enough to keep.

    python -m airq.training.sweep

Part one adds one input at a time to the weather features and scores each set on the same test
days. It keeps adding while an input lowers the MAE by at least 5%. Part two scores each lead
with the lag that is actually known there: at the time of the forecast the newest measured day is
the as-of date, so the forecast for N days ahead can use the value from N days before its day.
"""

import argparse
import warnings
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from airq.core import config
from airq.stores import iceberg
from airq.training import dataset

_MIN_GAIN = 0.05  # An input stays when it lowers the MAE by at least this share.
_MAX_LAG = 3


@dataclass(frozen=True)
class _Step:
    """The score of one feature set."""

    name: str
    features: tuple[str, ...]
    mae: float
    kept: bool


def mae_on_test_days(frame: pd.DataFrame, columns: list[str]) -> float:
    """Trains on the first 80% of the days and returns the MAE on the last 20%.

    Args:
        frame: The training frame, one row for each day.
        columns: The input columns to train on.

    Returns:
        The mean absolute error on the test days.
    """
    train_set, test_set = train_test_split(
        frame, test_size=config.TEST_SHARE, shuffle=False
    )
    model = XGBRegressor().fit(train_set[columns], train_set["pm2_5"])
    return float(
        mean_absolute_error(test_set["pm2_5"], model.predict(test_set[columns]))
    )


def _with_lags(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds the PM2.5 of 1 to `_MAX_LAG` days before each day and drops the days that lack one."""
    frame = frame.sort_values("day").reset_index(drop=True)
    for lag in range(1, _MAX_LAG + 1):
        frame[f"pm2_5_lag{lag}"] = frame["pm2_5"].shift(lag)
    return frame.dropna().reset_index(drop=True)


def add_inputs(frame: pd.DataFrame) -> list[_Step]:
    """Part one: weather, then the weekend flag, then each lag, kept while each gains `_MIN_GAIN`.

    Args:
        frame: The training frame with the lags, from `_with_lags`.

    Returns:
        One step for the weather and one for each input tried, with its MAE and whether it is kept.
    """
    candidates = ["is_weekend", *[f"pm2_5_lag{lag}" for lag in range(1, _MAX_LAG + 1)]]
    columns = list(dataset.WEATHER)
    best = mae_on_test_days(frame, columns)
    steps = [_Step("weather", tuple(columns), best, True)]
    stopped = False
    for name in candidates:
        mae = mae_on_test_days(frame, [*columns, name])
        # Inputs are kept while each gains, so the first one that does not stops the chain. The
        # rest are still scored to show what they would add, and none of them is kept.
        kept = not stopped and mae <= best * (1 - _MIN_GAIN)
        steps.append(_Step(f"+ {name}", (*columns, name), mae, kept))
        if kept:
            columns.append(name)
            best = mae
        else:
            stopped = True
    return steps


def _lag_by_lead(labels: pd.DataFrame) -> pd.DataFrame:
    """Part two: for each lead, the MAE with and without the lag that is known at that lead."""
    rows = []
    measured = labels.set_index("day")["pm2_5"]
    for lead in config.FORECAST_LEADS:
        weather = dataset.read_features(
            dataset.entity_frame(labels["day"], lead), ("weather_v1",)
        )
        weather["day"] = dataset.naive_utc(weather["event_timestamp"])
        frame = weather.merge(labels[["day", "pm2_5"]], on="day").sort_values("day")
        frame["is_weekend"] = (frame["day"].dt.dayofweek >= 5).astype(int)
        with warnings.catch_warnings():
            # pandas 2.3 subtracts a Timedelta through a NumPy call that NumPy 2.5 warns about.
            warnings.simplefilter("ignore", DeprecationWarning)
            known_day = frame["day"] - pd.Timedelta(days=int(lead))
        frame["known_lag"] = known_day.map(measured.to_dict())
        frame = frame.dropna().reset_index(drop=True)
        base = [*dataset.WEATHER, "is_weekend"]
        rows.append(
            {
                "lead_days": lead,
                "without_lag": mae_on_test_days(frame, base),
                "with_lag": mae_on_test_days(frame, [*base, "known_lag"]),
            }
        )
    return pd.DataFrame(rows)


def _chart(steps: list[_Step], by_lead: pd.DataFrame) -> plt.Figure:
    """Draws both parts in the project's chart style."""
    with (
        plt.xkcd(scale=0.5, length=100, randomness=2),
        plt.rc_context({"font.family": "Comic Sans MS"}),
    ):
        figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
        left.barh(
            [step.name for step in steps][::-1],
            [step.mae for step in steps][::-1],
            color="#dae8fc",
            edgecolor="#6c8ebf",
            hatch="//",
        )
        left.set_xlabel("Test MAE")
        left.set_title("Adding inputs", fontweight="bold")
        right.plot(
            by_lead["lead_days"],
            by_lead["without_lag"],
            color="#6c8ebf",
            label="without the lag",
        )
        right.plot(
            by_lead["lead_days"],
            by_lead["with_lag"],
            color="#d79b00",
            label="with the lag known there",
        )
        right.set_xlabel("Days ahead")
        right.set_ylabel("Test MAE")
        right.set_title("Does a lag help at each lead?", fontweight="bold")
        right.legend()
        figure.tight_layout()
    return figure


def main() -> None:
    """Runs both parts, logs them to MLflow and prints the two tables."""
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    frame = dataset.training_frame("v2").frame
    steps = add_inputs(_with_lags(frame))
    by_lead = _lag_by_lead(
        iceberg.read("daily_air_quality", columns=("day", "pm2_5"))
        .sort_values("day")
        .reset_index(drop=True)
    )
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name="feature-sweep"):
        for index, step in enumerate(steps):
            mlflow.log_metric("mae", step.mae, step=index)
        mlflow.log_table(by_lead, "lag_by_lead.json")
        mlflow.log_figure(_chart(steps, by_lead), "feature_sweep.png")
    print(
        pd.DataFrame(
            [
                {"inputs": step.name, "mae": round(step.mae, 3), "kept": step.kept}
                for step in steps
            ]
        ).to_string(index=False)
    )
    print()
    print(by_lead.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
