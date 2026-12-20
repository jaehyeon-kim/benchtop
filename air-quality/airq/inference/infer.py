"""Forecasts the next seven days of PM2.5 as of a date, with the champion and the challenger.

python -m airq.inference.infer                    # as of the newest measured day
python -m airq.inference.infer --as-of YYYY-MM-DD        # as of an earlier measured day
python -m airq.inference.infer --days 60          # a backtest: the last 60 as-of dates
python -m airq.inference.infer --hindcast         # score stored predictions against measurements
"""

import argparse
import warnings
from datetime import date, timedelta

import mlflow.xgboost
import pandas as pd
import pyarrow as pa
from pyiceberg.expressions import In

from airq.app import reports
from airq.core import config
from airq.core.days import midnight
from airq.stores import iceberg, model_registry
from airq.training import dataset


def forecast(as_of: date, served: model_registry.Served, model) -> pd.DataFrame:
    """Predicts the seven days after `as_of` with one model, from the forecast issued on `as_of`.

    Inference reads lead N for day as_of + N, which is the forecast issued on `as_of`. Training
    read lead 1 for each day, so lead 1 here is exactly what the model was trained on.

    Args:
        as_of: The date the forecast is issued on.
        served: The model version to predict with, with the features it reads.
        model: The loaded model, which predicts from the feature columns.

    Returns:
        One row for each lead with the day and the prediction.

    Raises:
        LookupError: When a feature is missing, which happens for an as-of date after the last day
            that has measured data. The model is never asked to predict from missing values.
    """
    leads = list(config.FORECAST_LEADS)
    days = pd.Series([midnight(as_of + timedelta(days=lead)) for lead in leads])
    entities = dataset.entity_frame(days, 0).assign(lead_days=leads)
    features = dataset.read_features(entities, served.features)
    columns = dataset.columns_for(served.features)
    features = features.sort_values("lead_days").reset_index(drop=True)
    missing = features[columns].isna().any(axis=1)
    if missing.any():
        raise LookupError(
            f"No weather forecast was issued on {as_of} for {int(missing.sum())} of the "
            f"{len(leads)} days: the newest as-of date with features is "
            f"{reports.latest_as_of()}"
        )
    predicted = model.predict(features[columns])
    return pd.DataFrame(
        {
            "station_id": config.STATION_ID,
            "as_of": midnight(as_of).replace(tzinfo=None),
            "day": dataset.naive_utc(features["event_timestamp"]),
            "lead_days": features["lead_days"],
            "model_version": served.version,
            "pm2_5_predicted": [round(float(value), 2) for value in predicted],
        }
    )


def write(frame: pd.DataFrame) -> None:
    """Replaces the stored predictions of every as-of date in the frame with the frame's rows.

    Args:
        frame: The predictions, with the columns of the `predictions` table.
    """
    table = iceberg.ensure("predictions")
    schema = iceberg.TABLES["predictions"].schema
    as_of = sorted({stamp.to_pydatetime() for stamp in frame["as_of"]})
    rows = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    with warnings.catch_warnings():
        # The first run of an as-of date has nothing to replace, which PyIceberg warns about.
        warnings.filterwarnings(
            "ignore", message="Delete operation did not match any records"
        )
        table.overwrite(rows, overwrite_filter=In("as_of", as_of))


def run(
    as_of: date | None = None, days: int = 1, also: list[date] | None = None
) -> pd.DataFrame:
    """Forecasts for `days` consecutive as-of dates ending at `as_of`, and stores the predictions.

    Args:
        as_of: The last as-of date, the newest measured day by default (`reports.latest_as_of`).
        days: How many as-of dates to forecast, counting back from `as_of`.
        also: More as-of dates to forecast, such as the dates the evaluation dataset holds.

    Returns:
        The predictions that were stored.

    Raises:
        LookupError: When no model has a role yet.
    """
    last = as_of or reports.latest_as_of()
    served = model_registry.served()
    if not served:
        raise LookupError("No model has a role yet: train v1 first")
    models = {
        item.version: mlflow.xgboost.load_model(
            f"models:/{config.MODEL_NAME}/{item.version}"
        )
        for item in served
    }
    dates = sorted(
        {last - timedelta(days=offset) for offset in range(days)} | set(also or [])
    )
    frames = []
    for day in dates:
        for item in served:
            frames.append(forecast(day, item, models[item.version]))
    frame = pd.concat(frames, ignore_index=True)
    write(frame)
    return frame


def main() -> None:
    """Parses the command line and forecasts, or scores stored predictions."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        help="the last as-of date, YYYY-MM-DD (default the newest measured day)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="how many as-of dates to forecast (default 1)",
    )
    parser.add_argument(
        "--hindcast",
        action="store_true",
        help="score the stored predictions instead of forecasting",
    )
    args = parser.parse_args()
    if args.hindcast:
        print(reports.error_by_version().round(3).to_string(index=False))
        return
    frame = run(args.as_of, args.days)
    versions = sorted(int(version) for version in frame["model_version"].unique())
    print(
        f"{len(frame)} predictions for {frame['as_of'].nunique()} as-of date(s), model versions {versions}"
    )


if __name__ == "__main__":
    main()
