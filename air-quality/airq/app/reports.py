"""Queries over the Iceberg tables and MLflow that the monitoring tab and the assistant share."""

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from airq.stores import iceberg, model_registry


def measured() -> pd.DataFrame:
    """Returns the mean PM2.5 of each measured day, as `day` and `pm2_5`."""
    frame = iceberg.read("daily_air_quality", columns=("day", "pm2_5"))
    return frame.sort_values("day").reset_index(drop=True)


def latest_as_of() -> date:
    """Returns the latest measured day, which is the newest as-of date a forecast can have."""
    return measured()["day"].max().date()


def scored() -> pd.DataFrame:
    """Returns every stored prediction whose day has been measured, with its error.

    The columns are `as_of`, `day`, `lead_days`, `model_version`, `predicted`, `measured` and
    `error` (the absolute error). A hindcast is this table: yesterday's forecasts scored against
    the measurements that arrive afterwards. Only the versions that hold a role (`champion` or
    `challenger`) are scored, and only on the forecasts that every one of them with stored
    forecasts made, so they are scored on the same days. A served version with no forecasts yet,
    as right after a retraining, is left out until it has some, so the other version can still be
    scored. A version that was retired after a retraining still has old rows in the table, and it
    takes no part.
    """
    predictions = iceberg.read("predictions").rename(
        columns={"pm2_5_predicted": "predicted"}
    )
    frame = predictions.merge(
        measured().rename(columns={"pm2_5": "measured"}), on="day"
    )
    frame["error"] = (frame["predicted"] - frame["measured"]).abs()
    served = set(model_registry.versions().values())
    if served:
        frame = frame[frame["model_version"].isin(served)]
    versions = frame["model_version"].nunique()
    made_by = frame.groupby(["as_of", "day"])["model_version"].transform("nunique")
    frame = frame[made_by == versions]
    columns = [
        "as_of",
        "day",
        "lead_days",
        "model_version",
        "predicted",
        "measured",
        "error",
    ]
    return (
        frame[columns]
        .sort_values(["day", "lead_days", "model_version"])
        .reset_index(drop=True)
    )


def error_by_version() -> pd.DataFrame:
    """Returns the scored predictions, counted and averaged for each model version."""
    frame = scored()
    frame["squared"] = frame["error"] ** 2
    grouped = frame.groupby("model_version").agg(
        predictions=("error", "size"), mae=("error", "mean"), mse=("squared", "mean")
    )
    grouped["rmse"] = grouped["mse"] ** 0.5
    return grouped.drop(columns="mse").reset_index()


def error_by_lead() -> pd.DataFrame:
    """Returns the mean absolute error for each model version and each number of days ahead."""
    frame = scored()
    return frame.groupby(["model_version", "lead_days"], as_index=False).agg(
        mae=("error", "mean")
    )


def daily_error(lead_days: int = 1) -> pd.DataFrame:
    """Returns the mean absolute error of each day's forecast at one lead, for each model version."""
    frame = scored()
    frame = frame[frame["lead_days"] == lead_days]
    return frame.groupby(["day", "model_version"], as_index=False).agg(
        mae=("error", "mean")
    )


@dataclass(frozen=True)
class Forecast:
    """The champion's forecast for one day, with the as-of date it was made on."""

    day: date
    value: float
    as_of: date
    lead_days: int
    model_version: int


def champion_forecast(day: date, today: date) -> Forecast | None:
    """Returns the champion's forecast for a day as known on `today`, or None when there is none.

    The forecast is the newest one made on or before the day before `today`, because a forecast
    made later is not known yet.
    """
    champion = model_registry.versions().get("champion")
    if champion is None:
        return None
    frame = iceberg.read("predictions")
    frame = frame[
        (frame["model_version"] == champion)
        & (frame["day"] == pd.Timestamp(day))
        & (frame["as_of"] <= pd.Timestamp(today - timedelta(days=1)))
    ]
    if frame.empty:
        return None
    row = frame.sort_values("as_of").iloc[-1]
    return Forecast(
        day,
        float(row["pm2_5_predicted"]),
        row["as_of"].date(),
        int(row["lead_days"]),
        int(champion),
    )


def observed(day: date, today: date) -> float | None:
    """Returns the measured mean PM2.5 of a day that ended before `today`, or None."""
    if day >= today:
        return None
    frame = measured()
    found = frame[frame["day"] == pd.Timestamp(day)]
    return float(found["pm2_5"].iloc[0]) if not found.empty else None


def model_error(today: date, last_days: int = 30) -> dict[str, tuple[int, float]]:
    """Returns the mean absolute error of each role's forecasts one day ahead over the last days before `today`.

    The result maps `champion` and `challenger` to their model version and error. A role with no
    scored forecast in the window is left out.
    """
    roles = model_registry.versions()
    frame = scored()
    window = frame[
        (frame["lead_days"] == 1)
        & (frame["day"] < pd.Timestamp(today))
        & (frame["day"] >= pd.Timestamp(today - timedelta(days=last_days)))
    ]
    result = {}
    for role, version in roles.items():
        errors = window[window["model_version"] == version]["error"]
        if not errors.empty:
            result[role] = (version, float(errors.mean()))
    return result


def forecast_and_measured(
    model_version: int, lead_days: int = 1, last_days: int = 30
) -> pd.DataFrame:
    """Returns the forecast and the measured value for each of the last days, for one version and lead."""
    frame = scored()
    frame = frame[
        (frame["model_version"] == model_version) & (frame["lead_days"] == lead_days)
    ]
    return (
        frame.sort_values("day")
        .tail(last_days)[["day", "predicted", "measured"]]
        .reset_index(drop=True)
    )
