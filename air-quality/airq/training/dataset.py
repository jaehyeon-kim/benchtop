"""The training frame: measured PM2.5 joined with the forecast features Feast serves.

Both training and the sweep read through this module, so they see the same rows. Training reads
the forecast issued one day before each day (lead 1), because that is what inference has for
tomorrow.
"""

from dataclasses import dataclass

import pandas as pd

from airq.core import config
from airq.stores import feature_store, iceberg

WEATHER = ("temperature_2m_mean", "wind_speed_10m_mean", "wet_hours")
FEATURE_SETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # The Feast views a model reads, and the model's input columns.
    "v1": (("weather_v1",), WEATHER),
    "v2": (("weather_v1", "calendar_v2"), (*WEATHER, "is_weekend")),
}
VIEW_FEATURES = {
    "weather_v1": ["temperature_2m_mean", "wind_speed_10m_mean", "wet_hours"],
    "calendar_v2": ["is_weekend"],
}
TRAIN_LEAD = 1


@dataclass(frozen=True)
class Snapshots:
    """The ids of the Iceberg snapshots that a read saw, by table."""

    before: dict[str, int | None]
    after: dict[str, int | None]

    @property
    def stable(self) -> bool:
        """Returns whether no table changed while Feast read it."""
        return self.before == self.after


def columns_for(views: tuple[str, ...]) -> list[str]:
    """Returns the model input columns that the views provide, in the order the model was trained on."""
    return [name for view in views for name in VIEW_FEATURES[view]]


def feature_refs(views: tuple[str, ...]) -> list[str]:
    """Returns the Feast feature references of the views, such as `weather_v1:wet_hours`."""
    return [f"{view}:{name}" for view in views for name in VIEW_FEATURES[view]]


def entity_frame(days: pd.Series, lead_days: int) -> pd.DataFrame:
    """Returns the Feast entity rows that ask for a lead on each day.

    `event_timestamp` is the day itself, which is the timestamp of the forecast row, and `day`
    feeds the calendar view, which works the weekend flag out from it.
    """
    stamp = pd.to_datetime(days, utc=True)
    return pd.DataFrame(
        {
            "station_id": config.STATION_ID,
            "lead_days": lead_days,
            "event_timestamp": stamp,
            "day": stamp,
        }
    )


def read_features(entities: pd.DataFrame, views: tuple[str, ...]) -> pd.DataFrame:
    """Reads the features of the views for the entity rows, joined as of each row's timestamp."""
    store = feature_store.get_store()
    return store.get_historical_features(
        entity_df=entities, features=feature_refs(views)
    ).to_df()


def training_frame(feature_set: str) -> tuple[pd.DataFrame, Snapshots]:
    """Returns one row for each measured day with its features, label and baseline, and the snapshots read.

    Feast 0.68.0's Iceberg source takes no snapshot, so the snapshot ids are read before and after
    the read. When they match, nothing was written in between and they describe the rows used.
    """
    views, _ = FEATURE_SETS[feature_set]
    tables = ("daily_air_quality", "daily_weather")
    before = {name: iceberg.snapshot_id(name) for name in tables}
    labels = iceberg.read("daily_air_quality", snapshot_id=before["daily_air_quality"])
    labels = labels.sort_values("day").reset_index(drop=True)
    entities = entity_frame(labels["day"], TRAIN_LEAD)
    features = read_features(entities, views)
    after = {name: iceberg.snapshot_id(name) for name in tables}
    # Iceberg stores `day` without a time zone and Feast returns it with one.
    features["day"] = (
        features["event_timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    )
    measured = labels[["day", "pm2_5", "pm2_5_lag1"]]
    frame = features.drop(columns=["event_timestamp"]).merge(measured, on="day")
    return frame.sort_values("day").dropna().reset_index(drop=True), Snapshots(
        before, after
    )
