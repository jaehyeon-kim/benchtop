"""The training frame: measured PM2.5 joined with the forecast features Feast serves.

Both training and the sweep read through this module, so they see the same rows. Training reads
the forecast issued one day before each day (lead 1), because that is what inference has for
tomorrow.
"""

from dataclasses import dataclass
from typing import NamedTuple

import pandas as pd

from airq.core import config
from airq.stores import feature_store, iceberg

WEATHER = ("temperature_2m_mean", "wind_speed_10m_mean", "wet_hours")


class FeatureSet(NamedTuple):
    """The Feast views a model reads, and the model's input columns."""

    views: tuple[str, ...]
    columns: tuple[str, ...]


FEATURE_SETS: dict[str, FeatureSet] = {
    "v1": FeatureSet(("weather_v1",), WEATHER),
    "v2": FeatureSet(("weather_v1", "calendar_v2"), (*WEATHER, "is_weekend")),
}
_VIEW_FEATURES = {
    "weather_v1": ["temperature_2m_mean", "wind_speed_10m_mean", "wet_hours"],
    "calendar_v2": ["is_weekend"],
}
_TRAIN_LEAD = 1


@dataclass(frozen=True)
class Snapshots:
    """The ids of the Iceberg snapshots that a read saw, by table."""

    before: dict[str, int | None]
    after: dict[str, int | None]

    @property
    def stable(self) -> bool:
        """Returns whether no table changed while Feast read it.

        Returns:
            True when the snapshot ids before and after the read are the same.
        """
        return self.before == self.after


@dataclass(frozen=True)
class _TrainingData:
    """The training frame and the snapshots of the tables it was read from."""

    frame: pd.DataFrame
    snapshots: Snapshots


def columns_for(views: tuple[str, ...]) -> list[str]:
    """Returns the model input columns that the views provide, in the order the model was trained on.

    Args:
        views: The Feast views a model reads.

    Returns:
        The column names.
    """
    columns = []
    for view in views:
        columns.extend(_VIEW_FEATURES[view])
    return columns


def _feature_refs(views: tuple[str, ...]) -> list[str]:
    """Returns the Feast feature references of the views, such as `weather_v1:wet_hours`."""
    refs: list[str] = []
    for view in views:
        refs.extend(f"{view}:{name}" for name in _VIEW_FEATURES[view])
    return refs


def entity_frame(days: pd.Series, lead_days: int) -> pd.DataFrame:
    """Returns the Feast entity rows that ask for a lead on each day.

    `event_timestamp` is the day itself, which is the timestamp of the forecast row, and `day`
    feeds the calendar view, which works the weekend flag out from it.

    Args:
        days: The days to ask for.
        lead_days: The lead of the forecast to read.

    Returns:
        One row for each day, with `station_id`, `lead_days`, `event_timestamp` and `day`.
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


def naive_utc(stamps: pd.Series) -> pd.Series:
    """Returns UTC timestamps without a time zone, the form Iceberg stores `day` in.

    Args:
        stamps: Timestamps with a time zone, such as Feast's `event_timestamp`.

    Returns:
        The same instants in UTC, without a time zone.
    """
    return stamps.dt.tz_convert("UTC").dt.tz_localize(None)


def read_features(entities: pd.DataFrame, views: tuple[str, ...]) -> pd.DataFrame:
    """Reads the features of the views for the entity rows, joined as of each row's timestamp.

    Args:
        entities: The entity rows, from `entity_frame`.
        views: The Feast views to read.

    Returns:
        The entity rows with the features of the views.
    """
    store = feature_store.get_store()
    return store.get_historical_features(
        entity_df=entities, features=_feature_refs(views)
    ).to_df()


def training_frame(feature_set: str) -> _TrainingData:
    """Returns one row for each measured day with its features, label and baseline, and the snapshots read.

    Feast 0.68.0's Iceberg source takes no snapshot, so the snapshot ids are read before and after
    the read. When they match, nothing was written in between and they describe the rows used.

    Args:
        feature_set: `v1` or `v2`.

    Returns:
        The frame, oldest day first, and the snapshots of the tables it was read from.

    Raises:
        KeyError: When `feature_set` is not a known feature set.
    """
    views = FEATURE_SETS[feature_set].views
    tables = ("daily_air_quality", "daily_weather")
    before = {name: iceberg.snapshot_id(name) for name in tables}
    labels = iceberg.read("daily_air_quality", snapshot_id=before["daily_air_quality"])
    labels = labels.sort_values("day").reset_index(drop=True)
    entities = entity_frame(labels["day"], _TRAIN_LEAD)
    features = read_features(entities, views)
    after = {name: iceberg.snapshot_id(name) for name in tables}
    # Iceberg stores `day` without a time zone and Feast returns it with one.
    features["day"] = naive_utc(features["event_timestamp"])
    measured = labels[["day", "pm2_5", "pm2_5_lag1"]]
    frame = features.drop(columns=["event_timestamp"]).merge(measured, on="day")
    frame = frame.sort_values("day").dropna().reset_index(drop=True)
    return _TrainingData(frame, Snapshots(before, after))
