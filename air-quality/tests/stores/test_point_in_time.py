"""Feast's point-in-time join as the pipelines use it.

The test builds the `weather_v1` view's entities, schema and ttl over a small Parquet copy of
`daily_weather`, so it needs no service.
"""

from datetime import UTC, datetime

import pandas as pd
import pytest
from feast import FeatureStore, FeatureView, FileSource, RepoConfig

from airq.core import config
from airq.stores.feature_store import lead, station, weather_v1


def _day(number: int) -> datetime:
    return datetime(2026, 9, number, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    """Returns a feature store with the `weather_v1` view over a small Parquet copy of the table."""
    rows = pd.DataFrame(
        {
            "station_id": config.STATION_ID,
            "day": [_day(21), _day(22), _day(22), _day(23)],
            "lead_days": [1, 1, 2, 2],
            "temperature_2m_mean": [21.0, 22.0, 122.0, 123.0],
            "wind_speed_10m_mean": 10.0,
            "wet_hours": 0,
        }
    )
    rows.to_parquet(tmp_path / "daily_weather.parquet")
    view = FeatureView(
        name="weather_v1",
        entities=[station, lead],
        ttl=weather_v1.ttl,
        online=False,
        schema=weather_v1.features,
        source=FileSource(
            path=str(tmp_path / "daily_weather.parquet"), timestamp_field="day"
        ),
    )
    feature_store = FeatureStore(
        config=RepoConfig(
            project="airq_test",
            provider="local",
            registry=str(tmp_path / "registry.db"),
            offline_store={"type": "duckdb"},
            online_store=None,
            entity_key_serialization_version=3,
        )
    )
    feature_store.apply([station, lead, view])
    return feature_store


def test_each_request_gets_the_forecast_for_its_own_day_and_lead(store):
    """A request gets the forecast of its own day and lead, and nothing when that row is missing."""
    entities = pd.DataFrame(
        {
            "station_id": config.STATION_ID,
            "event_timestamp": [_day(22), _day(23), _day(23)],
            "lead_days": [1, 1, 2],
        }
    )
    found = (
        store.get_historical_features(
            entity_df=entities, features=["weather_v1:temperature_2m_mean"]
        )
        .to_df()
        .sort_values(["event_timestamp", "lead_days"], ignore_index=True)
    )
    assert found.loc[0, "temperature_2m_mean"] == 22.0  # 22 Sep, lead 1: its own row
    # 23 Sep has no lead-1 row. The 22 Sep row must not answer for it: a ttl of a whole day did,
    # which served the previous day's forecast.
    assert pd.isna(found.loc[1, "temperature_2m_mean"])
    assert found.loc[2, "temperature_2m_mean"] == 123.0  # 23 Sep, lead 2
