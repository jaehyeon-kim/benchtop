from datetime import UTC, datetime

import pyarrow as pa

from airq.core import models
from airq.stores.iceberg import TABLES

ROW_MODELS = {
    "observations": models.Observation,
    "weather_forecasts": models.WeatherForecast,
    "daily_weather": models.DailyWeather,
    "daily_air_quality": models.DailyAirQuality,
}


def test_each_row_model_matches_its_table_schema():
    """Verify that a row model has the columns of its table, and that the table's keys are among them."""
    for name, model in ROW_MODELS.items():
        schema = TABLES[name].schema
        assert set(schema.names) == set(model.model_fields), name
        assert set(TABLES[name].keys) <= set(schema.names), name


def test_a_valid_row_fits_the_table_schema():
    """Verify that a row of each model becomes a table of the schema's types."""
    ts = datetime(2026, 1, 2, 3, tzinfo=UTC)
    rows = {
        "observations": models.Observation(
            station_id="s",
            ts=ts,
            temperature_2m=20.0,
            wind_speed_10m=3.0,
            precipitation=0.0,
            pm2_5=10.0,
        ),
        "weather_forecasts": models.WeatherForecast(
            station_id="s",
            ts=ts,
            lead_days=1,
            temperature_2m=20.0,
            wind_speed_10m=3.0,
            precipitation=0.0,
        ),
        "daily_weather": models.DailyWeather(
            station_id="s",
            day=ts,
            lead_days=1,
            temperature_2m_mean=20.0,
            wind_speed_10m_mean=3.0,
            wet_hours=2,
        ),
        "daily_air_quality": models.DailyAirQuality(
            station_id="s", day=ts, pm2_5=10.0, is_weekend=0, pm2_5_lag1=9.0
        ),
    }
    for name, row in rows.items():
        table = pa.Table.from_pylist([row.model_dump()], schema=TABLES[name].schema)
        assert table.num_rows == 1
