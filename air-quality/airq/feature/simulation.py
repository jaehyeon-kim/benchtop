"""The desflow simulation of the station: one clock, four tables.

Each simulated hour writes the hour's measured weather and PM2.5. When a day ends, the simulation
writes that day's rows: the forecast issued on that day for each of the next seven days, in hours
and as daily features, and the day's mean PM2.5. The values come from `airq.core.world`, so they
depend only on the seed and the day's place in the run.
"""

from collections import Counter
from collections.abc import Callable, Generator
from datetime import date, timedelta
from typing import NamedTuple

from desflow import IcebergStorageEgress, SimulationContext

from airq.core import config, world
from airq.core.days import midnight
from airq.core.models import DailyAirQuality, DailyWeather, Observation, WeatherForecast
from airq.stores.iceberg import FEATURE_TABLES, TABLES

_HOUR = 3600
_DAY = 24 * _HOUR
# One Iceberg commit for each flush, so a backfill of a year is a handful of snapshots.
_BATCH_SIZE = 200_000


class _TableRow(NamedTuple):
    """A validated row with the table it goes to."""

    table: str
    row: dict


def sink() -> IcebergStorageEgress:
    """Returns the Iceberg sink that upserts each table on its keys.

    The tables exist already, created by `airq.stores.iceberg.reset`, so the sink only writes.
    PyIceberg reads the catalog's address and credentials from the environment.

    Returns:
        The sink for the four feature tables.
    """
    specs = [TABLES[name] for name in FEATURE_TABLES]
    return IcebergStorageEgress(
        catalog={"name": config.CATALOG_NAME},
        schemas={spec.identifier: spec.schema for spec in specs},
        upsert_keys={spec.identifier: list(spec.keys) for spec in specs},
        table_policy="manual",
    )


def hour_rows(seed: int, end: date, day: date, hour: int) -> list[_TableRow]:
    """Returns the validated row that the measured hour writes, with the table it goes to.

    Args:
        seed: The seed of the world.
        end: The run's end date.
        day: The day.
        hour: The hour of the day, from 0 to 23.

    Returns:
        One row for `observations`.
    """
    weather = world.true_weather(seed, day, end)
    row = Observation(
        station_id=config.STATION_ID,
        ts=midnight(day) + timedelta(hours=hour),
        temperature_2m=float(weather.temperature[hour]),
        wind_speed_10m=float(weather.wind[hour]),
        precipitation=float(weather.precipitation[hour]),
        pm2_5=float(world.pm25_hours(seed, day, end)[hour]),
    )
    return [_TableRow("observations", row.model_dump(mode="json"))]


def _forecast_rows(seed: int, end: date, issued_on: date) -> list[_TableRow]:
    """Returns the rows of the forecast issued on a day: 24 hours and one daily row for each lead."""
    rows: list[_TableRow] = []
    for lead in config.FORECAST_LEADS:
        target = issued_on + timedelta(days=lead)
        forecast = world.forecast_weather(seed, target, end, lead)
        for hour in world.HOURS:
            hourly = WeatherForecast(
                station_id=config.STATION_ID,
                ts=midnight(target) + timedelta(hours=int(hour)),
                lead_days=lead,
                temperature_2m=float(forecast.temperature[hour]),
                wind_speed_10m=float(forecast.wind[hour]),
                precipitation=float(forecast.precipitation[hour]),
            )
            rows.append(_TableRow("weather_forecasts", hourly.model_dump(mode="json")))
        daily = DailyWeather(
            station_id=config.STATION_ID,
            day=midnight(target),
            lead_days=lead,
            temperature_2m_mean=round(float(forecast.temperature.mean()), 2),
            wind_speed_10m_mean=round(float(forecast.wind.mean()), 2),
            wet_hours=forecast.wet_hours(),
        )
        rows.append(_TableRow("daily_weather", daily.model_dump(mode="json")))
    return rows


def day_rows(seed: int, end: date, day: date, first_day: date) -> list[_TableRow]:
    """Returns the rows written when a day ends.

    The first day of the history has no day before it, so it gets no `daily_air_quality` row.

    Args:
        seed: The seed of the world.
        end: The run's end date.
        day: The day that ends.
        first_day: The first day of the history in the tables.

    Returns:
        The forecast rows issued on the day and, after the first day, the day's air quality row.
    """
    rows = _forecast_rows(seed, end, day)
    if day > first_day:
        quality = DailyAirQuality(
            station_id=config.STATION_ID,
            day=midnight(day),
            pm2_5=world.daily_pm25(seed, day, end),
            is_weekend=int(world.is_weekend(day)),
            pm2_5_lag1=world.daily_pm25(seed, day - timedelta(days=1), end),
        )
        rows.append(_TableRow("daily_air_quality", quality.model_dump(mode="json")))
    return rows


class _Publisher:
    """Publishes rows as events of the simulation, numbering each row and counting them by table."""

    def __init__(self, env, written: Counter[str] | None) -> None:
        self.env = env
        self.written = written
        self.count = 0

    def publish(self, rows: list[_TableRow]) -> None:
        """Publishes each row as an event for its table."""
        for table, row in rows:
            self.count += 1
            value = {"__table__": TABLES[table].identifier, **row}
            self.env.publish_event(
                config.STATION_ID, value, task=table, instance=self.count
            )
            if self.written is not None:
                self.written[table] += 1


def _station(
    seed: int,
    end: date,
    first_day: date,
    run_days: list[date],
    written: Counter[str] | None,
) -> Callable[[SimulationContext], Generator]:
    """Returns the process of the station: each hour's row, then each day's rows."""

    def station(context: SimulationContext) -> Generator:
        publisher = _Publisher(context.env, written)
        for day in run_days:
            for hour in range(24):
                yield context.env.timeout(_HOUR)
                publisher.publish(hour_rows(seed, end, day, hour))
            publisher.publish(day_rows(seed, end, day, first_day))

    return station


def build(
    seed: int,
    end: date,
    first_day: date,
    run_days: list[date],
    egress: IcebergStorageEgress,
    written: Counter[str] | None = None,
) -> SimulationContext:
    """Builds the simulation of the days given, as fast as the machine allows.

    Args:
        seed: The seed of the world and of the run.
        end: The run's end date, which the world's values are keyed on.
        first_day: The first day of the history in the tables, which has no `daily_air_quality` row.
        run_days: The consecutive days to simulate.
        egress: Where the rows go.
        written: A counter that gets one for each row published to a table, when given.

    Returns:
        The simulation, ready for `run(until=...)` with `run_seconds(len(run_days))`.
    """
    app = SimulationContext(
        sim_id="Airq",
        factor=0.0,
        random_seed=seed,
        logical_start_time=midnight(run_days[0]),
    ).add_egress(egress, batch_size=_BATCH_SIZE)
    app.add_process(_station(seed, end, first_day, run_days, written))
    return app


def run_seconds(n_days: int) -> int:
    """Returns the run length for `n_days` days, one second past the last event so that it is published.

    Args:
        n_days: How many days are simulated.

    Returns:
        The length in seconds.
    """
    return n_days * _DAY + 1
