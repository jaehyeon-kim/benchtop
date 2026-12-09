"""The desflow simulation of the station: one clock, four tables.

Each simulated hour writes the hour's measured weather and PM2.5. When a day ends, the simulation
writes that day's rows: the forecast issued on that day for each of the next seven days, in hours
and as daily features, and the day's mean PM2.5. The values come from `airq.core.world`, so they
depend only on the seed and the day.
"""

from collections.abc import Callable, Generator
from datetime import date, timedelta

from desflow import IcebergStorageEgress, SimulationContext

from airq.core import config, world
from airq.core.days import midnight
from airq.core.models import DailyAirQuality, DailyWeather, Observation, WeatherForecast
from airq.stores.iceberg import FEATURE_TABLES, TABLES

HOUR = 3600
DAY = 24 * HOUR
# One Iceberg commit for each flush, so a backfill of a year is a handful of snapshots.
BATCH_SIZE = 200_000


def sink() -> IcebergStorageEgress:
    """Returns the Iceberg sink that upserts each table on its keys.

    The tables exist already, created by `airq.stores.iceberg.reset`, so the sink only writes.
    PyIceberg reads the catalog's address and credentials from the environment.
    """
    specs = [TABLES[name] for name in FEATURE_TABLES]
    return IcebergStorageEgress(
        catalog={"name": config.CATALOG_NAME},
        schemas={spec.identifier: spec.schema for spec in specs},
        upsert_keys={spec.identifier: list(spec.keys) for spec in specs},
        table_policy="manual",
    )


def hour_rows(seed: int, day: date, hour: int) -> list[tuple[str, dict]]:
    """Returns the validated row that the measured hour writes, with the table it goes to."""
    weather = world.true_weather(seed, day)
    row = Observation(
        station_id=config.STATION_ID,
        ts=midnight(day) + timedelta(hours=hour),
        temperature_2m=float(weather.temperature[hour]),
        wind_speed_10m=float(weather.wind[hour]),
        precipitation=float(weather.precipitation[hour]),
        pm2_5=float(world.pm25_hours(seed, day)[hour]),
    )
    return [("observations", row.model_dump(mode="json"))]


def forecast_rows(seed: int, issued_on: date) -> list[tuple[str, dict]]:
    """Returns the rows of the forecast issued on a day: 24 hours and one daily row for each lead."""
    rows: list[tuple[str, dict]] = []
    for lead in config.FORECAST_LEADS:
        target = issued_on + timedelta(days=lead)
        forecast = world.forecast_weather(seed, target, lead)
        for hour in world.HOURS:
            hourly = WeatherForecast(
                station_id=config.STATION_ID,
                ts=midnight(target) + timedelta(hours=int(hour)),
                lead_days=lead,
                temperature_2m=float(forecast.temperature[hour]),
                wind_speed_10m=float(forecast.wind[hour]),
                precipitation=float(forecast.precipitation[hour]),
            )
            rows.append(("weather_forecasts", hourly.model_dump(mode="json")))
        daily = DailyWeather(
            station_id=config.STATION_ID,
            day=midnight(target),
            lead_days=lead,
            temperature_2m_mean=round(float(forecast.temperature.mean()), 2),
            wind_speed_10m_mean=round(float(forecast.wind.mean()), 2),
            wet_hours=forecast.wet_hours(),
        )
        rows.append(("daily_weather", daily.model_dump(mode="json")))
    return rows


def day_rows(seed: int, day: date, first_day: date) -> list[tuple[str, dict]]:
    """Returns the rows written when a day ends.

    The first day of the history has no day before it, so it gets no `daily_air_quality` row.
    """
    rows = forecast_rows(seed, day)
    if day > first_day:
        quality = DailyAirQuality(
            station_id=config.STATION_ID,
            day=midnight(day),
            pm2_5=world.daily_pm25(seed, day),
            is_weekend=int(world.is_weekend(day)),
            pm2_5_lag1=world.daily_pm25(seed, day - timedelta(days=1)),
        )
        rows.append(("daily_air_quality", quality.model_dump(mode="json")))
    return rows


def build(
    seed: int,
    first_day: date,
    run_days: list[date],
    egress: IcebergStorageEgress,
    on_rows: Callable[[str, int], None] | None = None,
) -> SimulationContext:
    """Builds the simulation of the days given, as fast as the machine allows.

    Args:
        seed: The seed of the world and of the run.
        first_day: The first day of the history in the tables, which has no `daily_air_quality` row.
        run_days: The consecutive days to simulate.
        egress: Where the rows go.
        on_rows: Called with a table name and a row count each time rows are published.

    Returns:
        The simulation, ready for `run(until=...)` with `run_seconds(len(run_days))`.
    """
    app = SimulationContext(
        sim_id="Airq",
        factor=0.0,
        random_seed=seed,
        logical_start_time=midnight(run_days[0]),
    ).add_egress(egress, batch_size=BATCH_SIZE)

    def station(context: SimulationContext) -> Generator:
        env = context.env
        count = 0

        def publish(rows: list[tuple[str, dict]]) -> None:
            nonlocal count
            for table, row in rows:
                count += 1
                value = {"__table__": TABLES[table].identifier, **row}
                env.publish_event(config.STATION_ID, value, task=table, instance=count)
                if on_rows:
                    on_rows(table, 1)

        for day in run_days:
            for hour in range(24):
                yield env.timeout(HOUR)
                publish(hour_rows(seed, day, hour))
            publish(day_rows(seed, day, first_day))

    app.add_process(station)
    return app


def run_seconds(n_days: int) -> int:
    """Returns the run length for `n_days` days, one second past the last event so that it is published."""
    return n_days * DAY + 1
