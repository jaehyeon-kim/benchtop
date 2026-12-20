from datetime import date

from airq.core import config
from airq.feature import simulation

DAY = date(2026, 3, 4)
END = date(2026, 12, 8)


def _tables(rows):
    return [item.table for item in rows]


def test_an_hour_writes_one_observation():
    rows = simulation.hour_rows(1, END, DAY, 5)
    assert _tables(rows) == ["observations"]


def test_a_day_writes_its_forecasts_and_its_measurement():
    rows = simulation.day_rows(1, END, DAY, date(2026, 3, 1))
    tables = _tables(rows)
    leads = len(config.FORECAST_LEADS)
    assert tables.count("weather_forecasts") == 24 * leads
    assert tables.count("daily_weather") == leads
    assert tables.count("daily_air_quality") == 1


def test_the_first_day_has_no_measured_row():
    rows = simulation.day_rows(1, END, DAY, DAY)
    assert "daily_air_quality" not in _tables(rows)


def test_the_same_seed_gives_the_same_rows():
    assert simulation.day_rows(1, END, DAY, DAY) == simulation.day_rows(
        1, END, DAY, DAY
    )
