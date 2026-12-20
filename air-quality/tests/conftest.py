"""Shared fixtures. None of the tests needs a running service."""

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airq.feature import simulation

SEED = 42
FIRST_DAY = date(2026, 1, 1)
END = date(2026, 12, 8)  # the end date the frame is keyed on, a Tuesday
WEATHER_COLUMNS = ("temperature_2m_mean", "wind_speed_10m_mean", "wet_hours")


@pytest.fixture(scope="session")
def world_frame() -> pd.DataFrame:
    """Returns 200 days of the training frame, built from the simulation's own row functions.

    The columns are the ones the training reads: the day, the PM2.5 to predict, yesterday's PM2.5,
    the weekend flag and the weather forecast one day ahead.
    """
    weather = {}
    quality = {}
    for offset in range(200):
        day = FIRST_DAY + timedelta(days=offset)
        for item in simulation.day_rows(SEED, END, day, FIRST_DAY):
            if item.table == "daily_weather" and item.row["lead_days"] == 1:
                weather[item.row["day"]] = item.row
            if item.table == "daily_air_quality":
                quality[item.row["day"]] = item.row
    rows = []
    for key in sorted(quality):
        if key in weather:
            forecast = {name: weather[key][name] for name in WEATHER_COLUMNS}
            rows.append({**quality[key], **forecast})
    frame = pd.DataFrame(rows)
    frame["day"] = pd.to_datetime(frame["day"])
    return frame.sort_values("day").reset_index(drop=True)
