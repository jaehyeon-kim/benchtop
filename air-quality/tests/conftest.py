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
        for table, row in simulation.day_rows(SEED, day, FIRST_DAY):
            if table == "daily_weather" and row["lead_days"] == 1:
                weather[row["day"]] = row
            if table == "daily_air_quality":
                quality[row["day"]] = row
    rows = [
        {
            **quality[key],
            **{
                k: weather[key][k]
                for k in ("temperature_2m_mean", "wind_speed_10m_mean", "wet_hours")
            },
        }
        for key in sorted(quality)
        if key in weather
    ]
    frame = pd.DataFrame(rows)
    frame["day"] = pd.to_datetime(frame["day"])
    return frame.sort_values("day").reset_index(drop=True)
