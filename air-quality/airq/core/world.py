"""The simulated world: weather, forecasts and PM2.5 as pure functions of a seed and a day.

Every value depends only on the seed and the day's place in the run, its distance from the run's
end date, never on when the run started or how many days it covers. A later load therefore
regenerates exactly the values an earlier load wrote, which is what lets the daily run upsert on
each table's keys, and two runs with end dates a week apart write the same values.

Value ranges follow Sydney's history. The history set them once and is not read again.
"""

import math
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np

HOURS = np.arange(24)
_WET_MM = 0.1  # An hour counts as wet when it rains more than this many millimetres.

# The standard deviation of the PM2.5 that nothing explains: one value for each day and one for
# each hour. The daily mean carries the first fully and the second divided by sqrt(24).
_DAY_NOISE = 1.0
_HOUR_NOISE = 2.0
_WEEKDAY_EFFECT = (
    3.0  # Weekdays add this many micrograms per cubic metre, weekends remove it.
)


@dataclass(frozen=True)
class _Hours:
    """Weather for the 24 hours of one day: temperature in degrees Celsius, wind in metres a second, rain in millimetres."""

    temperature: np.ndarray
    wind: np.ndarray
    precipitation: np.ndarray

    def wet_hours(self) -> int:
        """Counts the hours of the day that rain more than `_WET_MM`.

        Returns:
            The number of wet hours, from 0 to 24.
        """
        return int((self.precipitation > _WET_MM).sum())


# The values are drawn on a fixed calendar, on which every run ends on this day. A run's day maps to
# the day as far from this one as it is from the run's end, so the draws and the season depend only
# on that distance. The weekday effect reads the run's own calendar, so an end date on another
# weekday than this Tuesday changes the values but keeps them in line with the weekend flag.
_DRAW_END = date(2026, 12, 8)


def _draw_day(day: date, end: date) -> date:
    """Returns the day on the fixed calendar that is as far from `_DRAW_END` as `day` is from `end`."""
    return _DRAW_END + (day - end)


def is_weekend(day: date) -> bool:
    """Returns whether the day is a Saturday or a Sunday.

    Args:
        day: The day to test.

    Returns:
        True for a Saturday or a Sunday.
    """
    return day.weekday() >= 5


@lru_cache(maxsize=4096)
def true_weather(seed: int, day: date, end: date) -> _Hours:
    """Returns the weather that happened on a day, the same for every call with the same seed.

    Args:
        seed: The seed of the world.
        day: The day.
        end: The run's end date.

    Returns:
        The 24 hours of temperature, wind and rain.
    """
    drawn = _draw_day(day, end)
    rng = np.random.default_rng([seed, drawn.toordinal(), 1])
    season = 5 * math.cos(2 * math.pi * (drawn.timetuple().tm_yday - 15) / 365.25)
    mean_temperature = 18 + season + rng.normal(0, 2.0)
    mean_wind = 4.5 * math.exp(rng.normal(0, 0.4))
    rainy = rng.random() < 0.25
    length = int(rng.integers(3, 13))
    start = int(rng.integers(0, 24 - length + 1))
    rain = rng.exponential(1.5, length) + 0.2
    precipitation = np.zeros(24)
    if rainy:
        precipitation[start : start + length] = rain
    return _Hours(
        temperature=np.round(
            mean_temperature + 4 * np.sin(2 * np.pi * (HOURS - 9) / 24), 2
        ),
        wind=np.round(
            mean_wind * (1 + 0.25 * np.sin(2 * np.pi * (HOURS - 14) / 24)), 2
        ),
        precipitation=np.round(precipitation, 2),
    )


@lru_cache(maxsize=4096)
def forecast_weather(seed: int, day: date, end: date, lead_days: int) -> _Hours:
    """Returns the forecast for a day issued `lead_days` days before it.

    A forecast is the true weather plus an error whose size grows with the lead.

    Args:
        seed: The seed of the world.
        day: The day the forecast is for.
        end: The run's end date.
        lead_days: How many days before `day` the forecast was issued.

    Returns:
        The forecast of the 24 hours.
    """
    truth = true_weather(seed, day, end)
    rng = np.random.default_rng([seed, _draw_day(day, end).toordinal(), lead_days, 3])
    temperature = (
        truth.temperature
        + rng.normal(0, 0.4 + 0.5 * lead_days)
        + rng.normal(0, 0.3, 24)
    )
    wind = truth.wind + rng.normal(0, 0.2 + 0.3 * lead_days) + rng.normal(0, 0.2, 24)
    wet = truth.precipitation > _WET_MM
    missed = rng.random(24) < 0.04 * lead_days
    false_alarm = rng.random(24) < 0.015 * lead_days
    amount = truth.precipitation * np.minimum(
        np.exp(rng.normal(0, 0.06 * lead_days, 24)), 3.0
    )
    precipitation = np.where(
        wet & ~missed, amount, np.where(~wet & false_alarm, 0.5, 0.0)
    )
    return _Hours(
        temperature=np.round(temperature, 2),
        wind=np.round(np.maximum(wind, 0), 2),
        precipitation=np.round(precipitation, 2),
    )


@lru_cache(maxsize=4096)
def pm25_hours(seed: int, day: date, end: date) -> np.ndarray:
    """Returns the 24 hourly PM2.5 readings of a day in micrograms per cubic metre.

    PM2.5 falls with wind and rain, rises a little with warmth and in the evening, and is higher
    on weekdays. The last two terms are noise that no model can predict.

    Args:
        seed: The seed of the world.
        day: The day.
        end: The run's end date.

    Returns:
        An array of 24 readings, none below 1.
    """
    weather = true_weather(seed, day, end)
    rng = np.random.default_rng([seed, _draw_day(day, end).toordinal(), 2])
    day_noise = rng.normal(0, _DAY_NOISE)
    hour_noise = rng.normal(0, _HOUR_NOISE, 24)
    weekday = -_WEEKDAY_EFFECT if is_weekend(day) else _WEEKDAY_EFFECT
    evening = 3 * np.exp(-(((HOURS - 19) / 2.5) ** 2))
    wet = (weather.precipitation > _WET_MM).astype(float)
    level = (
        14
        + weekday
        - 1.1 * (weather.wind - 4.5)
        - 1.6 * wet
        + 0.15 * (weather.temperature - 18)
        + evening
    )
    return np.round(np.maximum(level + day_noise + hour_noise, 1.0), 2)


def daily_pm25(seed: int, day: date, end: date) -> float:
    """Returns the mean PM2.5 of a day, from its 24 hourly readings.

    Args:
        seed: The seed of the world.
        day: The day.
        end: The run's end date.

    Returns:
        The mean in micrograms per cubic metre, rounded to two decimals.
    """
    return round(float(pm25_hours(seed, day, end).mean()), 2)


def noise_floor_mae() -> float:
    """Returns the mean absolute error of a model that knows every cause and only the noise is left.

    The daily mean carries the day's noise and the mean of 24 hourly noises. A normal error with
    standard deviation s has a mean absolute value of s * sqrt(2 / pi).

    Returns:
        The error in micrograms per cubic metre.
    """
    deviation = math.sqrt(_DAY_NOISE**2 + _HOUR_NOISE**2 / 24)
    return deviation * math.sqrt(2 / math.pi)
