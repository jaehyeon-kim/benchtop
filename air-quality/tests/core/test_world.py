from datetime import date, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from airq.core import models, world

DAY = date(2026, 3, 4)
END = date(2026, 12, 8)  # a Tuesday


def test_a_day_is_a_function_of_the_seed_and_the_day():
    assert world.daily_pm25(1, DAY, END) == world.daily_pm25(1, DAY, END)
    assert world.daily_pm25(1, DAY, END) != world.daily_pm25(2, DAY, END)
    assert np.array_equal(
        world.true_weather(1, DAY, END).temperature,
        world.true_weather(1, DAY, END).temperature,
    )


def test_runs_whose_end_dates_are_a_week_apart_have_the_same_values():
    later = END + timedelta(days=7)
    for offset in (0, 1, 6, 100, 729):
        day = END - timedelta(days=offset)
        moved = later - timedelta(days=offset)
        assert world.daily_pm25(1, day, END) == world.daily_pm25(1, moved, later)
        assert np.array_equal(
            world.forecast_weather(1, day, END, 3).wind,
            world.forecast_weather(1, moved, later, 3).wind,
        )
        assert world.is_weekend(day) == world.is_weekend(moved)


def test_forecast_error_grows_with_the_lead():
    days = [DAY + timedelta(days=offset) for offset in range(60)]

    def error(lead):
        return np.mean(
            [
                np.abs(
                    world.forecast_weather(1, day, END, lead).temperature
                    - world.true_weather(1, day, END).temperature
                ).mean()
                for day in days
            ]
        )

    errors = [error(lead) for lead in (1, 3, 7)]
    assert errors[0] < errors[1] < errors[2]


def test_weekends_are_cleaner():
    weekdays = [world.daily_pm25(1, date(2026, 3, d), END) for d in range(2, 7)]
    weekend = [world.daily_pm25(1, date(2026, 3, d), END) for d in (7, 8)]
    assert np.mean(weekend) < np.mean(weekdays)


def test_noise_floor_is_the_mean_error_of_a_forecast_that_knows_everything_but_the_noise():
    # The two noise terms of the simulation, day and hour, set the floor. A forecast with every
    # other term right is off by about 0.86 micrograms per cubic metre on average.
    assert world.noise_floor_mae() == pytest.approx(0.86, abs=0.02)


def test_a_row_outside_the_physical_range_is_refused():
    with pytest.raises(ValidationError):
        models.Observation(
            station_id="syd-01",
            ts="2026-03-04T00:00:00",
            temperature_2m=20.0,
            wind_speed_10m=5.0,
            precipitation=9999.0,
            pm2_5=10.0,
        )
