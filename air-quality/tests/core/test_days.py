"""A run's dates follow the day it starts, and every later step reads back the end date it stored."""

from datetime import UTC, date, datetime

import pytest

from airq.core import config, days
from airq.stores import iceberg


def _frozen_clock(monkeypatch, today: date) -> None:
    """Makes `days` read `today` as the current UTC date."""

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(today.year, today.month, today.day, 12, tzinfo=UTC)

    monkeypatch.setattr(days, "datetime", _Clock)


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (date(2026, 12, 20), date(2026, 12, 15)),  # a Sunday
        (date(2026, 12, 16), date(2026, 12, 15)),  # a Wednesday
        (date(2026, 12, 15), date(2026, 12, 8)),  # a Tuesday: the one before
    ],
)
def test_a_new_run_ends_on_the_most_recent_tuesday_before_today(
    monkeypatch, today, expected
):
    _frozen_clock(monkeypatch, today)
    monkeypatch.setattr(config, "END_DATE", "")
    assert days.chosen_end() == expected
    assert days.chosen_end().weekday() == date(2026, 12, 8).weekday()


def test_the_end_date_setting_names_the_end_or_follows_the_clock(monkeypatch):
    monkeypatch.setattr(config, "END_DATE", "2026-11-03")
    assert days.chosen_end() == date(2026, 11, 3)
    monkeypatch.setattr(config, "END_DATE", "yesterday")
    assert days.chosen_end() == days.yesterday()


def test_later_steps_read_the_stored_end_date(monkeypatch):
    stored = iceberg._StoredSettings(
        42, datetime(2024, 12, 15, tzinfo=UTC), date(2026, 12, 15)
    )
    monkeypatch.setattr(iceberg, "stored_settings", lambda catalog=None: stored)
    monkeypatch.setattr(config, "END_DATE", "2026-01-06")
    assert days.last_day() == date(2026, 12, 15)
    assert days.today() == date(2026, 12, 16)
    assert days.parse_until("") == date(2026, 12, 15)
    assert days.parse_until("2026-11-01") == date(2026, 11, 1)


def test_the_end_of_a_load_can_be_yesterday():
    assert days.parse_until("yesterday") == days.yesterday()
