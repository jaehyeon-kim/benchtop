"""The project's dates do not depend on the day it is run, unless it is asked to follow the clock."""

from datetime import date

import pytest

from airq.core import config, days


def test_the_last_day_is_the_fixed_end_date(monkeypatch):
    monkeypatch.setattr(config, "END_DATE", "2026-12-08")
    assert days.last_day() == date(2026, 12, 8)
    assert days.today() == date(2026, 12, 9)


def test_the_end_date_yesterday_follows_the_clock(monkeypatch):
    monkeypatch.setattr(config, "END_DATE", "yesterday")
    assert days.last_day() == days.yesterday()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", date(2026, 12, 8)),
        ("2026-11-01", date(2026, 11, 1)),
    ],
)
def test_the_end_of_a_load_is_the_end_date_or_the_date_given(
    monkeypatch, text, expected
):
    monkeypatch.setattr(config, "END_DATE", "2026-12-08")
    assert days.parse_until(text) == expected


def test_the_end_of_a_load_can_be_yesterday():
    assert days.parse_until("yesterday") == days.yesterday()
