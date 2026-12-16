"""The on-demand view `request_context`: the amount ratio, and the night and weekend flags of the request."""

from datetime import datetime, timezone

import pandas as pd
import pytest
from ccfraud.feature_repo import definitions

NAN = float("nan")


def context(amount: float, total: float, count: float, when: datetime) -> pd.Series:
    millis = int(when.timestamp() * 1000)
    inputs = pd.DataFrame(
        {
            "amount": [amount],
            "sum_7d": [total],
            "count_7d": [count],
            "event_time_millis": [millis],
        }
    )
    udf = definitions.request_context.feature_transformation.udf
    return udf(inputs).iloc[0]


# 2026-12-02 is a Wednesday and 2026-12-05 a Saturday.
WEDNESDAY_NOON = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
SATURDAY_3AM = datetime(2026, 12, 5, 3, tzinfo=timezone.utc)


def test_the_ratio_is_the_amount_over_the_mean_of_the_last_seven_days():
    assert context(30.0, 100.0, 4.0, WEDNESDAY_NOON)["amount_ratio"] == pytest.approx(
        1.2
    )


def test_a_card_with_no_count_or_a_zero_count_gets_a_ratio_of_one():
    assert context(30.0, NAN, NAN, WEDNESDAY_NOON)["amount_ratio"] == 1.0
    assert context(30.0, 0.0, 0.0, WEDNESDAY_NOON)["amount_ratio"] == 1.0


def test_night_runs_from_22_to_6_and_the_weekend_is_saturday_and_sunday():
    midweek = context(1.0, 1.0, 1.0, WEDNESDAY_NOON)
    assert (midweek["is_night"], midweek["is_weekend"]) == (0, 0)
    weekend_night = context(1.0, 1.0, 1.0, SATURDAY_3AM)
    assert (weekend_night["is_night"], weekend_night["is_weekend"]) == (1, 1)
    assert (
        context(1.0, 1.0, 1.0, datetime(2026, 12, 2, 22, tzinfo=timezone.utc))[
            "is_night"
        ]
        == 1
    )
    assert (
        context(1.0, 1.0, 1.0, datetime(2026, 12, 2, 6, tzinfo=timezone.utc))[
            "is_night"
        ]
        == 0
    )
