import pandas as pd
from ccfraud.feature import point_in_time

T0 = pd.Timestamp("2026-12-01", tz="UTC")


def test_the_requests_are_just_before_at_and_an_hour_after_each_sampled_row():
    windows = pd.DataFrame(
        {
            "txn_id": ["a", "b", "c"],
            "event_time": [T0, T0 + pd.Timedelta(1, unit="h"), T0],
        }
    )
    asked = point_in_time.requests(windows)
    assert len(asked) == 9
    assert set(asked.columns) == {"txn_id", "event_timestamp"}
    before = asked["event_timestamp"] == T0 - pd.Timedelta(1, unit="ms")
    assert before.sum() == 2


def test_a_read_before_a_row_expects_nothing_and_a_read_at_or_after_it_expects_the_row():
    windows = pd.DataFrame(
        {
            "txn_id": ["a"],
            "event_time": [T0],
            **{name: [5.0] for name in point_in_time.config.FEATURE_COLUMNS},
        }
    )
    asked = pd.DataFrame(
        {
            "txn_id": ["a", "a", "a"],
            "event_timestamp": [
                T0 - pd.Timedelta(1, unit="ms"),
                T0,
                T0 + pd.Timedelta(1, unit="h"),
            ],
        }
    )
    want = point_in_time.expected_rows(windows, asked)
    assert want["sum_7d"].isna().tolist() == [True, False, False]
