"""The kept functions, and the window rules the Flink job has to match."""

import pandas as pd
import pytest
from ccfraud.feature import transforms

T0 = pd.Timestamp("2026-12-01 00:00:00")
LONDON = (51.5074, -0.1278)
PARIS = (48.8566, 2.3522)


def frame(rows: list[tuple]) -> pd.DataFrame:
    """Builds transactions from (txn_id, card, amount, minutes after T0, (lat, lon)) rows."""
    return pd.DataFrame(
        [
            {
                "txn_id": txn,
                "card_id": card,
                "amount": amount,
                "lat": place[0],
                "lon": place[1],
                "event_time": T0 + pd.Timedelta(minutes, unit="min"),
            }
            for txn, card, amount, minutes, place in rows
        ]
    )


def features(rows: list[tuple]) -> pd.DataFrame:
    return transforms.rolling_features(frame(rows)).set_index("txn_id")


def test_time_since_last_trans_is_the_book_function_with_zero_for_a_first_transaction():
    ts = pd.Series(
        [T0 + pd.Timedelta(5, unit="min"), T0, T0 + pd.Timedelta(1, unit="D")]
    )
    prev = pd.Series([T0, pd.NaT, T0 + pd.Timedelta(21, unit="h")])
    assert transforms.time_since_last_trans(ts, prev).tolist() == [300, 0, 10800]


def test_haversine_gives_the_distance_from_london_to_paris():
    km = transforms.haversine_km(
        pd.Series([PARIS[0]]),
        pd.Series([PARIS[1]]),
        pd.Series([LONDON[0]]),
        pd.Series([LONDON[1]]),
    )
    assert km.iloc[0] == pytest.approx(343.6, abs=0.1)


def test_a_first_transaction_has_no_distance_and_no_time_since_the_last():
    first = features([("a", "c1", 10.0, 0, LONDON)]).loc["a"]
    assert first["distance_km"] == 0
    assert first["time_since_last_trans"] == 0
    assert (first["sum_10m"], first["count_10m"]) == (10.0, 1)


@pytest.mark.parametrize(("minutes", "inside"), [(10, True), (10.001, False)])
def test_a_transaction_exactly_one_window_earlier_is_inside_that_window_and_one_later_is_out(
    minutes, inside
):
    rows = [("early", "c1", 5.0, 0, LONDON), ("now", "c1", 7.0, minutes, LONDON)]
    now = features(rows).loc["now"]
    assert now["count_10m"] == (2 if inside else 1)
    assert now["sum_10m"] == (12.0 if inside else 7.0)


def test_windows_are_per_card():
    out = features([("a", "c1", 5.0, 0, LONDON), ("b", "c2", 7.0, 1, LONDON)])
    assert out.loc["b", "count_10m"] == 1


def test_two_transactions_with_the_same_event_time_share_each_window_sum():
    out = features([("a", "c1", 5.0, 0, LONDON), ("b", "c1", 7.0, 0, PARIS)])
    assert out["sum_10m"].tolist() == [12.0, 12.0]
    assert out["count_10m"].tolist() == [2, 2]


def test_distance_and_time_come_from_the_previous_transaction_of_the_card():
    out = features(
        [
            ("a", "c1", 5.0, 0, LONDON),
            ("b", "c1", 7.0, 30, PARIS),
            ("c", "c1", 1.0, 31, PARIS),
        ]
    )
    assert out.loc["b", "time_since_last_trans"] == 1800
    assert out.loc["b", "distance_km"] == pytest.approx(343.6, abs=0.1)
    assert out.loc["c", "distance_km"] == 0
