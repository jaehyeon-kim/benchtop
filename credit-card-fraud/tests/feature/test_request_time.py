"""The request-time aggregates give the values of the DuckDB reference."""

import numpy as np
import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.feature import request_time, transforms

T0 = pd.Timestamp("2026-12-01", tz="UTC")


def txn(at_ms: int, amount: float = 1.0, lat: float = 51.5, lon: float = -0.1) -> dict:
    return {"event_time_millis": at_ms, "amount": amount, "lat": lat, "lon": lon}


def test_a_first_transaction_has_its_own_amount_and_no_distance_or_time():
    out = request_time.aggregates([], txn(1000, amount=4.0))
    assert out["sum_7d"] == 4.0
    assert out["count_10m"] == 1
    assert (out["time_since_last_trans"], out["distance_km"]) == (0, 0.0)


def test_a_transaction_exactly_one_window_earlier_is_inside_and_a_millisecond_more_is_out():
    now, size = 10 * 86_400_000, 3_600_000
    inside = request_time.aggregates([txn(now - size, 10.0)], txn(now, 1.0))
    outside = request_time.aggregates([txn(now - size - 1, 10.0)], txn(now, 1.0))
    assert (inside["count_1h"], inside["sum_1h"]) == (2, 11.0)
    assert (outside["count_1h"], outside["sum_1h"]) == (1, 1.0)


def test_a_stored_transaction_dated_after_the_request_is_ignored():
    out = request_time.aggregates([txn(2000, 5.0)], txn(1000, 1.0))
    assert out["count_7d"] == 1


def test_the_previous_transaction_of_a_tie_is_the_one_stored_last():
    history = [txn(1000, lat=10.0, lon=10.0), txn(1000, lat=20.0, lon=20.0)]
    out = request_time.aggregates(history, txn(2000, lat=20.0, lon=20.0))
    assert out["distance_km"] == 0.0
    assert out["time_since_last_trans"] == 1


def test_the_scalar_distance_equals_the_vector_one():
    scalar = request_time.distance_km(48.9, 2.3, 51.5, -0.1)
    vector = transforms.haversine_km(
        pd.Series([48.9]), pd.Series([2.3]), pd.Series([51.5]), pd.Series([-0.1])
    )
    assert scalar == pytest.approx(vector.iloc[0])


def test_every_transaction_of_a_random_card_matches_the_duckdb_features():
    rng = np.random.default_rng(7)
    times = np.sort(rng.choice(14 * 86_400_000, size=300, replace=False))
    frame = pd.DataFrame(
        {
            "txn_id": [f"T{i}" for i in range(len(times))],
            "card_id": "C1",
            "amount": rng.uniform(1, 200, len(times)).round(2),
            "lat": rng.uniform(40, 52, len(times)),
            "lon": rng.uniform(-5, 5, len(times)),
            "event_time": T0 + pd.to_timedelta(times, unit="ms"),
        }
    )
    reference = transforms.rolling_features(frame).set_index("txn_id")
    history: list[dict] = []
    for row, at in zip(frame.itertuples(), times, strict=True):
        current = txn(int(at), row.amount, row.lat, row.lon)
        got = request_time.aggregates(history, current)
        want = reference.loc[row.txn_id]
        for name in config.FEATURE_COLUMNS:
            assert got[name] == pytest.approx(want[name], abs=1e-6), (row.txn_id, name)
        history.append(current)
