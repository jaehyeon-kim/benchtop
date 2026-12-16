"""The features of one card's transactions, computed in pandas and DuckDB.

The Flink job computes the same values in SQL as the transactions arrive. These functions compute
them from the stored transactions, so a check can compare the two. `time_since_last_trans` is the
book's function (`ccfraud/features/cc_trans_fg.py`) as it is. The book finds a distance between two
GeoIP lookups; here each transaction carries its own coordinates, so the same haversine formula
takes them directly.
"""

import duckdb
import numpy as np
import pandas as pd

from ccfraud.core import config

EARTH_RADIUS_KM = 6371.0


def epoch_millis(times: pd.Series) -> pd.Series:
    """Returns UTC timestamps as whole milliseconds since the Unix epoch."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (times - epoch) // pd.Timedelta(1, unit="ms")


def time_since_last_trans(ts: pd.Series, prev_ts: pd.Series) -> pd.Series:
    """Returns the seconds between each transaction and the one before it, and 0 for a first one.

    Args:
        ts: The event time of each transaction.
        prev_ts: The event time of the previous transaction of the card, NaT for the first.

    Returns:
        The difference as whole seconds.
    """
    delta = (ts - prev_ts).dt.total_seconds()
    return delta.fillna(0).astype(int)


def haversine_km(
    lat: pd.Series, lon: pd.Series, prev_lat: pd.Series, prev_lon: pd.Series
) -> pd.Series:
    """Returns the great-circle distance in kilometres between two points, and 0 for a first transaction.

    This is the book's haversine formula with a sphere of radius 6371 km. A missing previous point
    gives 0, as a missing previous time gives 0 seconds.

    Args:
        lat: The transaction's latitude, in degrees.
        lon: The transaction's longitude, in degrees.
        prev_lat: The card's previous latitude.
        prev_lon: The card's previous longitude.
    """
    lat1, lon1 = np.radians(prev_lat), np.radians(prev_lon)
    lat2, lon2 = np.radians(lat), np.radians(lon)
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return (2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))).fillna(0.0)


def rolling_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Computes the features of every transaction from the stored transactions.

    A window holds the transactions of the same card from the window's size before the transaction
    up to it, the transaction and any with the same event time included, as Flink's `RANGE`
    window does. The previous transaction is the one before it in event time.

    Args:
        transactions: Columns `txn_id`, `card_id`, `amount`, `lat`, `lon` and `event_time`, a
            timestamp.

    Returns:
        One row for each transaction, with `txn_id`, `card_id`, `event_time` and `FEATURE_COLUMNS`.
    """
    # DuckDB reads this variable by its name in the SQL below.
    frame = transactions[  # noqa: F841
        ["txn_id", "card_id", "amount", "lat", "lon", "event_time"]
    ]
    windows = ",\n".join(
        f"""
        sum(amount) OVER w_{suffix} AS sum_{suffix},
        count(amount) OVER w_{suffix} AS count_{suffix}"""
        for suffix in config.WINDOWS
    )
    definitions = ",\n".join(
        f"""w_{suffix} AS (PARTITION BY card_id ORDER BY event_time
            RANGE BETWEEN INTERVAL {size} PRECEDING AND CURRENT ROW)"""
        for suffix, size in config.WINDOWS.items()
    )
    sql = f"""
        SELECT txn_id, card_id, event_time, lat, lon, {windows},
            lag(event_time) OVER w AS prev_time,
            lag(lat) OVER w AS prev_lat,
            lag(lon) OVER w AS prev_lon
        FROM frame
        WINDOW {definitions}, w AS (PARTITION BY card_id ORDER BY event_time)
        ORDER BY card_id, event_time
    """
    result = duckdb.sql(sql).df()
    result["time_since_last_trans"] = time_since_last_trans(
        result["event_time"], result["prev_time"]
    )
    result["distance_km"] = haversine_km(
        result["lat"], result["lon"], result["prev_lat"], result["prev_lon"]
    )
    return result[["txn_id", "card_id", "event_time", *config.FEATURE_COLUMNS]]
