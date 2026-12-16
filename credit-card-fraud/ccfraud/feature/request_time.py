"""The card's aggregates computed when a transaction is scored, from its raw transactions.

This is the shift-right path of Streaming features: the scoring client keeps each card's recent raw
transactions (`ccfraud.stores.valkey`) and computes the features the Flink job pushes, at request
time. The window rules are the Flink job's: a window holds the card's transactions from its size
before the transaction up to it, so a transaction exactly one window earlier is inside, and a
transaction with the same event time is inside. The previous transaction is the latest one stored
before it. Where two transactions share an event time, Flink and DuckDB pick the previous one
without a rule, so `time_since_last_trans` and `distance_km` of such a pair are not compared.
"""

import math

from ccfraud.feature.transforms import EARTH_RADIUS_KM

# The window sizes of `config.WINDOWS`, in milliseconds.
_SIZE_MS = {
    "10m": 10 * 60_000,
    "1h": 60 * 60_000,
    "1d": 24 * 3_600_000,
    "7d": 7 * 24 * 3_600_000,
}
LONGEST_MS = max(_SIZE_MS.values())


def distance_km(lat: float, lon: float, prev_lat: float, prev_lon: float) -> float:
    """Returns the great-circle distance in kilometres between two points, as `haversine_km` does.

    Args:
        lat: The transaction's latitude, in degrees.
        lon: The transaction's longitude, in degrees.
        prev_lat: The card's previous latitude, or NaN for a first transaction.
        prev_lon: The card's previous longitude, or NaN for a first transaction.
    """
    lat1, lon1, lat2, lon2 = map(math.radians, (prev_lat, prev_lon, lat, lon))
    a = math.sin((lat2 - lat1) / 2) ** 2 + (
        math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def aggregates(history: list[dict], txn: dict) -> dict[str, float]:
    """Returns the features of a transaction from the card's stored transactions.

    Args:
        history: The card's stored transactions, each with `event_time_millis`, `amount`, `lat`
            and `lon`, in the order they were stored. The transaction itself is not in it.
        txn: The transaction, with the same four keys.

    Returns:
        The ten features of `config.FEATURE_COLUMNS`: a sum and a count for each window, the seconds
        since the card's previous transaction, and the distance from it. A card's first
        transaction has 0 for both of the last two.
    """
    now = txn["event_time_millis"]
    earlier = []
    for row in history:
        if row["event_time_millis"] <= now:
            earlier.append(row)
    out: dict[str, float] = {}
    for suffix, size in _SIZE_MS.items():
        inside = []
        for row in earlier:
            if row["event_time_millis"] >= now - size:
                inside.append(row["amount"])
        out[f"sum_{suffix}"] = txn["amount"] + sum(inside)
        out[f"count_{suffix}"] = 1 + len(inside)
    if earlier:
        # The latest by event time, and for equal times the one stored last.
        previous = max(
            enumerate(earlier), key=lambda item: (item[1]["event_time_millis"], item[0])
        )[1]
        out["time_since_last_trans"] = (now - previous["event_time_millis"]) // 1000
        out["distance_km"] = distance_km(
            txn["lat"], txn["lon"], previous["lat"], previous["lon"]
        )
    else:
        out["time_since_last_trans"] = 0
        out["distance_km"] = 0.0
    return out
