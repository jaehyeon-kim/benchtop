"""The merchant risk features: counts and fraud shares over windows that end one delay period earlier.

The Handbook's terminal risk (Chapter 3, Baseline feature transformation) counts a terminal's
transactions and frauds over windows that end one delay period before the transaction, because the
labels of the delay period are not known yet. Here the windows end one delay period before the row's
time, and a transaction counts as fraud when its dispute or investigation had arrived by the row's
time. A merchant's risk therefore rises only after the first feedback about it arrives.
"""

import pandas as pd

from ccfraud.core import config

_WINDOW_DAYS = {"1d": 1, "7d": 7, "30d": 30}
COLUMNS = [
    *[f"nb_tx_{name}" for name in _WINDOW_DAYS],
    *[f"risk_{name}" for name in _WINDOW_DAYS],
]


def merchant_risk(
    transactions: pd.DataFrame,
    feedback: pd.DataFrame,
    merchants: list[str],
    as_of_millis: int,
    delay_days: int = config.DELAY_DAYS,
) -> pd.DataFrame:
    """Returns one row for each merchant: its counts and fraud shares, as the feedback known at a time gives them.

    A window of `d` days holds the transactions whose event time is after `as_of - delay - d` days and at
    or before `as_of - delay`. A merchant with no transaction in a window has a count and a share of 0.

    Args:
        transactions: Columns `txn_id`, `merchant_id` and `event_time_millis`.
        feedback: The result of `ccfraud.feedback.known.fraud_feedback`.
        merchants: Every merchant, so that one with no transaction still gets a row.
        as_of_millis: The time of the row, and the time by which feedback must have arrived.
        delay_days: The delay period.

    Returns:
        Columns `timestamp` (the as-of time), `merchant_id` and the `COLUMNS`.
    """
    end = as_of_millis - delay_days * config.DAY_MS
    known = set(feedback[feedback["known_at_millis"] <= as_of_millis]["txn_id"])
    out = pd.DataFrame({"merchant_id": merchants}).set_index("merchant_id")
    for name, days in _WINDOW_DAYS.items():
        start = end - days * config.DAY_MS
        inside = transactions[
            (transactions["event_time_millis"] > start)
            & (transactions["event_time_millis"] <= end)
        ]
        grouped = inside.assign(fraud=inside["txn_id"].isin(known).astype(int)).groupby(
            "merchant_id"
        )
        out[f"nb_tx_{name}"] = grouped.size().reindex(out.index, fill_value=0)
        frauds = grouped["fraud"].sum().reindex(out.index, fill_value=0)
        out[f"risk_{name}"] = (frauds / out[f"nb_tx_{name}"]).fillna(0.0)
    out = out.reset_index()
    out.insert(0, "timestamp", pd.Timestamp(as_of_millis, unit="ms"))
    return out
