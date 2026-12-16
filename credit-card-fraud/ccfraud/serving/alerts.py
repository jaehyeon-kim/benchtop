"""The daily alerts: the k cards with the highest risk, one row for each card.

Investigators check all of a card's recent transactions (the Handbook, Chapter 4, Top-k based
measures), so the unit of an alert is the card, ranked by its riskiest transaction of the day.
"""

import pandas as pd

from ccfraud.core import config

DETAILS = [
    "txn_id",
    "risk",
    "model_score",
    "rule_score",
    "rule",
    "champion_version",
    "rules_version",
    "driver_1",
    "driver_2",
    "driver_3",
]


def day_of(timestamp: pd.Series) -> pd.Series:
    """Returns the simulated day, counted from the start of the run, of each time in a column."""
    start = pd.Timestamp(config.START_MS, unit="ms")
    return (timestamp - start).dt.days


def rank_cards(
    scores: pd.DataFrame, day: int, k: int = config.CARDS_PER_DAY
) -> pd.DataFrame:
    """Returns the day's alerts: the k cards whose riskiest transaction has the highest risk.

    A transaction that was declined before scoring is not ranked, because it has no risk: its card is
    blocked, or a blocking rule matched. A card whose riskiest transaction has a risk of 0 is not
    alerted, so a day with fewer than k risky cards has fewer than k alerts. Ties in the risk are
    broken by the card id, so a second run gives the same alerts.

    Args:
        scores: The `scores` table, with `timestamp` (the simulated time the transaction arrived), `card_id`
            and the columns of `DETAILS`.
        day: The day to rank, counted from the start of the run.
        k: The number of cards the investigators check a day.

    Returns:
        Columns `timestamp`, `day`, `rank`, `card_id` and `DETAILS`, in the order of the `alerts` table.
    """
    today = scores[
        (day_of(scores["timestamp"]) == day)
        & (scores["decision"] != "declined")
        & (scores["risk"] > 0)
    ]
    ordered = today.sort_values(["risk", "card_id"], ascending=[False, True])
    best = ordered.drop_duplicates("card_id").head(k)
    out = best[["card_id", *DETAILS]].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out.insert(0, "day", day)
    out.insert(
        0,
        "timestamp",
        pd.Timestamp(config.START_MS + (day + 1) * config.DAY_MS, unit="ms"),
    )
    return out[["timestamp", "day", "rank", "card_id", *DETAILS]].reset_index(drop=True)
