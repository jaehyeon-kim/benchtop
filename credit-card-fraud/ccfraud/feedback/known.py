"""What the system knows about fraud, and when: cardholders' disputes and investigators' outcomes.

The simulation's `ground_truth` is never read here. A transaction is known to be fraud from the time
the first of its dispute and its investigation outcome arrives, and a transaction with no feedback by
a time is taken as genuine at that time.
"""

import pandas as pd

from ccfraud.core import config


def fraud_feedback(
    disputes: pd.DataFrame, investigations: pd.DataFrame
) -> pd.DataFrame:
    """Returns the transactions known to be fraud, with the time the first feedback about each arrived.

    Args:
        disputes: Columns `txn_id`, `card_id` and `dispute_time_millis`.
        investigations: Columns `txn_id`, `card_id`, `investigated_at_millis` and `outcome`.

    Returns:
        Columns `txn_id`, `card_id` and `known_at_millis`, one row for each transaction.
    """
    from_disputes = disputes[["txn_id", "card_id", "dispute_time_millis"]].rename(
        columns={"dispute_time_millis": "known_at_millis"}
    )
    found = investigations[investigations["outcome"] == "fraud"]
    from_investigations = found[["txn_id", "card_id", "investigated_at_millis"]].rename(
        columns={"investigated_at_millis": "known_at_millis"}
    )
    both = pd.concat([from_disputes, from_investigations], ignore_index=True)
    return both.groupby(["txn_id", "card_id"], as_index=False)["known_at_millis"].min()


def known_by(feedback: pd.DataFrame, as_of_millis: int) -> pd.DataFrame:
    """Returns the fraud feedback that had arrived by a time, at or before it.

    Args:
        feedback: Each fraud with the time its feedback arrives.
        as_of_millis: The time, in epoch milliseconds.
    """
    return feedback[feedback["known_at_millis"] <= as_of_millis]


def label(
    transactions: pd.DataFrame, feedback: pd.DataFrame, as_of_millis: int
) -> pd.Series:
    """Returns each transaction's label as the feedback known at a time gives it: 1 for fraud, else 0.

    Args:
        transactions: A frame with a `txn_id` column.
        feedback: The result of `fraud_feedback`.
        as_of_millis: The cutoff. Feedback that arrived after it is not used.
    """
    known = set(known_by(feedback, as_of_millis)["txn_id"])
    return transactions["txn_id"].isin(known).astype(int)


def in_block(rows: pd.DataFrame, blocks: pd.DataFrame) -> pd.Series:
    """Returns whether each transaction arrived while its card was blocked.

    A block starts at `blocked_at_millis` and lasts `config.REISSUE_DAYS`, after which the reissued card
    is scored again.

    Args:
        rows: Transactions with `card_id` and `ingest_time_millis`.
        blocks: Columns `card_id` and `blocked_at_millis`.
    """
    pairs = (
        rows[["card_id", "ingest_time_millis"]]
        .reset_index()
        .merge(blocks[["card_id", "blocked_at_millis"]], on="card_id")
    )
    since = pairs["ingest_time_millis"] - pairs["blocked_at_millis"]
    pairs["blocked"] = (since >= 0) & (since < config.REISSUE_DAYS * config.DAY_MS)
    hit = pairs.groupby(pairs.columns[0])["blocked"].any()
    return hit.reindex(rows.index, fill_value=False)
