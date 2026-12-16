"""The investigators' day, as the `ccfraud_investigate` DAG replays it.

An investigator checks each of the day's k alerted cards by calling the cardholder, who says which of
the card's recent transactions are theirs. In a replay the call is desflow's `ground_truth`: the DAG
reads it for these cards and for nothing else. Some cardholders are not reached, and their cards get no
outcome that day. A card with a fraud is blocked, and the scoring client declines its later
transactions for `config.REISSUE_DAYS`. A second investigation of the same frauds, which the three
days it covers allow, does not block the card again: a card is blocked again only for a fraud after
its last block has ended.
"""

import numpy as np
import pandas as pd

from ccfraud.core import config

# Investigators check the alerts the morning after the alert's day.
_MORNING_HOURS = 9


def investigated_at(day: int) -> int:
    """Returns the time, in epoch milliseconds, at which the alerts of a day are investigated."""
    return config.START_MS + (day + 1) * config.DAY_MS + _MORNING_HOURS * 3_600_000


def reached(
    cards: list[str], seed: int, share_missed: float = config.UNREACHABLE_SHARE
) -> set[str]:
    """Returns the cards whose cardholders pick up the phone: each is missed with chance `share_missed`.

    Args:
        cards: The alerted cards of one day.
        seed: The seed of the day's draw, so a second run of the DAG reaches the same cardholders.
        share_missed: The share of cardholders that are not reached.
    """
    draws = np.random.default_rng(seed).random(len(cards))
    return set(np.array(sorted(cards))[draws >= share_missed].tolist())


def investigate_day(
    day: int,
    alerts: pd.DataFrame,
    transactions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    seed: int,
    share_missed: float = config.UNREACHABLE_SHARE,
    earlier_blocks: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the investigations and the blocks that one day's alerts lead to.

    Args:
        day: The day of the alerts.
        alerts: The day's alerted cards, with a `card_id` column.
        transactions: Columns `txn_id`, `card_id` and `event_time_millis`.
        ground_truth: Columns `txn_id` and `is_fraud`. Only the rows of the reached cards' recent
            transactions are used.
        seed: The seed of the day's draw of reached cardholders.
        share_missed: The share of cardholders that are not reached.
        earlier_blocks: The blocks of earlier days, with `card_id` and `blocked_at_millis`.

    Returns:
        The investigations, with columns `txn_id`, `card_id`, `day`, `investigated_at_millis` and
        `outcome` (`fraud` or `genuine`), one for each recent transaction of each reached card, and the
        blocks, with `card_id`, `day` and `blocked_at_millis`, one for each reached card with a fraud.
    """
    cards = reached(list(alerts["card_id"]), seed, share_missed)
    end = config.START_MS + (day + 1) * config.DAY_MS
    start = end - config.INVESTIGATION_DAYS * config.DAY_MS
    recent = transactions[
        transactions["card_id"].isin(cards)
        & (transactions["event_time_millis"] >= start)
        & (transactions["event_time_millis"] < end)
    ][["txn_id", "card_id", "event_time_millis"]].merge(
        ground_truth[["txn_id", "is_fraud"]], on="txn_id"
    )
    at = investigated_at(day)
    investigations = pd.DataFrame(
        {
            "txn_id": recent["txn_id"],
            "card_id": recent["card_id"],
            "day": day,
            "investigated_at_millis": at,
            "outcome": np.where(recent["is_fraud"] == 1, "fraud", "genuine"),
        }
    )
    frauds = recent[recent["is_fraud"] == 1]
    last_block = (
        pd.Series(dtype=float)
        if earlier_blocks is None or earlier_blocks.empty
        else earlier_blocks.groupby("card_id")["blocked_at_millis"].max()
    )
    # A fraud counts for a new block when no earlier block of the card has covered it, which is when
    # it came after that block ended.
    free_from = frauds["card_id"].map(last_block) + config.REISSUE_DAYS * config.DAY_MS
    new = frauds[free_from.isna() | (frauds["event_time_millis"] >= free_from)]
    compromised = sorted(set(new["card_id"]))
    blocks = pd.DataFrame({"card_id": compromised, "day": day, "blocked_at_millis": at})
    return investigations, blocks
