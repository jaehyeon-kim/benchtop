"""The Handbook's top-k measure: card precision at k, the daily share of compromised cards among the k riskiest.

The Handbook (Chapter 4, Top-k based measures) ranks the cards of each day by their highest score,
because investigators check a fixed number of cards a day, and counts how many of the top k are really
compromised. A card that was found compromised is blocked, so the Handbook removes it from the days that
follow: it can no longer be a fraud that a later day detects. Here the block lasts
`config.REISSUE_DAYS`, after which the reissued card counts again. Average precision and AUC ROC come
from scikit-learn.
"""

from dataclasses import dataclass

import pandas as pd

from ccfraud.core import config


@dataclass(frozen=True)
class _Day:
    """What one day's top k found.

    Attributes:
        cards: The cards of the day that were not blocked.
        top: How many of them are in the top k.
        found: How many of the top k are compromised.
        compromised: How many of the day's cards are compromised.
    """

    cards: int
    top: int
    found: int
    compromised: int


def _by_day(
    frame: pd.DataFrame, k: int, reissue_days: float = config.REISSUE_DAYS
) -> dict[int, _Day]:
    """Returns each day's top-k result, with the cards found on earlier days removed while they are blocked.

    A card that is in a day's top k and compromised is blocked from the next day for `reissue_days`.
    It is left out of those days, and counts again after them.

    Args:
        frame: Columns `day`, `card_id`, `score` and `is_fraud`, one row for each transaction.
        k: The number of cards the investigators check a day.
        reissue_days: How many days a found card stays blocked.
    """
    table = (
        frame.groupby(["day", "card_id"])
        .agg(score=("score", "max"), fraud=("is_fraud", "max"))
        .reset_index()
    )
    found_on: dict[str, int] = {}
    result: dict[int, _Day] = {}
    for day, cards in table.groupby("day"):
        blocked = {
            card for card, seen in found_on.items() if 0 < day - seen <= reissue_days
        }
        open_cards = cards[~cards["card_id"].isin(blocked)]
        ranked = open_cards.sort_values(
            ["score", "card_id"], ascending=[False, True]
        ).head(k)
        for card in ranked.loc[ranked["fraud"] == 1, "card_id"]:
            found_on[card] = int(day)
        result[int(day)] = _Day(
            len(open_cards),
            len(ranked),
            int(ranked["fraud"].sum()),
            int(open_cards["fraud"].sum()),
        )
    return result


def daily_card_precision(
    frame: pd.DataFrame, k: int, reissue_days: float = config.REISSUE_DAYS
) -> pd.Series:
    """Returns each day's card precision at k: the share of compromised cards among its k highest scores.

    Ties in the score are broken by card id, so the same scores give the same result. A day with
    fewer than k cards uses the cards it has.

    Args:
        frame: Columns `day`, `card_id`, `score` and `is_fraud`, one row for each transaction.
        k: The number of cards the investigators check a day.
        reissue_days: How many days a card that a day's top k found stays out of the days that follow.

    Returns:
        The precision of each day, indexed by day.
    """
    days = _by_day(frame, k, reissue_days)
    return pd.Series(
        {day: result.found / result.top for day, result in days.items() if result.top}
    ).astype(float)


def alert_recall(
    frame: pd.DataFrame, k: int, reissue_days: float = config.REISSUE_DAYS
) -> float | None:
    """Returns the share of the compromised cards of a day that are among its k highest scores, over the days.

    Args:
        frame: Columns `day`, `card_id`, `score` and `is_fraud`, one row for each transaction.
        k: The number of cards the investigators check a day.
        reissue_days: How many days a card that a day's top k found stays out of the days that follow.

    Returns:
        The total of compromised cards in the top k over the total of compromised cards, or None when
        no card is compromised.
    """
    days = _by_day(frame, k, reissue_days).values()
    total = sum(result.compromised for result in days)
    return sum(result.found for result in days) / total if total else None


def card_precision_at_k(
    frame: pd.DataFrame, k: int, reissue_days: float = config.REISSUE_DAYS
) -> float:
    """Returns the mean over the days of the daily card precision at k, or 0 for a frame with no cards.

    Args:
        frame: Scored rows with `day`, `card_id`, `score` and the label `is_fraud`.
        k: How many cards a day the investigators can call.
        reissue_days: How many days a card that a day's top k found stays out of the days that follow.
    """
    daily = daily_card_precision(frame, k, reissue_days)
    return float(daily.mean()) if len(daily) else 0.0
