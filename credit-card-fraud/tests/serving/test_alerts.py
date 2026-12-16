"""The daily alerts: the k cards with the highest risk, one row for each card."""

import pandas as pd
from ccfraud.core import config
from ccfraud.serving import alerts


def scores() -> pd.DataFrame:
    start = pd.Timestamp(config.START_MS * 1_000_000)
    rows = [
        # card, hours after the start of day 3, risk, decision
        ("C1", 1, 0.2, "scored"),
        ("C1", 5, 0.9, "scored"),
        ("C2", 2, 0.8, "scored"),
        ("C3", 3, 0.95, "declined"),
        ("C4", 4, 0.8, "scored"),
        ("C5", 30, 0.99, "scored"),
    ]
    frame = pd.DataFrame(rows, columns=["card_id", "hours", "risk", "decision"])
    seconds = (72 + frame["hours"]) * 3600
    frame["timestamp"] = start + pd.to_timedelta(seconds, unit="s")
    frame["txn_id"] = [f"T{n}" for n in range(len(frame))]
    for name in alerts.DETAILS:
        if name not in frame:
            frame[name] = None
    return frame


def test_the_alerts_are_the_k_riskiest_cards_of_the_day_each_with_its_riskiest_transaction():
    out = alerts.rank_cards(scores(), day=3, k=2)
    assert out["card_id"].tolist() == ["C1", "C2"]
    assert out["txn_id"].tolist() == ["T1", "T2"]
    assert out["rank"].tolist() == [1, 2]
    assert (out["day"] == 3).all()


def test_a_card_with_no_risk_is_not_alerted_even_when_there_are_fewer_than_k_risky_cards():
    quiet = scores().assign(risk=[0.0, 0.0, 0.8, 0.95, 0.0, 0.99])
    out = alerts.rank_cards(quiet, day=3, k=10)
    assert out["card_id"].tolist() == ["C2"]


def test_a_declined_transaction_and_another_days_transaction_are_not_ranked():
    out = alerts.rank_cards(scores(), day=3, k=10)
    assert set(out["card_id"]) == {"C1", "C2", "C4"}


def test_a_tie_in_the_risk_goes_to_the_lower_card_id():
    out = alerts.rank_cards(scores(), day=3, k=3)
    assert out["card_id"].tolist() == ["C1", "C2", "C4"]
