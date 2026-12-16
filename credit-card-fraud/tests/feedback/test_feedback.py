"""Feedback: what is known and when, the merchant risk, the investigators' day and the card precision."""

import numpy as np
import pandas as pd
import pytest
from ccfraud.core import config, metrics
from ccfraud.feedback import investigate, known, merchant_risk

DAY = config.DAY_MS
START = config.START_MS


def disputes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "txn_id": ["T1", "T2"],
            "card_id": ["C1", "C2"],
            "dispute_time_millis": [START + 5 * DAY, START + 9 * DAY],
        }
    )


def investigations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "txn_id": ["T1", "T3", "T4"],
            "card_id": ["C1", "C3", "C3"],
            "investigated_at_millis": [
                START + 3 * DAY,
                START + 4 * DAY,
                START + 4 * DAY,
            ],
            "outcome": ["fraud", "fraud", "genuine"],
        }
    )


def test_a_fraud_is_known_from_the_first_feedback_about_it():
    feedback = known.fraud_feedback(disputes(), investigations())
    by_id = feedback.set_index("txn_id")["known_at_millis"]
    assert by_id["T1"] == START + 3 * DAY
    assert set(feedback["txn_id"]) == {"T1", "T2", "T3"}


def test_a_label_uses_only_the_feedback_that_arrived_by_the_cutoff():
    feedback = known.fraud_feedback(disputes(), investigations())
    transactions = pd.DataFrame({"txn_id": ["T1", "T2", "T3", "T4"]})
    labels = known.label(transactions, feedback, START + 4 * DAY)
    assert labels.tolist() == [1, 0, 1, 0]


def transactions_of_a_merchant() -> pd.DataFrame:
    days = [1, 2, 3, 4, 20]
    return pd.DataFrame(
        {
            "txn_id": [f"T{n}" for n in range(1, 6)],
            "merchant_id": ["M1"] * 5,
            "event_time_millis": [START + d * DAY for d in days],
        }
    )


def test_a_merchant_s_risk_rises_only_after_its_first_feedback_is_known():
    feedback = pd.DataFrame(
        {"txn_id": ["T2"], "card_id": ["C1"], "known_at_millis": [START + 12 * DAY]}
    )
    transactions = transactions_of_a_merchant()
    before = merchant_risk.merchant_risk(
        transactions, feedback, ["M1", "M2"], START + 11 * DAY
    ).set_index("merchant_id")
    after = merchant_risk.merchant_risk(
        transactions, feedback, ["M1", "M2"], START + 12 * DAY
    ).set_index("merchant_id")
    assert before.loc["M1", "risk_7d"] == 0
    assert after.loc["M1", "risk_7d"] > 0


def test_the_windows_end_one_delay_period_before_the_row_and_an_unseen_merchant_has_zeros():
    feedback = pd.DataFrame(columns=["txn_id", "card_id", "known_at_millis"])
    rows = merchant_risk.merchant_risk(
        transactions_of_a_merchant(), feedback, ["M1", "M2"], START + 11 * DAY
    ).set_index("merchant_id")
    # The window ends at day 4, so the transactions of days 1 to 4 are in the 7-day window.
    assert rows.loc["M1", "nb_tx_7d"] == 4
    assert rows.loc["M1", "nb_tx_1d"] == 1
    assert rows.loc["M2", merchant_risk.COLUMNS].tolist() == [0] * 6
    assert (rows["timestamp"] == pd.Timestamp(START + 11 * DAY, unit="ms")).all()


def test_the_cardholders_missed_are_the_same_on_a_second_run_and_about_the_share_set():
    cards = [f"C{n}" for n in range(2000)]
    first = investigate.reached(cards, seed=3, share_missed=0.2)
    assert first == investigate.reached(cards, seed=3, share_missed=0.2)
    assert len(first) / len(cards) == pytest.approx(0.8, abs=0.03)


def test_an_investigation_covers_a_reached_cards_recent_transactions_and_blocks_a_compromised_card():
    day = 5
    end = START + (day + 1) * DAY
    transactions = pd.DataFrame(
        {
            "txn_id": ["T1", "T2", "T3", "T4"],
            "card_id": ["C1", "C1", "C1", "C2"],
            "event_time_millis": [
                end - 4 * DAY,
                end - 2 * DAY,
                end - DAY // 2,
                end - 1000,
            ],
        }
    )
    truth = pd.DataFrame({"txn_id": ["T1", "T2", "T3", "T4"], "is_fraud": [1, 0, 1, 0]})
    alerts = pd.DataFrame({"card_id": ["C1", "C2"]})
    investigations, blocks = investigate.investigate_day(
        day, alerts, transactions, truth, seed=1, share_missed=0.0
    )
    outcomes = investigations.set_index("txn_id")["outcome"]
    # T1 is older than the three days an investigation covers.
    assert outcomes.to_dict() == {"T2": "genuine", "T3": "fraud", "T4": "genuine"}
    assert blocks["card_id"].tolist() == ["C1"]
    assert (
        investigations["investigated_at_millis"] == investigate.investigated_at(day)
    ).all()
    none_reached, no_blocks = investigate.investigate_day(
        day, alerts, transactions, truth, seed=1, share_missed=1.0
    )
    assert none_reached.empty and no_blocks.empty


def test_a_second_investigation_of_the_same_frauds_does_not_block_the_card_again():
    day = 5
    end = START + (day + 1) * DAY
    transactions = pd.DataFrame(
        {"txn_id": ["T1"], "card_id": ["C1"], "event_time_millis": [end - DAY]}
    )
    truth = pd.DataFrame({"txn_id": ["T1"], "is_fraud": [1]})
    alerts = pd.DataFrame({"card_id": ["C1"]})
    # C1 was blocked on the day before, for the fraud that this investigation covers again.
    earlier = pd.DataFrame(
        {"card_id": ["C1"], "blocked_at_millis": [investigate.investigated_at(day - 1)]}
    )
    _, repeat = investigate.investigate_day(
        day,
        alerts,
        transactions,
        truth,
        seed=1,
        share_missed=0.0,
        earlier_blocks=earlier,
    )
    assert repeat.empty
    # A fraud after that block has ended blocks the card again.
    later = transactions.assign(
        event_time_millis=[
            investigate.investigated_at(day - 1) + config.REISSUE_DAYS * DAY + 1
        ]
    )
    _, again = investigate.investigate_day(
        day + 4, alerts, later, truth, seed=1, share_missed=0.0, earlier_blocks=earlier
    )
    assert again["card_id"].tolist() == ["C1"]


def test_card_precision_at_k_ranks_cards_by_their_highest_score_each_day_and_counts_the_frauds():
    # Day 0: C1 and C2 score highest, and C1 is a fraud. Day 1: the top card C3 is genuine.
    frame = pd.DataFrame(
        {
            "day": [0, 0, 0, 0, 1, 1],
            "card_id": ["C1", "C1", "C2", "C3", "C3", "C4"],
            "score": [0.9, 0.2, 0.8, 0.1, 0.7, 0.6],
            "is_fraud": [1, 0, 0, 0, 0, 1],
        }
    )
    daily = metrics.daily_card_precision(frame, k=2)
    assert daily.to_dict() == {0: 0.5, 1: 0.5}
    assert metrics.card_precision_at_k(frame, k=1) == pytest.approx(0.5)
    assert metrics.card_precision_at_k(frame.iloc[:0], 2) == 0.0


def always_found_card() -> pd.DataFrame:
    # C1 is the top card of every day and compromised on each of 5 days. C2 is genuine.
    return pd.DataFrame(
        {
            "day": [d for d in range(5) for _ in range(2)],
            "card_id": ["C1", "C2"] * 5,
            "score": [0.9, 0.1] * 5,
            "is_fraud": [1, 0] * 5,
        }
    )


def test_a_card_found_in_the_top_k_is_left_out_of_the_next_days_until_it_is_reissued():
    frame = always_found_card()
    # Found on day 0, blocked on days 1 to 3 (the top card is then C2, genuine), found again on day 4.
    daily = metrics.daily_card_precision(frame, 1, reissue_days=3)
    assert daily.to_dict() == {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0}
    assert metrics.card_precision_at_k(frame, 1, reissue_days=3) == pytest.approx(0.4)
    # With no block, as for the live scores that already leave out the declined cards, every day counts.
    assert metrics.card_precision_at_k(frame, 1, reissue_days=0) == pytest.approx(1.0)


def test_a_compromised_card_outside_the_top_k_is_not_blocked_by_the_measure():
    frame = pd.DataFrame(
        {
            "day": [0, 0, 1, 1],
            "card_id": ["C1", "C2", "C1", "C2"],
            "score": [0.1, 0.9, 0.1, 0.9],
            "is_fraud": [1, 0, 1, 0],
        }
    )
    # C1 is never in the top 1, so it is never found and stays in every day.
    assert metrics.alert_recall(frame, 1) == 0.0
    assert metrics.alert_recall(frame, 2) == pytest.approx(1.0)


def test_alert_recall_is_the_share_of_the_compromised_cards_that_are_in_the_top_k():
    # Compromised cards: C1 and C4 on day 0, C5 on day 1. The top card of day 0 is C1, of day 1 is C3.
    frame = pd.DataFrame(
        {
            "day": [0, 0, 0, 1, 1],
            "card_id": ["C1", "C2", "C4", "C3", "C5"],
            "score": [0.9, 0.5, 0.1, 0.8, 0.2],
            "is_fraud": [1, 0, 1, 0, 1],
        }
    )
    assert metrics.alert_recall(frame, k=1) == pytest.approx(1 / 3)
    assert metrics.alert_recall(frame.assign(is_fraud=0), k=1) is None


def test_a_tie_in_the_score_is_broken_by_the_card_id():
    frame = pd.DataFrame(
        {
            "day": [0, 0],
            "card_id": ["C2", "C1"],
            "score": [0.5, 0.5],
            "is_fraud": [0, 1],
        }
    )
    assert metrics.daily_card_precision(frame, 1).to_dict() == {0: 1.0}
    assert np.isclose(metrics.card_precision_at_k(frame, 2), 0.5)
