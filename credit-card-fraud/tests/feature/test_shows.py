import pandas as pd
from ccfraud.core import config
from ccfraud.feature import shows

DAY = config.DAY_MS


def risk_rows(rises_on: dict[str, int]) -> pd.DataFrame:
    """Returns a risk row for each merchant on days 0 to 3, positive from the day given for the merchant."""
    rows = []
    for merchant, day_up in rises_on.items():
        for day in range(4):
            rows.append(
                {
                    "merchant_id": merchant,
                    "timestamp": pd.to_datetime(config.START_MS + day * DAY, unit="ms"),
                    "risk_1d": 0.5 if day >= day_up else 0.0,
                    "risk_7d": 0.0,
                    "risk_30d": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_a_risk_that_rises_before_the_first_feedback_is_counted_as_a_leak():
    # M1 rises on day 2, the day its first feedback is known. M2 rises on day 1, a day before its
    # feedback, which is a leak.
    feedback = pd.DataFrame(
        {
            "merchant_id": ["M1", "M2"],
            "known_at_millis": [config.START_MS + 2 * DAY, config.START_MS + 2 * DAY],
        }
    )
    leaked, rose = shows.merchant_risk_rises(
        risk_rows({"M1": 2, "M2": 1}), feedback, {"M1"}
    )
    assert leaked == 1 and rose == 1


def test_a_measure_outside_its_allowed_difference_is_reported():
    measures = [("a", 1.0, 1.0, 0.1), ("b", 1.5, 1.0, 0.1), ("c", 2.0, 0.0, 0.0)]
    assert shows.failed(measures) == ["b", "c"]


def test_the_credentials_share_counts_online_purchases_between_the_cards_frauds():
    truth = pd.DataFrame(
        {
            "txn_id": ["a", "b", "c", "d", "e"],
            "card_id": ["C1"] * 5,
            "event_time_millis": [1, 2, 3, 4, 5],
            "fraud_kind": ["credentials", "none", "none", "credentials", "none"],
        }
    )
    transactions = truth.drop(columns="fraud_kind").assign(
        card_present=[False, False, True, False, False]
    )
    # Online between times 1 and 4: a (fraud), b and d (fraud). The purchase at 5 is after the last.
    assert abs(shows.credentials_online_share(truth, transactions) - 2 / 3) < 1e-9
