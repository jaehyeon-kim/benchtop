from types import SimpleNamespace

import pandas as pd
from ccfraud.core import config
from ccfraud.feedback import daily
from ccfraud.stores import iceberg
from ccfraud.training import registry, shadow

DAY = config.DAY_MS


def scores() -> pd.DataFrame:
    """Two days with three cards each. The champion ranks C1 and C2 first on both days, the challenger C3 and C1."""
    stamps = [config.START_MS + hours * 3_600_000 for hours in (1, 1, 1, 25, 25, 25)]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(stamps, unit="ms"),
            "txn_id": ["a", "b", "c", "d", "e", "f"],
            "card_id": ["C1", "C2", "C3", "C1", "C2", "C3"],
            "decision": "scored",
            "risk": [0.9, 0.8, 0.1, 0.9, 0.8, 0.1],
            "challenger_risk": [0.5, 0.1, 0.9, 0.5, 0.1, 0.9],
        }
    )


def feedback(card_known_at: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "txn_id": ["c", "f"],
            "card_id": ["C3", "C3"],
            "known_at_millis": [card_known_at] * 2,
        }
    )


def test_each_model_is_measured_on_the_same_days_with_the_feedback_known_at_the_time(
    monkeypatch,
):
    monkeypatch.setattr(config, "CARDS_PER_DAY", 1)
    result = shadow.compare(
        scores(), feedback(config.START_MS + 3 * DAY), 0, 2, config.START_MS + 4 * DAY
    )
    # C3 is the compromised card. The challenger ranks it first on both days and finds it on day 0. The
    # card is then blocked, so on day 1 its top card is C1, which is genuine: 1.0 on day 0, 0.0 on day 1.
    assert result["challenger_cp"] == 0.5 and result["champion_cp"] == 0.0
    assert result["rows"] == 6.0


def test_feedback_that_arrives_after_the_comparison_is_not_used(monkeypatch):
    monkeypatch.setattr(config, "CARDS_PER_DAY", 1)
    result = shadow.compare(
        scores(), feedback(config.START_MS + 9 * DAY), 0, 2, config.START_MS + 4 * DAY
    )
    assert result["challenger_cp"] == 0.0 and result["challenger_ap"] == 0.0


def test_a_declined_transaction_is_not_compared():
    declined = scores().assign(decision=["declined"] + ["scored"] * 5)
    result = shadow.compare(
        declined, feedback(config.START_MS + 3 * DAY), 0, 2, config.START_MS + 4 * DAY
    )
    assert result["rows"] == 5.0


def test_the_challenger_is_better_when_it_ranks_no_worse_and_not_much_lower_on_average_precision():
    ahead = {
        "champion_cp": 0.3,
        "challenger_cp": 0.4,
        "champion_ap": 0.5,
        "challenger_ap": 0.49,
    }
    assert shadow.better(ahead).passed
    behind = {**ahead, "challenger_cp": 0.2}
    assert not shadow.better(behind).passed
    worse_ap = {**ahead, "challenger_ap": 0.3}
    assert not shadow.better(worse_ap).passed


def settle_with(monkeypatch, challenger_version: str, scored_by: str):
    """Runs `settle` on the two days of `scores()`, scored by a challenger of version `scored_by`, with the alias on `challenger_version`."""
    promoted = []
    aliases = {
        config.CHAMPION_ALIAS: SimpleNamespace(version="1"),
        config.CHALLENGER_ALIAS: SimpleNamespace(version=challenger_version),
    }
    monkeypatch.setattr(config, "CARDS_PER_DAY", 1)
    monkeypatch.setattr(registry, "alias_version", aliases.get)
    monkeypatch.setattr(registry, "promote_challenger", lambda: promoted.append(True))
    monkeypatch.setattr(
        iceberg, "read", lambda name: scores().assign(challenger_version=scored_by)
    )
    monkeypatch.setattr(
        daily, "disputes_until", lambda at: feedback(config.START_MS + 3 * DAY)
    )
    return shadow.settle(2), promoted


def test_a_challenger_that_scored_the_week_is_promoted_when_it_is_better(monkeypatch):
    result, promoted = settle_with(monkeypatch, "2", "2")
    assert result["promoted"] and promoted == [True]


def test_a_challenger_that_scored_none_of_the_week_is_not_promoted(monkeypatch):
    # The rows of the week belong to version 2, the alias is on version 3.
    result, promoted = settle_with(monkeypatch, "3", "2")
    assert result is None and promoted == []
