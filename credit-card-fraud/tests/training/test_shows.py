import pandas as pd
from ccfraud.core import config
from ccfraud.training import shows

HOUR = 3_600_000


def test_a_version_is_scored_on_the_days_it_was_champion_and_the_days_it_was_challenger(
    monkeypatch,
):
    monkeypatch.setattr(config, "CARDS_PER_DAY", 1)
    # Day 0: v1 is the champion. Day 1: v1 is the challenger. Both days v1 ranks the fraud card first.
    stamps = pd.to_datetime(
        [config.START_MS + HOUR] * 2 + [config.START_MS + 25 * HOUR] * 2, unit="ms"
    )
    scores = pd.DataFrame(
        {
            "timestamp": stamps,
            "txn_id": ["a", "b", "c", "d"],
            "card_id": ["C1", "C2", "C1", "C2"],
            "decision": "scored",
            "champion_version": ["1", "1", "2", "2"],
            "challenger_version": [None, None, "1", "1"],
            "model_score": [0.9, 0.1, 0.1, 0.9],
            "challenger_score": [None, None, 0.9, 0.1],
        }
    )
    truth = pd.DataFrame({"txn_id": list("abcd"), "is_fraud": [1, 0, 1, 0]})
    ap, cp, days = shows.following_block_score(scores, truth, "1", 0, 2)
    assert ap == 1.0 and days == 2
    # C1 is found on day 0 and blocked on day 1, so day 1's top card is C2, which is genuine.
    assert cp == 0.5
    assert shows.following_block_score(scores, truth, "9", 0, 2)[2] == 0


def test_the_versions_where_calibration_did_not_help_are_named():
    versions = [("1", 0.0040, 0.0036), ("2", 0.0140, 0.0144), ("3", 0.0186, 0.0184)]
    assert shows.calibration_changes(versions) == ["version 2 (0.0140 to 0.0144)"]
