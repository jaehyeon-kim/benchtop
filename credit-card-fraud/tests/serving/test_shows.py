import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.serving import shows

HOUR = 3_600_000


def test_alerts_are_split_into_those_by_the_rules_only_the_model_only_and_both(
    monkeypatch,
):
    monkeypatch.setattr(config, "CARDS_PER_DAY", 1)
    stamp = pd.to_datetime(config.START_MS + HOUR, unit="ms")
    # One day, three cards. The model's top card is C1. C2 and C3 have a rule score.
    scored = pd.DataFrame(
        {
            "timestamp": [stamp] * 3,
            "card_id": ["C1", "C2", "C3"],
            "model_score": [0.9, 0.2, 0.1],
        }
    )
    alert_rows = pd.DataFrame(
        {
            "day": [0, 0, 0],
            "card_id": ["C1", "C2", "C3"],
            "rule_score": [0.0, 0.7, 0.9],
        }
    )
    # C1: model only. C2 and C3: rules only. Nothing is both here, so add a rule score to C1.
    assert shows.alert_sources(alert_rows, scored) == pytest.approx(
        {"rules only": 2 / 3, "model only": 1 / 3, "both": 0.0, "alerts": 3.0}
    )
    both = alert_rows.assign(rule_score=[0.7, 0.7, 0.9])
    assert shows.alert_sources(both, scored)["both"] == pytest.approx(1 / 3)
