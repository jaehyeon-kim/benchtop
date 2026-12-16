import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.serving import model as serving

RULES = {
    "id": "2",
    "blocking": [
        {"id": "big", "when": "amount >= 1500"},
        {"id": "online_big", "when": "amount >= 1000 and card_present == 0"},
    ],
    "scoring": [
        {"id": "fast", "when": "distance_km >= 1000", "score": 0.9},
        {"id": "burst", "when": "count_10m >= 4 and card_present == 0", "score": 0.7},
    ],
}


def test_the_newest_version_is_the_default_and_an_unknown_one_is_refused():
    versions = [{"id": "1"}, {"id": "2"}]
    assert serving.rules_of(versions, None)["id"] == "2"
    assert serving.rules_of(versions, "latest")["id"] == "2"
    assert serving.rules_of(versions, "1")["id"] == "1"
    with pytest.raises(ValueError):
        serving.rules_of(versions, "9")


def test_a_request_gets_the_first_blocking_rule_it_matches_and_none_otherwise():
    request = pd.DataFrame(
        {
            "amount": [20.0, 1600.0, 1200.0, 1200.0],
            "card_present": [True, True, False, True],
        }
    )
    assert serving.blocking_hits(request, RULES).tolist() == [
        "",
        "big",
        "online_big",
        "",
    ]


def test_a_row_gets_the_highest_score_of_the_rules_it_matches():
    features = pd.DataFrame(
        {
            "distance_km": [5.0, 2000.0, 2000.0],
            "count_10m": [1, 5, 1],
            "card_present": [True, False, True],
        }
    )
    score, rule = serving.scoring_rules(features, RULES)
    assert score.tolist() == [0.0, 0.9, 0.9]
    assert rule == ["", "fast", "fast"]
    only_burst = serving.scoring_rules(features.assign(distance_km=5.0), RULES)
    assert only_burst[0].tolist() == [0.0, 0.7, 0.0]


def test_the_shipped_rules_file_has_versions_with_both_layers():
    versions = serving.load_rules(str(config.RULES_FILE))
    newest = serving.rules_of(versions, None)
    assert newest["blocking"] and newest["scoring"]
    assert all(0 < rule["score"] <= 1 for rule in newest["scoring"])
