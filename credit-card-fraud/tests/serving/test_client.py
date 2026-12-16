import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.serving import client
from ccfraud.serving import model as serving

RULES = serving.rules_of(serving.load_rules(str(config.RULES_FILE)), None)
HOUR = 3_600_000
START = config.START_MS


def transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "txn_id": ["T1", "T2", "T3", "T4"],
            "card_id": ["C1", "C2", "C3", "C1"],
            "merchant_id": "M1",
            "amount": [30.0, 5.0, 4000.0, 8.0],
            "card_present": [True, False, True, True],
            "event_time_millis": [
                START + HOUR,
                START + 2 * HOUR,
                START + 3 * HOUR,
                START + 20 * HOUR,
            ],
            "ingest_time_millis": [
                START + HOUR,
                START + 2 * HOUR,
                START + 3 * HOUR,
                START + 20 * HOUR,
            ],
            "ingest_time": pd.to_datetime(
                [START + HOUR, START + 2 * HOUR, START + 3 * HOUR, START + 20 * HOUR],
                unit="ms",
                utc=True,
            ),
        }
    )


class Histogram:
    def __init__(self):
        self.records = []

    def record(self, value, attributes):
        self.records.append(attributes["model"])


def prediction(risks: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_score": [r / 2 for r in risks],
            "rule_score": [0.0] * len(risks),
            "rule": "",
            "risk": risks,
            "rules_version": "1",
            "features": ["{}"] * len(risks),
            "driver_1": "a",
            "driver_2": "b",
            "driver_3": "c",
        }
    )


def test_a_card_is_blocked_from_the_time_of_its_block_and_a_big_amount_is_declined_by_the_rule():
    blocks = pd.DataFrame({"card_id": ["C1"], "blocked_at_millis": [START + 10 * HOUR]})
    reason = client.blocking_decisions(transactions(), blocks, RULES)
    # T1 on C1 came before the block, T3 is over the amount limit and T4 on C1 came after the block.
    assert reason.tolist() == ["", "", "amount_limit", client.BLOCKED_CARD]


def test_a_card_is_scored_again_after_the_reissue_days(monkeypatch):
    monkeypatch.setattr(client.config, "REISSUE_DAYS", 0.25)  # 6 hours
    blocks = pd.DataFrame({"card_id": ["C1"], "blocked_at_millis": [START + 18 * HOUR]})
    reason = client.blocking_decisions(transactions(), blocks, RULES)
    # T4 on C1 arrives 2 hours after the block starts and is declined. A block that began 10 hours
    # before the start ended 4 hours before the start, so T4 is scored.
    assert reason.tolist()[3] == client.BLOCKED_CARD
    early = pd.DataFrame({"card_id": ["C1"], "blocked_at_millis": [START - 10 * HOUR]})
    assert client.blocking_decisions(transactions(), early, RULES).tolist()[3] == ""


def test_the_request_has_the_keys_the_transaction_id_and_the_passed_features_only():
    request = client.request_frame(transactions().head(2))
    # The features come from the feature server, so the client sends none of them.
    assert list(request) == [
        "card_id",
        "merchant_id",
        "txn_id",
        "amount",
        "card_present",
        "event_time_millis",
    ]
    assert request["txn_id"].tolist() == ["T1", "T2"]
    assert request["card_present"].dtype == bool


class Reply:
    status_code = 200

    def __init__(self, risks: list[float]):
        self.risks = risks

    def json(self):
        return {"predictions": prediction(self.risks).to_dict("records")}


def test_the_challenger_is_logged_beside_the_champion_and_never_decides(monkeypatch):
    def post(url, json, timeout):
        # The version is a parameter of the request, so one server scores both models.
        version = json["params"]["model_version"]
        return Reply([0.9, 0.1] if version == "3" else [0.2, 0.95])

    monkeypatch.setattr(client.requests, "post", post)
    rows = transactions().head(2)
    request = client.request_frame(rows)
    histogram = Histogram()
    scored = client.scored_rows(
        rows, request, client.Models("3", "4"), "http://server", RULES, histogram
    )
    assert scored["risk"].tolist() == [0.9, 0.1]
    assert scored["challenger_risk"].tolist() == [0.2, 0.95]
    assert scored["challenger_version"].tolist() == ["4", "4"]
    assert sorted(histogram.records) == ["challenger", "champion"]


def test_with_no_champion_the_scoring_rules_alone_score_the_request(monkeypatch):
    monkeypatch.setattr(
        client.requests, "post", lambda *a, **k: pytest.fail("no server call")
    )
    rows = transactions().head(2)
    request = client.request_frame(rows)
    served = pd.DataFrame(
        {
            **{name: [1.0, 1.0] for name in config.FEATURE_COLUMNS},
            "amount_ratio": [1.0, 1.0],
            "is_night": [1, 1],
            "is_weekend": [0, 0],
        }
    )
    served["distance_km"] = [3000.0, 1.0]
    served["time_since_last_trans"] = [600, 600]
    # The rules read the features from the feature server, as the model does.
    monkeypatch.setattr(
        client.serving, "read_features", lambda frame, refs, url: served
    )
    scored = client.scored_rows(
        rows, request, client.Models(None, None), "http://server", RULES, Histogram()
    )
    assert scored["risk"].tolist() == [0.9, 0.0]
    assert scored["rule"].tolist() == ["far_and_fast", ""]
    assert (
        scored["model_score"].isna().all() and scored["champion_version"].isna().all()
    )


def test_a_declined_transaction_is_logged_with_its_reason_and_no_score():
    rows = transactions()
    reason = pd.Series(["", "", "amount_limit", client.BLOCKED_CARD])
    declined = client.declined_rows(rows[reason != ""], reason[reason != ""])
    scores = client.to_scores(rows, declined)
    assert scores["txn_id"].tolist() == ["T3", "T4"]
    assert scores["decision"].tolist() == ["declined", "declined"]
    assert scores["rule"].tolist() == ["amount_limit", client.BLOCKED_CARD]
    assert "risk" not in scores or scores["risk"].isna().all()
    assert scores["timestamp"].dt.tz is None


def test_a_challenger_that_is_the_champion_is_not_scored_twice(monkeypatch):
    versions = {"champion": "3", "challenger": "3"}
    monkeypatch.setattr(
        client.registry,
        "alias_version",
        lambda alias: (
            pd.Series({"version": versions[alias]}) if alias in versions else None
        ),
    )
    assert client.current_models(True) == client.Models("3", None)
    assert client.current_models(False) == client.Models("3", None)


def test_a_second_client_does_not_start(tmp_path):
    lock = tmp_path / "scoring.lock"
    first = client.take_lock(lock)
    assert first is not None
    assert client.take_lock(lock) is None
    first.close()
    assert client.take_lock(lock) is not None
