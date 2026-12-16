import pandas as pd
from ccfraud.core import config
from ccfraud.feature_repo import definitions
from ccfraud.training import dataset

CUTOFF_DAY = 14
SNAPSHOTS = {name: 1 for name in dataset.TABLES}


def at(day: float) -> pd.Timestamp:
    return pd.Timestamp(config.START_MS + int(day * config.DAY_MS), unit="ms", tz="UTC")


def millis(day: float) -> int:
    return config.START_MS + int(day * config.DAY_MS)


def tables(monkeypatch):
    """Serves small tables in place of Iceberg.

    Cutoff day 14 makes the delay block days 7 to 13, so the training set is days 0 to 6. C2 is
    blocked from day 4, and `big` is over the blocking rule's amount.
    """
    rows = [
        ("a", "C1", 0, 20.0),
        ("b", "C1", 3, 20.0),
        ("c", "C1", 6, 20.0),
        ("delay", "C1", 8, 20.0),
        ("before", "C2", 2, 20.0),
        ("after_block", "C2", 5, 20.0),
        ("big", "C3", 1, 5000.0),
    ]
    transactions = pd.DataFrame(
        {
            "txn_id": [r[0] for r in rows],
            "card_id": [r[1] for r in rows],
            "merchant_id": "M1",
            "amount": [r[3] for r in rows],
            "card_present": True,
            "event_time": [at(r[2]) for r in rows],
            "ingest_time": [at(r[2]) for r in rows],
        }
    )
    served = {
        "transactions": transactions,
        "blocks": pd.DataFrame(
            {"card_id": ["C2", "C1"], "blocked_at_millis": [millis(4), millis(20)]}
        ),
        "disputes": pd.DataFrame(
            {
                "txn_id": ["b", "c"],
                "card_id": ["C1", "C1"],
                # The dispute of `c` arrives after the cutoff.
                "dispute_time_millis": [millis(10), millis(20)],
            }
        ),
        "investigations": pd.DataFrame(
            columns=["txn_id", "card_id", "investigated_at_millis", "outcome"]
        ),
    }
    monkeypatch.setattr(
        dataset.iceberg, "read", lambda name, *args, **kwargs: served[name].copy()
    )


def test_the_set_leaves_out_the_delay_block_a_blocked_cards_later_transactions_and_blocked_amounts(
    monkeypatch,
):
    tables(monkeypatch)
    tset = dataset.entity_frame(CUTOFF_DAY, SNAPSHOTS)
    # `delay` is in the delay block, `after_block` came after C2's block, `big` is over the amount limit.
    # C1's block is on day 20, after the cutoff, so the system did not know it.
    assert tset.frame["txn_id"].tolist() == ["a", "before", "b", "c"]


def test_a_label_is_the_feedback_known_at_the_cutoff_and_not_later(monkeypatch):
    tables(monkeypatch)
    tset = dataset.entity_frame(CUTOFF_DAY, SNAPSHOTS)
    labels = tset.labels(tset.frame)
    assert dict(zip(tset.frame["txn_id"], labels)) == {
        "a": 0,
        "before": 0,
        "b": 1,
        "c": 0,
    }
    assert tset.labels(tset.frame, millis(25)).sum() == 2


def test_features_are_read_as_of_the_event_time_and_never_later(monkeypatch):
    tables(monkeypatch)
    frame = dataset.entity_frame(CUTOFF_DAY, SNAPSHOTS).frame
    assert (frame["event_time"] == frame[config.EVENT_COLUMN]).all()


def test_days_selects_a_block_of_event_days(monkeypatch):
    tables(monkeypatch)
    tset = dataset.entity_frame(CUTOFF_DAY, SNAPSHOTS)
    assert tset.days(2, 4)["txn_id"].tolist() == ["before", "b"]


def test_the_feature_service_is_the_one_the_definitions_declare():
    # The definitions file is loaded by the feature server without this package, so it holds the name itself.
    assert definitions.fraud_v1.name == config.FEATURE_SERVICE


def test_the_server_reads_every_feature_of_the_service_windows_and_context_included():
    served = dataset.references()
    assert served["risk_7d"] == "merchant_risk:risk_7d"
    assert served["sum_7d"] == "card_windows:sum_7d"
    assert served["amount_ratio"] == "request_context:amount_ratio"
    assert dataset.model_columns(["sum_7d"]) == [
        "amount",
        "card_present",
        "hour",
        "sum_7d",
    ]
