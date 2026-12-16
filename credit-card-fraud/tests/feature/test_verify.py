"""The comparison that checks Flink's features against DuckDB's."""

import pandas as pd
from ccfraud.feature import verify

T0 = pd.Timestamp("2026-12-01")


def one_row(**override) -> pd.DataFrame:
    row: dict[str, object] = dict.fromkeys(verify.COLUMNS, 1.0)
    row["txn_id"] = "a"
    return pd.DataFrame([{**row, **override}])


def test_equal_features_differ_nowhere_and_a_changed_one_is_named():
    assert verify.differences(one_row(), one_row(), ["txn_id"]).empty
    found = verify.differences(one_row(), one_row(sum_1h=2.0), ["txn_id"])
    assert found["feature"].tolist() == ["sum_1h"]


def test_a_sum_added_in_another_order_is_within_the_tolerance():
    near = one_row(sum_7d=1.0 + 1e-12)
    assert verify.differences(one_row(), near, ["txn_id"]).empty


def test_a_row_that_one_side_lacks_is_reported_as_missing():
    found = verify.differences(one_row(), one_row().assign(txn_id="b"), ["txn_id"])
    assert sorted(found["txn_id"]) == ["a", "b"]
    assert set(found["feature"]) == {"missing"}


def test_an_expected_row_the_job_did_not_write_is_missing_unless_the_watermark_still_holds_it():
    expected = pd.concat(
        [
            one_row(txn_id="a", event_time=T0),
            one_row(txn_id="b", event_time=T0 + pd.Timedelta(1, unit="min")),
            one_row(txn_id="c", event_time=T0 + pd.Timedelta(2, unit="min")),
        ]
    )
    due = verify.due_rows(expected, T0 + pd.Timedelta(2, unit="min"))
    assert sorted(due["txn_id"]) == ["a", "b"]
    written = one_row(txn_id="a")
    found = verify.differences(due[["txn_id", *verify.COLUMNS]], written, ["txn_id"])
    assert found["txn_id"].tolist() == ["b"]


def test_a_card_with_a_late_transaction_is_left_out_of_the_comparison():
    transactions = pd.DataFrame(
        {
            "card_id": ["c1", "c1", "c2"],
            "event_time": [T0, T0, T0],
            "ingest_time": [T0, T0 + pd.Timedelta(3, unit="h"), T0],
        }
    )
    assert verify.punctual_cards(transactions) == ["c2"]
