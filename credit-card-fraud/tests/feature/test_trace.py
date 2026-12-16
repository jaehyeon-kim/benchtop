"""The crafted trace: its transactions, its rewritten SQL and its expected features."""

import pytest
from ccfraud.feature import trace
from ccfraud.stores import flink

DDL = (flink.SQL_DIR / "00-ddl.sql").read_text()
JOB = (flink.SQL_DIR / "01-features.sql").read_text()


def test_the_rows_are_in_arrival_order_and_only_three_arrive_late():
    rows = trace.cases()
    arrivals = [row["ingest_time_millis"] for row in rows]
    assert arrivals == sorted(arrivals)
    assert trace.late_ids(rows) == {"LA-late", "LB-late", "LC-late"}


def test_each_window_card_has_a_transaction_exactly_one_window_before_the_last_and_one_ms_more():
    rows = {row["txn_id"]: row["event_time_millis"] for row in trace.cases()}
    for suffix, size in trace.WINDOW_MS.items():
        last = rows[f"W{suffix}-last"]
        assert rows[f"W{suffix}-edge"] == last - size
        assert rows[f"W{suffix}-out"] == last - size - 1


def test_render_changes_the_topic_tables_job_and_push_url_and_nothing_else_named_ccfraud():
    ddl, job = trace.render(DDL, JOB, "http://host.docker.internal:1/push")
    assert "'ccfraud.trace'" in ddl
    assert "ice.ccfraud.trace_transactions" in ddl + job
    assert "ice.ccfraud.trace_card_windows" in ddl + job
    assert "'ccfraud-trace'" in job
    assert "feast-serve" not in ddl + job
    assert "ice.ccfraud.transactions" not in ddl + job
    assert "ice.ccfraud.card_windows" not in ddl + job


def test_render_refuses_sql_it_cannot_redirect():
    with pytest.raises(ValueError, match="neither SQL file"):
        trace.render("", "", "http://x/push")


def test_expected_has_no_row_for_a_late_transaction_or_the_last_one():
    want = trace.expected(trace.cases()).set_index("txn_id")
    assert not {"LA-late", "LB-late", "LC-late", "FLUSH-2"} & set(want.index)
    assert len(want) == 27


def test_a_late_row_that_joins_adds_to_the_sums_but_not_to_time_or_distance():
    want = trace.expected(trace.cases()).set_index("txn_id")
    assert want.loc["LA-2", "count_1h"] == 3
    assert want.loc["LB-2", "count_1h"] == 2
    assert want.loc["LA-2", "time_since_last_trans"] == 3600
