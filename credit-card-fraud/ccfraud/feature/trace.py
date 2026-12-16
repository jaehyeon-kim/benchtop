"""Runs the Flink job on crafted transactions that sit on the edges of its rules.

python -m ccfraud.feature.trace

The simulation rarely makes two transactions exactly 10 minutes apart. This module writes a small
topic of cards built to do so, runs the job's own SQL on it with the topic and table names
changed, and compares each output row with DuckDB. The cards are:

- `F1`: one transaction, a card's first.
- `W10m`, `W1h`, `W1d`, `W7d`: a transaction exactly one window before the last, one millisecond
  further back, and the last. The first is inside the window and the second is outside.
- `TIE`: two transactions with the same event time, then one after them.
- `LA`, `LB`, `LC`: three on-time transactions at 1, 2 and 3 hours, and one dated 90 minutes that
  reaches Kafka after the second (`LA`), after the third (`LB`) or a month later (`LC`).
- `FLUSH`: two transactions a month later, so that the watermark passes every row above.
"""

import http.server
import json
import threading
import time

import pandas as pd

from ccfraud.core import config
from ccfraud.feature import transforms, verify
from ccfraud.stores import flink, iceberg, kafka

_TOPIC = "ccfraud.trace"
_JOB = "ccfraud-trace"
_START_MS = config.START_MS
_HOUR = 3_600_000
_DAY = 24 * _HOUR
WINDOW_MS = {"10m": 600_000, "1h": _HOUR, "1d": _DAY, "7d": 7 * _DAY}
_LAST = _START_MS + 10 * _DAY
# Late transactions that reach Kafka while their card's next transaction waits for the watermark.
_JOINS = {"LA-late"}


def _txn(txn_id, card, amount, at, lat=51.5, lon=-0.1, arrives=None) -> dict:
    return {
        "txn_id": txn_id,
        "card_id": card,
        "merchant_id": "M0001",
        "amount": amount,
        "lat": lat,
        "lon": lon,
        "card_present": True,
        "event_time_millis": at,
        "ingest_time_millis": arrives if arrives is not None else at,
    }


def cases() -> list[dict]:
    """Returns the crafted transactions in the order they reach Kafka."""
    rows = [_txn("F1-1", "F1", 1.5, _START_MS)]
    for suffix, size in WINDOW_MS.items():
        card = f"W{suffix}"
        rows += [
            _txn(f"{card}-out", card, 100.0, _LAST - size - 1, 48.9, 2.3),
            _txn(f"{card}-edge", card, 10.0, _LAST - size, 40.7, -73.9),
            _txn(f"{card}-last", card, 1.0, _LAST, 51.5, -0.1),
        ]
    rows += [
        _txn("TIE-a", "TIE", 2.0, _START_MS + _HOUR, 51.5, -0.1),
        _txn("TIE-b1", "TIE", 3.0, _START_MS + 2 * _HOUR, 48.9, 2.3),
        _txn("TIE-b2", "TIE", 4.0, _START_MS + 2 * _HOUR, 40.7, -73.9),
        _txn("TIE-c", "TIE", 5.0, _START_MS + 3 * _HOUR, 51.5, -0.1),
        _txn("FLUSH-1", "FLUSH", 1.0, _START_MS + 30 * _DAY),
        _txn("FLUSH-2", "FLUSH", 1.0, _START_MS + 31 * _DAY),
    ]
    # Three cards of three on-time transactions at 1, 2 and 3 hours, and one dated 90 minutes that
    # arrives after the second (A), after the third (B), or after the month-later row (C).
    for card, arrives in (
        ("LA", _START_MS + 2 * _HOUR + 60_000),
        ("LB", _START_MS + 3 * _HOUR + 60_000),
        ("LC", _START_MS + 30 * _DAY + 60_000),
    ):
        rows += [
            _txn(f"{card}-1", card, 5.0, _START_MS + _HOUR),
            _txn(f"{card}-2", card, 6.0, _START_MS + 2 * _HOUR),
            _txn(f"{card}-3", card, 7.0, _START_MS + 3 * _HOUR),
            _txn(f"{card}-late", card, 9.0, _START_MS + 90 * 60_000, arrives=arrives),
        ]
    # Kafka holds messages in the order they were produced, which is the order they arrived.
    return sorted(rows, key=lambda row: row["ingest_time_millis"])


def late_ids(rows: list[dict]) -> set[str]:
    """Returns the ids of transactions that reach Kafka after their event time."""
    late = set()
    for row in rows:
        if row["ingest_time_millis"] > row["event_time_millis"]:
            late.add(row["txn_id"])
    return late


def _without(rows: list[dict], ids: set[str]) -> list[dict]:
    """Returns the rows whose transaction id is not in `ids`."""
    kept = []
    for row in rows:
        if row["txn_id"] not in ids:
            kept.append(row)
    return kept


def render(ddl: str, job: str, push_url: str) -> tuple[str, str]:
    """Returns the job's SQL files with the trace's topic, tables and job name, and another push URL.

    The push goes to a listener of this module instead of `feast-serve`, so that the trace changes
    no online value.

    Args:
        ddl: The text of the table and source definitions.
        job: The text of the job's insert statements.
        push_url: The address the job pushes features to.

    Raises:
        ValueError: When the DDL does not hold the push URL, so that the push would reach Feast.
    """
    names = {
        "'ccfraud.transactions'": f"'{_TOPIC}'",
        "ice.ccfraud.transactions": "ice.ccfraud.trace_transactions",
        "ice.ccfraud.card_windows": "ice.ccfraud.trace_card_windows",
        f"'{config.FEAST_SERVE_URL_IN_NETWORK}/push'": f"'{push_url}'",
    }
    for old, new in names.items():
        if old not in ddl + job:
            raise ValueError(f"{old} is in neither SQL file")
        ddl, job = ddl.replace(old, new), job.replace(old, new)
    return ddl, job.replace(f"'{config.JOB_NAME}'", f"'{_JOB}'")


class _Listener:
    """A local HTTP server that records the requests the job posts, and answers each with 200."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict, str]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            """Takes the Flink job's pushes in place of `feast-serve`."""

            def do_POST(self) -> None:
                """Records a push that the Flink job sends, and answers with success."""
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode()
                outer.requests.append((self.path, dict(self.headers), body))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                """Does not log the request, so that the check's output stays short.

                Args:
                    *args: The format and its values, which are ignored.
                """

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://host.docker.internal:{self.server.server_port}/push"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        """Stops the server."""
        self.server.shutdown()
        self.server.server_close()


_PUSH_FIELDS = ["push_source_name", "df", "allow_registry_cache", "to"]
_PUSH_COLUMNS = ["txn_id", "event_time", *verify.COLUMNS]
_COUNT_COLUMNS = [f"count_{suffix}" for suffix in config.WINDOWS]


def _has_shape(path: str, headers: dict, message: dict) -> bool:
    """Returns whether a request is a POST to `/push` that Feast reads: header, fields and types."""
    df = message["df"]
    return (
        path == "/push"
        and headers.get("Content-Type") == "application/json"
        and list(message) == _PUSH_FIELDS
        and message["push_source_name"] == "card_windows_push"
        and message["to"] == "online"
        and message["allow_registry_cache"] is True
        and list(df) == _PUSH_COLUMNS
        and all(
            isinstance(df[name], list) and len(df[name]) == 1 for name in _PUSH_COLUMNS
        )
        and isinstance(df["txn_id"][0], str)
        and all(isinstance(df[name][0], int) for name in _COUNT_COLUMNS)
        and isinstance(df["time_since_last_trans"][0], int)
        and all(isinstance(df[name][0], float) for name in ("sum_10m", "distance_km"))
    )


def _posted_rows(
    captured: list[tuple[str, dict, str]],
) -> tuple[pd.DataFrame, int]:
    """Returns the rows of the requests with the right shape, and the number with a wrong one.

    A request is right when it is a POST to `/push` with `Content-Type: application/json`, holds one
    JSON object with the four fields `/push` reads, and has one value in each column of `df`.
    """
    wrong = 0
    posted = []
    for path, headers, body in captured:
        try:
            message = json.loads(body)
            right = _has_shape(path, headers, message)
        except (ValueError, KeyError, TypeError):
            right = False
        if right:
            posted.append({name: message["df"][name][0] for name in _PUSH_COLUMNS})
        else:
            wrong += 1
    return pd.DataFrame(posted, columns=_PUSH_COLUMNS), wrong


def _check_pushes(
    captured: list[tuple[str, dict, str]], found: pd.DataFrame
) -> dict[str, int]:
    """Checks the requests the job posted against the rows it wrote to `card_windows`.

    Args:
        captured: Each request as its path, headers and body.
        found: The rows the job wrote to `card_windows`.

    Returns:
        The number of requests, the number with a wrong shape, type or header, and the number of
        rows whose values differ from the row written to Iceberg.
    """
    posted_frame, wrong = _posted_rows(captured)
    posted_frame["event_time"] = pd.to_datetime(
        posted_frame["event_time"], utc=True, format="mixed"
    ).astype(found["event_time"].dtype)
    # A row is matched on all of its values, the transaction id included.
    both = (
        found[_PUSH_COLUMNS]
        .round(6)
        .merge(posted_frame[_PUSH_COLUMNS].round(6), how="outer", indicator=True)
    )
    unequal = both[both["_merge"] != "both"]
    return {
        "requests posted": len(captured),
        "requests with a wrong shape, type or header": wrong,
        "rows whose posted values differ from card_windows": len(unequal),
    }


def _features(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["event_time"] = pd.to_datetime(
        frame["event_time_millis"], unit="ms", utc=True
    )
    return transforms.rolling_features(frame)


def expected(rows: list[dict]) -> pd.DataFrame:
    """Returns the features the job should write, one row for each transaction it emits.

    The job emits no row for a late transaction, and none for the last transaction, which the
    watermark has not passed. A late transaction that reached Kafka before the card's next
    transaction was processed (`_JOINS`) is still in the later transactions' sums and counts, as
    the run of `LA` shows, but not in their time and distance from the previous transaction. So
    the sums and counts come from the rows with those transactions included, and the other two
    features from the on-time rows alone.
    """
    late = late_ids(rows)
    on_time = _features(_without(rows, late))
    with_joins = _features(_without(rows, late - _JOINS))
    # The sums and counts are the first eight of the columns, then time and distance.
    sums = verify.COLUMNS[:-2]
    merged = on_time[["txn_id", "card_id", "event_time"]].merge(
        with_joins[["txn_id", *sums]], on="txn_id"
    )
    merged = merged.merge(
        on_time[["txn_id", "time_since_last_trans", "distance_km"]], on="txn_id"
    )
    return merged[merged["txn_id"] != "FLUSH-2"]


def _ambiguous() -> set[tuple[str, str]]:
    """Returns the (transaction, feature) pairs that depend on which of two tied rows is previous."""
    return {
        ("TIE-b1", "time_since_last_trans"),
        ("TIE-b1", "distance_km"),
        ("TIE-b2", "time_since_last_trans"),
        ("TIE-b2", "distance_km"),
        ("TIE-c", "distance_km"),
    }


def _run_job(
    rows: list[dict], rows_wanted: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, dict, str]]]:
    """Runs the job on the crafted topic and returns what it wrote and what it posted.

    The topic, the two tables and the job are removed afterwards, also when the run fails.

    Args:
        rows: The transactions, in the order they reach Kafka.
        rows_wanted: How many `card_windows` rows to wait for before reading.

    Returns:
        The `card_windows` rows, the stored transactions and the requests the job posted.

    Raises:
        TimeoutError: When the job wrote too few rows in 2 minutes.
        RuntimeError: When the SQL client reports an error, or the job does not start.
    """
    kafka.delete_topic(_TOPIC)
    for name in ("trace_transactions", "trace_card_windows"):
        iceberg.drop_table(name)
    kafka.produce(_TOPIC, rows)
    listener = _Listener()
    ddl, job = render(
        (flink.SQL_DIR / "00-ddl.sql").read_text(),
        (flink.SQL_DIR / "01-features.sql").read_text(),
        listener.url,
    )
    flink.cancel(_JOB)
    try:
        flink.run_sql(ddl, job, _JOB)
        deadline = time.monotonic() + 120
        while iceberg.row_count("trace_card_windows") < rows_wanted:
            if time.monotonic() > deadline:
                raise TimeoutError("the trace job wrote too few rows in 2 minutes")
            time.sleep(3)
        # Two more checkpoints, in case the job writes rows it should not.
        time.sleep(15)
        found = iceberg.read("trace_card_windows")
        stored = iceberg.read("trace_transactions")
    finally:
        flink.cancel(_JOB)
        listener.close()
        for name in ("trace_transactions", "trace_card_windows"):
            iceberg.drop_table(name)
        kafka.delete_topic(_TOPIC)
    return found, stored, listener.requests


def _run() -> tuple[dict[str, int], pd.DataFrame]:
    """Runs the trace, compares every output row with DuckDB, and removes what it made.

    Returns:
        The counts of the run, and the features that differ from DuckDB's.

    Raises:
        TimeoutError: When the job wrote too few rows in 2 minutes.
        RuntimeError: When the SQL client reports an error, or the job does not start.
    """
    rows = cases()
    want = expected(rows)
    found, stored, requests = _run_job(rows, len(want))
    late = late_ids(rows)
    gaps = verify.differences(
        want[["txn_id", *verify.COLUMNS]],
        found[["txn_id", *verify.COLUMNS]],
        ["txn_id"],
    )
    skip = _ambiguous()
    pairs = zip(gaps["txn_id"], gaps["feature"], strict=True)
    gaps = gaps[[pair not in skip for pair in pairs]]
    counts = {
        "transactions written to Kafka": len(rows),
        "transactions stored": len(stored),
        "late transactions": len(late),
        "late transactions in card_windows": int(found["txn_id"].isin(late).sum()),
        "rows compared with DuckDB": len(want),
        "rows in card_windows": len(found),
        "differences": len(gaps),
        **_check_pushes(requests, found),
    }
    return counts, gaps


def main() -> None:
    """Runs the trace and prints its counts, and the differences if there are any."""
    counts, gaps = _run()
    for name, count in counts.items():
        print(f"{name}: {count}")
    if len(gaps):
        print(gaps.to_string())


if __name__ == "__main__":
    main()
