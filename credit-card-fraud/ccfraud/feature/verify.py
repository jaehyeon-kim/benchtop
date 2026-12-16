"""Compares the features Flink computed with the ones DuckDB and the request-time path compute.

python -m ccfraud.feature.verify   # Iceberg `card_windows` and the online store against DuckDB,
                                   # then the request-time path against both, with latencies

The online store holds one row for each transaction, keyed by its `txn_id`, so every transaction
of a card with no late one is compared with DuckDB, not only the card's last.

The command exits with status 1 when a count that must be 0 is not.
"""

import statistics
import sys
import time

import pandas as pd
import requests

from ccfraud.core import config
from ccfraud.feature import transforms
from ccfraud.stores import flink, iceberg, kafka, valkey

_SAMPLE_CARDS = 40
# How many transactions one request to the feature server asks for.
_ONLINE_BATCH = 1000

# The comparison of two sums that were added in a different order.
_TOLERANCE = 1e-6
COLUMNS = config.FEATURE_COLUMNS
# The watermark of `00-ddl.sql` trails the newest event time by this much, and the job holds a
# row back until the watermark reaches it.
_WATERMARK_DELAY = pd.Timedelta(1, unit="s")
# Counts that report a fault when they are above 0.
_MUST_BE_ZERO = (
    "offline differences",
    "online differences",
    "late transactions found in card_windows",
    "late transactions with a value in the online store",
    "pushes the job lost",
    "duplicate txn_id in transactions",
    "duplicate txn_id in card_windows",
    "messages in the topic that transactions lacks",
    "request-time against card_windows, differences",
    "request-time against online, differences",
)


def punctual_cards(transactions: pd.DataFrame) -> list[str]:
    """Returns the cards with no late transaction.

    A late transaction gets no `card_windows` row of its own. It can also join the sums of the
    card's later rows, depending on whether the card's next transaction was processed before it
    arrived, and it is never the previous transaction of a later row. DuckDB computes every
    transaction as on time, so only a card without a late transaction has features that DuckDB
    reproduces.

    Args:
        transactions: Columns `card_id`, `event_time` and `ingest_time`.
    """
    late = transactions["ingest_time"] > transactions["event_time"]
    return sorted(set(transactions["card_id"]) - set(transactions.loc[late, "card_id"]))


def _expected_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Returns the features of the transactions of the cards with no late one, computed by DuckDB."""
    cards = punctual_cards(transactions)
    return transforms.rolling_features(
        transactions[transactions["card_id"].isin(cards)]
    )


def differences(
    expected: pd.DataFrame, found: pd.DataFrame, keys: list[str]
) -> pd.DataFrame:
    """Returns the rows where a feature differs by more than the tolerance, or a row is missing.

    Args:
        expected: Rows with the key columns and the feature columns.
        found: The same columns, from the system under check.
        keys: The columns that identify a row.

    Returns:
        One row for each key and each feature that differs, with `expected` and `found` values, and
        for a key one side lacks, the row with `feature` set to `missing`.
    """
    both = expected.merge(
        found, on=keys, how="outer", suffixes=("_expected", "_found"), indicator=True
    )
    missing = both[both["_merge"] != "both"][keys].assign(feature="missing")
    rows = [missing]
    present = both[both["_merge"] == "both"]
    for feature in COLUMNS:
        gap = (present[f"{feature}_expected"] - present[f"{feature}_found"]).abs()
        scale = present[f"{feature}_expected"].abs().clip(lower=1.0)
        bad = present[gap > _TOLERANCE * scale]
        rows.append(
            bad[keys].assign(
                feature=feature,
                expected=bad[f"{feature}_expected"],
                found=bad[f"{feature}_found"],
            )
        )
    return pd.concat(rows, ignore_index=True)


def _online_values(txn_ids: list[str]) -> pd.DataFrame:
    """Reads the `card_windows` features of transactions from the feature server, one row for each, in the order asked.

    Raises:
        RuntimeError: When the feature server does not answer with a success status.
    """
    parts = []
    for first in range(0, len(txn_ids), _ONLINE_BATCH):
        reply = requests.post(
            f"{config.FEAST_SERVE_URL}/get-online-features",
            json={
                "features": [f"card_windows:{name}" for name in COLUMNS],
                "entities": {"txn_id": txn_ids[first : first + _ONLINE_BATCH]},
            },
            timeout=120,
        )
        if not reply.ok:
            raise RuntimeError(
                f"get-online-features answered {reply.status_code}: {reply.text[:300]}"
            )
        body = reply.json()
        names = body["metadata"]["feature_names"]
        columns = {
            name: result["values"]
            for name, result in zip(names, body["results"], strict=True)
        }
        parts.append(pd.DataFrame(columns)[COLUMNS].astype(float))
    return pd.concat(parts, ignore_index=True)


def due_rows(expected: pd.DataFrame, newest: pd.Timestamp) -> pd.DataFrame:
    """Returns the expected rows the job must have written: all but those within the watermark delay of the newest event time.

    Args:
        expected: The rows the features should have, from DuckDB.
        newest: The newest event time in the data.
    """
    return expected[expected["event_time"] <= newest - _WATERMARK_DELAY]


def _report() -> dict[str, int]:
    """Compares Iceberg `card_windows` and the online store with DuckDB and returns the counts.

    The job holds back every row within the watermark delay of the newest event time, so those rows
    are left out of both sides. Every other expected row must be in `card_windows`, and a row there
    that DuckDB does not expect counts as a difference too.

    Raises:
        RuntimeError: When the feature server or Flink's REST API answers with an error.
    """
    transactions = iceberg.read("transactions")
    expected = _expected_features(transactions)
    windows = iceberg.read("card_windows")
    cards = sorted(set(expected["card_id"]))
    flink_rows = windows[windows["card_id"].isin(cards)]
    due = due_rows(expected, transactions["event_time"].max())
    offline = differences(
        due[["txn_id", *COLUMNS]], flink_rows[["txn_id", *COLUMNS]], ["txn_id"]
    )
    online = _online_values(list(due["txn_id"]))
    online["txn_id"] = list(due["txn_id"])
    pushed = differences(
        due[["txn_id", *COLUMNS]], online[["txn_id", *COLUMNS]], ["txn_id"]
    )
    return {
        "cards compared": len(cards),
        "transactions compared": len(due),
        "offline differences": len(offline),
        "online differences": len(pushed),
        **_late_report(transactions, windows),
        **_loss_report(transactions, windows),
    }


def _late_report(transactions: pd.DataFrame, windows: pd.DataFrame) -> dict[str, int]:
    """Checks that late transactions are stored, and have no `card_windows` row.

    A late transaction reached Kafka hours after its event time, behind the watermark, so the
    `LAG` level of the job drops it. It must be in `transactions` and not in `card_windows`. In this
    simulation a card is offline for all of its transactions, so such a card has no feature row at
    all and the online store must hold no value for any of its transactions.
    """
    late = transactions["ingest_time"] > transactions["event_time"]
    cards = sorted(set(transactions.loc[late, "card_id"]))
    online = _online_values(list(transactions.loc[late, "txn_id"]))
    return {
        "late transactions": int(late.sum()),
        "late transactions found in card_windows": int(
            transactions.loc[late, "txn_id"].isin(windows["txn_id"]).sum()
        ),
        "late cards": len(cards),
        "late transactions with a value in the online store": int(
            online.notna().any(axis=1).sum()
        ),
    }


def _loss_report(transactions: pd.DataFrame, windows: pd.DataFrame) -> dict[str, int]:
    """Counts what the job or the load lost or wrote twice.

    The HTTP sink counts every push that Feast rejected or that timed out, and sends none again.
    The comparison of every transaction's online row finds a lost push too, as a missing value.

    Raises:
        RuntimeError: When the job is not running, or Kafka's tool fails.
    """
    topic = kafka.message_count()
    return {
        "pushes the job lost": flink.push_errors(),
        "duplicate txn_id in transactions": int(
            transactions["txn_id"].duplicated().sum()
        ),
        "duplicate txn_id in card_windows": int(windows["txn_id"].duplicated().sum()),
        "messages in the topic that transactions lacks": topic - len(transactions),
    }


def _raw_rows(transactions: pd.DataFrame) -> list[dict]:
    """Returns transactions as the dicts the request-time path takes, in event-time order."""
    rows = transactions.assign(
        event_time_millis=transforms.epoch_millis(transactions["event_time"])
    ).sort_values(["event_time_millis", "txn_id"])
    return rows[
        ["txn_id", "card_id", "event_time_millis", "amount", "lat", "lon"]
    ].to_dict("records")


def _computed(conn, rows: list[dict], cards: list[str]) -> pd.DataFrame:
    """Stores the sampled cards' transactions one at a time and returns the features each got.

    The transactions go under the check's own key prefix, so the scoring client's keys are not
    touched.
    """
    conn.delete(*[valkey.key(card, valkey.CHECK_PREFIX) for card in cards])
    computed = []
    for row in rows:
        features = valkey.features(conn, row, prefix=valkey.CHECK_PREFIX)
        computed.append({"txn_id": row["txn_id"], **features})
    return pd.DataFrame(computed)


def _last_rows(rows: list[dict]) -> list[dict]:
    """Returns the transaction with the latest event time for each card."""
    latest: dict[str, dict] = {}
    for row in rows:
        card = row["card_id"]
        if (
            card not in latest
            or row["event_time_millis"] >= latest[card]["event_time_millis"]
        ):
            latest[card] = row
    return list(latest.values())


def _against_card_windows(
    found: pd.DataFrame, windows: pd.DataFrame, rows: list[dict]
) -> tuple[int, int, int]:
    """Compares the request-time features with `card_windows` for the same transactions.

    The sums and counts are compared for every transaction, and the last two features only for
    those that share no event time with another of the card, because the previous transaction of
    a tie has no rule in Flink or DuckDB.

    Returns:
        The number of transactions compared, how many share an event time, and the differences.
    """
    flink_rows = windows[windows["txn_id"].isin(found["txn_id"])]
    shared = found.merge(flink_rows[["txn_id"]], on="txn_id")
    frame = pd.DataFrame(rows)
    ties = frame.duplicated(["card_id", "event_time_millis"], keep=False)
    tied = set(frame.loc[ties, "txn_id"])
    differing = differences(
        shared[["txn_id", *COLUMNS]], flink_rows[["txn_id", *COLUMNS]], ["txn_id"]
    )
    in_a_tie = differing["txn_id"].isin(tied)
    tie_dependent = differing["feature"].isin(["time_since_last_trans", "distance_km"])
    differing = differing[~(in_a_tie & tie_dependent)]
    return len(shared), int(shared["txn_id"].isin(tied).sum()), len(differing)


def _against_online(found: pd.DataFrame) -> int:
    """Compares the request-time features of every sampled transaction with the online store, and returns the differences."""
    online = _online_values(list(found["txn_id"]))
    online["txn_id"] = list(found["txn_id"])
    gaps = differences(
        found[["txn_id", *COLUMNS]], online[["txn_id", *COLUMNS]], ["txn_id"]
    )
    return len(gaps[gaps["feature"] != "missing"])


def _latencies(conn, last_rows: list[dict]) -> dict[str, float]:
    """Returns the median and 95th percentile of the time each path takes to read one card's features."""
    request_ms = _timed(
        lambda row: valkey.features(conn, row, store=False, prefix=valkey.CHECK_PREFIX),
        last_rows,
    )
    online_ms = _timed(lambda row: _online_values([row["txn_id"]]), last_rows)
    return {
        "request-time median ms": statistics.median(request_ms),
        "request-time p95 ms": _p95(request_ms),
        "feast-serve median ms": statistics.median(online_ms),
        "feast-serve p95 ms": _p95(online_ms),
    }


def _shift_right_report() -> dict[str, float]:
    """Computes the features at request time for sampled cards, and compares them with Flink's.

    The sampled cards are the first `_SAMPLE_CARDS` cards with no late transaction. Their raw
    transactions are stored in Valkey one at a time in event-time order, as a scoring client stores
    them, and each is given the features the request-time path computes just before it is stored.
    Those are compared with the Iceberg `card_windows` row of the same transaction, and with the
    online store's row of it.

    Returns:
        The number of transactions and cards compared, the differences found, and the median and
        95th percentile of each path's time to read one card's features, in milliseconds.
    """
    transactions = iceberg.read("transactions")
    windows = iceberg.read("card_windows")
    cards = punctual_cards(transactions)[:_SAMPLE_CARDS]
    rows = _raw_rows(transactions[transactions["card_id"].isin(cards)])
    conn = valkey.client()
    found = _computed(conn, rows, cards)
    compared, tied, differing = _against_card_windows(found, windows, rows)
    last_rows = _last_rows(rows)
    return {
        "cards": len(cards),
        "transactions": compared,
        "transactions that share an event time": tied,
        "request-time against card_windows, differences": differing,
        "request-time against online, differences": _against_online(found),
        **_latencies(conn, last_rows),
    }


def _timed(call, rows: list[dict]) -> list[float]:
    """Returns the milliseconds each call takes for each row, after one call that is not counted."""
    call(rows[0])
    out = []
    for row in rows:
        start = time.perf_counter()
        call(row)
        out.append((time.perf_counter() - start) * 1000)
    return out


def _p95(values: list[float]) -> float:
    """Returns the 95th percentile of a list of values."""
    return sorted(values)[int(0.95 * (len(values) - 1))]


def main() -> None:
    """Prints the counts of the comparison, and exits with status 1 when a count that must be 0 is not."""
    counts = {**_report(), **_shift_right_report()}
    for name, count in counts.items():
        print(f"{name}: {round(count, 3) if isinstance(count, float) else count}")
    faults = []
    for name in _MUST_BE_ZERO:
        if counts[name] != 0:
            faults.append(name)
    if faults:
        sys.exit(f"FAILED: {', '.join(faults)}")


if __name__ == "__main__":
    main()
