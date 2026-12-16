"""The scoring client: the system's blocking layer, and the caller of the model server for one day of transactions.

    python -m ccfraud.serving.client --day 30     # score the transactions that arrived on day 30

The client reads the day's transactions from the `transactions` table, which the feature job fills from
the Kafka topic, in the order they arrived. For each it applies the Handbook's blocking layer first: a
transaction on a blocked card, or one that matches a blocking rule, is declined and never scored. The
simulation does not know about the block, so the declined transaction still has its row in
`transactions`, and the client counts it as prevented. The model server scores the others, and reads
their features from `feast-serve`: the window features Flink computed for each transaction, keyed by its
id, the profiles and the merchant risk. Training reads the same values, so a transaction with no window
row (a late one) has none in either, and a declined transaction is in the windows of the card's later
ones in both. The request-time path in Valkey is only the check of `ccfraud.feature.verify`.

The server scores each transaction with the champion version and with the challenger version of the
moment, by the `model_version` parameter, so a new version needs no restart of the server. The client
acts on the champion's risk only. The challenger's is logged beside it for the shadow test. With no
champion yet the system runs on its scoring rules alone, and the client scores with the rules file
itself. Each batch is appended to `scores`, and a transaction already in `scores` is not scored again,
so a second run for a day adds no rows. A lock file keeps two clients from running at once. The latency
of each call goes to OTLP as the histogram `ccfraud_score_latency_ms`.
"""

import argparse
import contextlib
import fcntl
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from pyiceberg.expressions import And, GreaterThanOrEqual, LessThan

from ccfraud.core import config
from ccfraud.feature import transforms
from ccfraud.feedback import known
from ccfraud.serving import model as serving
from ccfraud.stores import iceberg
from ccfraud.training import dataset, registry

_LOCK_FILE = Path(tempfile.gettempdir()) / "ccfraud-scoring.lock"
_BATCH = 100
HISTOGRAM = "ccfraud_score_latency_ms"
_DECLINED = "declined"
_SCORED = "scored"
BLOCKED_CARD = "blocked_card"
# The ten window features and the context that Feast computes from them, which a rules-only run logs.
_REQUEST_FEATURES = [
    *config.FEATURE_COLUMNS,
    "amount_ratio",
    "is_night",
    "is_weekend",
]


@dataclass(frozen=True)
class Models:
    """The registered versions a day is scored with. A version of None means that the model is not used."""

    champion: str | None
    challenger: str | None


def _day_transactions(day: int) -> pd.DataFrame:
    """Returns the transactions that arrived on a day, in arrival order, with times in epoch milliseconds."""
    start = config.START_MS + day * config.DAY_MS
    stored = iceberg.read(
        "transactions",
        And(
            GreaterThanOrEqual("ingest_time", iceberg.instant(start)),
            LessThan("ingest_time", iceberg.instant(start + config.DAY_MS)),
        ),
    )
    stored["event_time_millis"] = transforms.epoch_millis(
        pd.to_datetime(stored["event_time"], utc=True)
    )
    stored["ingest_time_millis"] = transforms.epoch_millis(
        pd.to_datetime(stored["ingest_time"], utc=True)
    )
    return stored.sort_values(
        ["ingest_time_millis", "event_time_millis", "txn_id"], kind="stable"
    ).reset_index(drop=True)


def blocking_decisions(
    rows: pd.DataFrame, blocks: pd.DataFrame, rules: dict
) -> pd.Series:
    """Returns, for each row, the reason it is declined, or an empty string when it is not.

    A card is blocked from the time of its block for `config.REISSUE_DAYS`. A transaction that arrives
    in that time is declined with the reason `blocked_card`. Otherwise the first blocking rule that
    matches names the reason.

    Args:
        rows: The day's transactions, with `card_id`, `amount`, `card_present` and `ingest_time_millis`.
        blocks: Columns `card_id` and `blocked_at_millis`.
        rules: One version of the rules file.
    """
    blocked = known.in_block(rows, blocks)
    reason = serving.blocking_hits(rows[["amount", "card_present"]], rules)
    return reason.where(~blocked, BLOCKED_CARD)


def request_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Returns the request for the rows: the serving keys, the transaction id and the passed features.

    Args:
        rows: The day's transactions.
    """
    frame = rows[[*serving.SERVING_KEYS, serving.TXN_KEY, *serving.PASSED]].reset_index(
        drop=True
    )
    frame["card_present"] = frame["card_present"].astype(bool)
    return frame


def _invoke(
    url: str, request: pd.DataFrame, version: str
) -> tuple[pd.DataFrame, float]:
    """Sends a request to the model server for one registered version, and returns its scores and the call's seconds.

    Raises:
        RuntimeError: When the server does not answer with 200.
    """
    body = {
        "dataframe_split": json.loads(request.to_json(orient="split")),
        "params": {"model_version": version},
    }
    started = time.perf_counter()
    reply = requests.post(f"{url}/invocations", json=body, timeout=120)
    seconds = time.perf_counter() - started
    if reply.status_code != 200:
        raise RuntimeError(f"{url} answered {reply.status_code}: {reply.text[:6000]}")
    return pd.DataFrame(reply.json()["predictions"]), seconds


def _rules_only(request: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Returns the scores of a request from the scoring rules alone, for the weeks before there is a model.

    The rules need the window features, so they are read from the feature server as the model does.
    """
    served = serving.read_features(
        request, dataset.references(), config.FEAST_SERVE_URL
    )
    request = pd.concat([request, served], axis=1)
    score, rule = serving.scoring_rules(request, rules)
    out = pd.DataFrame(
        {
            "model_score": None,
            "rule_score": score,
            "rule": rule,
            "risk": score,
            "rules_version": rules["id"],
            "features": serving.used_features(request, _REQUEST_FEATURES),
        }
    )
    for number in range(1, serving.DRIVERS + 1):
        out[f"driver_{number}"] = None
    return out


def scored_rows(
    rows: pd.DataFrame,
    request: pd.DataFrame,
    models: Models,
    url: str,
    rules: dict,
    histogram,
) -> pd.DataFrame:
    """Scores the not declined rows and returns their `scores` rows, without the declined ones' columns.

    Args:
        rows: The transactions to score.
        request: Their request, from `request_frame`.
        models: The versions to score with.
        url: The model server.
        rules: The rules version that is used when there is no champion.
        histogram: An OpenTelemetry histogram, or anything with `record(value, attributes)`.
    """
    if models.champion is None:
        out = _rules_only(request, rules)
        seconds = 0.0
    else:
        out, seconds = _invoke(url, request, models.champion)
        histogram.record(seconds * 1000, {"model": "champion", "rows": len(request)})
    out["latency_ms"] = seconds * 1000
    out["champion_version"] = models.champion
    other = None
    if models.challenger is not None:
        other, other_seconds = _invoke(url, request, models.challenger)
        histogram.record(
            other_seconds * 1000, {"model": "challenger", "rows": len(request)}
        )
    out["challenger_version"] = models.challenger
    out["challenger_score"] = other["model_score"] if other is not None else None
    out["challenger_risk"] = other["risk"] if other is not None else None
    out.insert(0, "txn_id", rows["txn_id"].to_numpy())
    out["decision"] = _SCORED
    return out


def declined_rows(rows: pd.DataFrame, reason: pd.Series) -> pd.DataFrame:
    """Returns the `scores` rows of the declined transactions: the reason as the rule, and no score.

    Args:
        rows: The transactions that were declined.
        reason: The reason, written as the rule.
    """
    return pd.DataFrame(
        {
            "txn_id": rows["txn_id"].to_numpy(),
            "decision": _DECLINED,
            "rule": reason.to_numpy(),
        }
    )


def to_scores(rows: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """Joins the scored or declined parts to their transactions and returns the `scores` rows.

    Args:
        rows: The day's transactions.
        parts: The scored and declined rows.
    """
    merged = rows[
        [
            "txn_id",
            "ingest_time",
            "card_id",
            "merchant_id",
            "amount",
            "card_present",
            "event_time_millis",
        ]
    ].merge(parts, on="txn_id")
    merged["timestamp"] = pd.to_datetime(
        merged.pop("ingest_time"), utc=True
    ).dt.tz_localize(None)
    return merged


def _score_batch(
    batch: pd.DataFrame,
    why: pd.Series,
    models: Models,
    url: str,
    histogram,
    rules: dict,
) -> pd.DataFrame:
    """Returns the `scores` rows of one batch: the declined ones with their reason, and the others scored.

    Args:
        batch: The batch's transactions.
        why: The reason each is declined, or an empty string.
        models: The versions to score with.
        url: The model server.
        histogram: An OpenTelemetry histogram.
        rules: The rules version to use.
    """
    kept = batch[why == ""]
    parts = [declined_rows(batch[why != ""], why[why != ""])]
    if len(kept):
        request = request_frame(kept)
        parts.append(scored_rows(kept, request, models, url, rules, histogram))
    return to_scores(batch, pd.concat(parts, ignore_index=True))


def score_day(
    day: int,
    models: Models,
    url: str,
    histogram,
    rules: dict,
    workers: int = 1,
) -> tuple[int, int]:
    """Scores one day of transactions and appends them to `scores`, and returns how many were scored and declined.

    The transactions of a day do not depend on each other once the day's blocks are known, so the
    batches are sent to the model server from `workers` threads at once, and the day's rows are
    appended in one write.

    Args:
        day: The day the transactions arrived on, counted from the start of the simulation.
        models: The versions to score with.
        url: The model server.
        histogram: An OpenTelemetry histogram.
        rules: The rules version to use.
        workers: How many batches are scored at once.
    """
    rows = _day_transactions(day)
    done = set(iceberg.read("scores", columns=("txn_id",))["txn_id"])
    rows = rows[~rows["txn_id"].isin(done)].reset_index(drop=True)
    if rows.empty:
        return 0, 0
    blocks = iceberg.read("blocks", columns=("card_id", "blocked_at_millis"))
    reason = blocking_decisions(rows, blocks, rules)
    firsts = range(0, len(rows), _BATCH)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(
            pool.map(
                lambda first: _score_batch(
                    rows.iloc[first : first + _BATCH],
                    reason.iloc[first : first + _BATCH],
                    models,
                    url,
                    histogram,
                    rules,
                ),
                firsts,
            )
        )
    iceberg.append("scores", pd.concat(parts, ignore_index=True))
    declined = int((reason != "").sum())
    return len(rows) - declined, declined


def current_models(challenge: bool) -> Models:
    """Returns the versions that the champion and challenger aliases point to now.

    A challenger that is the champion's own version is not scored twice.
    """
    champion = registry.alias_version(config.CHAMPION_ALIAS)
    challenger = registry.alias_version(config.CHALLENGER_ALIAS) if challenge else None
    first = None if champion is None else str(champion.version)
    second = None if challenger is None else str(challenger.version)
    return Models(first, None if second == first else second)


def _meter(endpoint: str):
    """Returns the OTLP provider and the latency histogram."""
    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics"),
        export_interval_millis=5000,
    )
    provider = MeterProvider(
        metric_readers=[reader],
        resource=Resource.create({"service.name": "ccfraud-scoring"}),
    )
    histogram = provider.get_meter("ccfraud").create_histogram(
        HISTOGRAM,
        unit="ms",
        description="Latency of one call to a model server",
    )
    return provider, histogram


def take_lock(path: Path = _LOCK_FILE):
    """Takes the lock file, and returns it, or returns None when another client holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The lock lasts as long as this handle is open, so no `with` block closes it.
    handle = open(path, "w")  # noqa: SIM115
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


@contextlib.contextmanager
def session(workers: int = 1, challenger: bool = True):
    """Holds the scoring lock and the metrics exporter, and yields a function that scores one day.

    The function takes the day and returns how many transactions were scored and declined. The
    models are read again for each day, so a version promoted between two days scores the second.

    Args:
        workers: How many batches of a day are sent to the model server at once.
        challenger: Whether the challenger scores beside the champion.

    Raises:
        SystemExit: When another scoring client holds the lock.
    """
    lock = take_lock()
    if lock is None:
        raise SystemExit("another scoring client is running: stop it first")
    iceberg.ensure_serving_tables()
    rules = serving.rules_of(serving.load_rules(str(config.RULES_FILE)), None)
    provider, histogram = _meter(config.OTLP_ENDPOINT)
    try:
        yield lambda day: score_day(
            day, current_models(challenger), config.SERVE_URL, histogram, rules, workers
        )
    finally:
        provider.force_flush()
        provider.shutdown()
        lock.close()


def main() -> None:
    """Parses the command line, scores the day and prints how many transactions were scored and declined."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--day", type=int, required=True)
    parser.add_argument("--no-challenger", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with session(args.workers, not args.no_challenger) as score:
        scored, declined = score(args.day)
    print(f"day {args.day}: scored {scored}, declined {declined}")


if __name__ == "__main__":
    main()
