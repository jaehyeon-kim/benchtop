"""The three daily jobs the replay's DAGs run, with their reads and writes of Iceberg tables.

Each takes a day, counted from the start of the simulation, and replaces that day's rows, so a second
run of a DAG leaves the same rows as the first.
"""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pyiceberg.expressions import And, EqualTo, GreaterThanOrEqual, In, LessThan

from ccfraud.core import config
from ccfraud.feature import transforms
from ccfraud.feature_repo import definitions
from ccfraud.feedback import investigate, known, merchant_risk
from ccfraud.serving import alerts
from ccfraud.stores import iceberg


def day_start(day: int) -> int:
    """Returns the start of a day, in epoch milliseconds."""
    return config.START_MS + day * config.DAY_MS


def latest_day() -> int:
    """Returns the last day that has scored transactions, or -1 when nothing is scored yet."""
    stamps = iceberg.read("scores", columns=("timestamp",))["timestamp"]
    return int(alerts.day_of(stamps).max()) if len(stamps) else -1


def _transactions_until(as_of_millis: int, columns: tuple[str, ...]) -> pd.DataFrame:
    """Reads the transactions whose event time is before a time, with the event time in milliseconds."""
    stored = iceberg.read(
        "transactions",
        LessThan("event_time", iceberg.instant(as_of_millis)),
        columns=("txn_id", "card_id", "merchant_id", "event_time"),
    )
    stored["event_time_millis"] = transforms.epoch_millis(
        pd.to_datetime(stored["event_time"], utc=True)
    )
    return stored[[*columns]]


def feedback_until(as_of_millis: int) -> pd.DataFrame:
    """Returns the fraud feedback that had arrived by a time, from the disputes and the investigations."""
    disputes = iceberg.read(
        "disputes",
        columns=("txn_id", "card_id", "dispute_time_millis"),
    )
    investigations = iceberg.read(
        "investigations",
        columns=("txn_id", "card_id", "investigated_at_millis", "outcome"),
    )
    return known.known_by(known.fraud_feedback(disputes, investigations), as_of_millis)


def disputes_until(as_of_millis: int) -> pd.DataFrame:
    """Returns the fraud feedback that the cardholders' disputes alone had given by a time.

    An investigation covers only the cards a model alerted on, so a comparison of two models uses
    the disputes, which no model's choices shaped.
    """
    disputes = iceberg.read(
        "disputes", columns=("txn_id", "card_id", "dispute_time_millis")
    )
    none = pd.DataFrame(
        columns=["txn_id", "card_id", "investigated_at_millis", "outcome"]
    )
    return known.known_by(known.fraud_feedback(disputes, none), as_of_millis)


def update_merchant_risk(day: int) -> int:
    """Writes each merchant's risk row for the start of a day, and returns how many rows it wrote.

    It reads transactions up to the start of the day and the feedback that arrived by then.
    """
    as_of = day_start(day)
    merchants = sorted(
        iceberg.read("merchants", columns=("merchant_id",))["merchant_id"]
    )
    rows = merchant_risk.merchant_risk(
        _transactions_until(as_of, ("txn_id", "merchant_id", "event_time_millis")),
        feedback_until(as_of),
        merchants,
        as_of,
    )
    iceberg.replace(
        "merchant_risk", rows, EqualTo("timestamp", iceberg.local_instant(as_of))
    )
    return len(rows)


# The batch views that the daily load materialises. `card_windows` is pushed by Flink.
MATERIALIZED_VIEWS = ["card_profile", "merchant_profile", "merchant_risk"]
# Earlier than any simulated time.
_FIRST_DAY = datetime(2020, 1, 1, tzinfo=timezone.utc)


def materialize(day: int, store=None) -> list[str]:
    """Loads every row of the batch views up to the start of a day into Feast's online store, and returns the views.

    The tables hold a few hundred rows a day, so each run loads all of them. An incremental load would
    skip the rows of a world that was loaded again after an earlier run, because their times are older
    than the view's last load.

    Args:
        day: The day, counted from the start of the simulation.
        store: The feature store, or None for the repository's own file, which names the services
            by their addresses inside the Docker network, as the Airflow task reaches them.
    """
    from feast import FeatureStore

    store = store or FeatureStore(repo_path=str(Path(definitions.__file__).parent))
    store.materialize(
        start_date=_FIRST_DAY,
        end_date=datetime.fromtimestamp(day_start(day) / 1000, timezone.utc),
        feature_views=MATERIALIZED_VIEWS,
    )
    return MATERIALIZED_VIEWS


def write_alerts(day: int, k: int = config.CARDS_PER_DAY) -> int:
    """Ranks the day's cards and writes the top k to `alerts`, and returns how many it wrote.

    Args:
        day: The day, counted from the start of the simulation.
        k: How many cards to alert.
    """
    scores = iceberg.read(
        "scores",
        And(
            GreaterThanOrEqual("timestamp", iceberg.local_instant(day_start(day))),
            LessThan("timestamp", iceberg.local_instant(day_start(day + 1))),
        ),
    )
    rows = alerts.rank_cards(scores, day, k)
    iceberg.replace("alerts", rows, EqualTo("day", day))
    return len(rows)


def investigate_day(day: int) -> tuple[int, int]:
    """Investigates the day's alerts, and returns how many outcomes and blocks it wrote.

    This is the only reader of `ground_truth` outside evaluation: it reads the rows of the alerted cards'
    recent transactions, as the cardholder's call.
    """
    alerted = iceberg.read("alerts", EqualTo("day", day))
    cards = sorted(set(alerted["card_id"]))
    end = day_start(day + 1)
    recent = _transactions_until(end, ("txn_id", "card_id", "event_time_millis"))
    recent = recent[recent["card_id"].isin(cards)]
    truth = (
        iceberg.read(
            "ground_truth",
            In("card_id", cards),
            columns=("txn_id", "is_fraud"),
        )
        if cards
        else pd.DataFrame(columns=["txn_id", "is_fraud"])
    )
    earlier = iceberg.read("blocks", columns=("card_id", "day", "blocked_at_millis"))
    investigations, blocks = investigate.investigate_day(
        day,
        alerted,
        recent,
        truth,
        seed=config.DEFAULT_SEED + day,
        earlier_blocks=earlier[earlier["day"] < day],
    )
    stamp = pd.Timestamp.now(tz="UTC").tz_localize(None)
    for rows in (investigations, blocks):
        rows.insert(0, "timestamp", stamp)
    iceberg.replace("investigations", investigations, EqualTo("day", day))
    iceberg.replace("blocks", blocks, EqualTo("day", day))
    return len(investigations), len(blocks)
