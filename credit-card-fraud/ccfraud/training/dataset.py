"""The training set: transactions before the delay block, with their features as of the purchase.

The entity dataframe lists each transaction with the time to read its features at, which is the
transaction's own event time. The `card_windows` row of a transaction holds the windows up to and
including the transaction, with its distance and time from the card's previous transaction, so the row
at the event time is what the feature server gives the served model when it scores the transaction. `merchant_risk`
at that time holds only feedback that had arrived by then. A row never holds anything from after the
event time.

A transaction's label is the feedback known at the training cutoff, not the simulation's ground truth.
The transactions of the delay block and later are not in the set, and neither are a blocked card's
transactions after the block, which the scoring client declined.
"""

from dataclasses import dataclass

import pandas as pd
from feast import FeatureStore
from feast.feature_service import FeatureService

from ccfraud.core import config
from ccfraud.feature import transforms
from ccfraud.feature_repo import definitions
from ccfraud.feedback import known
from ccfraud.serving import model as serving
from ccfraud.stores import iceberg
from ccfraud.training import blocks

# The tables the set reads, whose snapshots the run records.
TABLES = (
    "transactions",
    "disputes",
    "investigations",
    "blocks",
    "merchant_risk",
    "card_windows",
    "cards",
    "merchants",
)
# The views of the feature service, in the order its features are listed.
_VIEWS = (
    definitions.card_windows,
    definitions.card_profile,
    definitions.merchant_profile,
    definitions.merchant_risk,
    definitions.request_context,
)


@dataclass(frozen=True)
class TrainingSet:
    """What a training run reads: the transactions with their features, and the feedback that labels them.

    Attributes:
        frame: One row for each transaction, with the serving keys, the passed features, `day`, the
            event time as `event_timestamp` and the Feast features.
        feedback: The result of `ccfraud.feedback.known.fraud_feedback`, all of it.
        cutoff_millis: The training cutoff. A label is the feedback that had arrived by it.
    """

    frame: pd.DataFrame
    feedback: pd.DataFrame
    cutoff_millis: int

    def labels(self, rows: pd.DataFrame, as_of_millis: int | None = None) -> pd.Series:
        """Returns the label of each row as the feedback known at a time gives it, by default the cutoff.

        Args:
            rows: Rows of the training set.
            as_of_millis: The time the feedback must have arrived by, or None for the cutoff.
        """
        at = self.cutoff_millis if as_of_millis is None else as_of_millis
        return known.label(rows, self.feedback, at)

    def days(self, first: int, end: int) -> pd.DataFrame:
        """Returns the rows whose event day is from `first` up to, not including, `end`.

        Args:
            first: The first day.
            end: The day after the last.
        """
        return self.frame[(self.frame["day"] >= first) & (self.frame["day"] < end)]


def snapshot_ids() -> dict[str, int]:
    """Returns the id of the newest Iceberg snapshot that added rows, for each table the set reads.

    The Flink sink commits an empty snapshot at about every tenth checkpoint, so the current
    snapshot's id changes while the rows stay the same. The newest snapshot that added rows holds
    the same rows and keeps its id.
    """
    ids = {}
    for name in TABLES:
        table = iceberg.load(name)
        ids[name] = 0
        for snapshot in table.snapshots():
            properties = snapshot.summary.additional_properties or {}
            if int(properties.get("added-records", 0)) > 0:
                ids[name] = snapshot.snapshot_id
    return ids


def _stored_transactions(snapshot: int) -> pd.DataFrame:
    """Reads the transactions at a snapshot, with their times in milliseconds and their event day.

    Args:
        snapshot: The `transactions` snapshot id.
    """
    stored = iceberg.read(
        "transactions",
        columns=(
            "txn_id",
            "card_id",
            "merchant_id",
            "amount",
            "card_present",
            "event_time",
            "ingest_time",
        ),
        snapshot_id=snapshot,
    )
    stored["event_time_millis"] = transforms.epoch_millis(
        pd.to_datetime(stored["event_time"], utc=True)
    )
    stored["ingest_time_millis"] = transforms.epoch_millis(
        pd.to_datetime(stored["ingest_time"], utc=True)
    )
    stored["day"] = (stored["event_time_millis"] - config.START_MS) // config.DAY_MS
    return stored


def _declined(kept: pd.DataFrame, snapshot: int, cutoff_millis: int) -> pd.Series:
    """Returns which transactions the client declined before scoring: a blocked card or a blocking rule.

    A transaction was declined when it arrived while its card was blocked, by a block placed by the
    cutoff (`known.in_block`).

    Args:
        kept: The transactions, with `ingest_time_millis`.
        snapshot: The `blocks` snapshot id.
        cutoff_millis: The training cutoff, in epoch milliseconds.
    """
    placed = iceberg.read(
        "blocks", columns=("card_id", "blocked_at_millis"), snapshot_id=snapshot
    )
    blocked_card = known.in_block(
        kept, placed[placed["blocked_at_millis"] <= cutoff_millis]
    )
    rules = serving.rules_of(serving.load_rules(str(config.RULES_FILE)), None)
    blocked_by_rule = (
        serving.blocking_hits(kept[["amount", "card_present"]], rules) != ""
    )
    return blocked_card | blocked_by_rule


def entity_frame(cutoff_day: int, snapshots: dict[str, int]) -> TrainingSet:
    """Returns the transactions before the delay block, and the feedback, as the tables stood at the snapshots.

    Args:
        cutoff_day: The training cutoff, the start of a week, counted from the start of the run.
        snapshots: The snapshot ids to read each table at.
    """
    cutoff_millis = config.START_MS + cutoff_day * config.DAY_MS
    stored = _stored_transactions(snapshots["transactions"])
    kept = stored[stored["day"] < blocks.final_end_day(cutoff_day)]
    declined = _declined(kept, snapshots["blocks"], cutoff_millis)
    frame = (
        kept[~declined]
        .drop(columns=["ingest_time_millis", "ingest_time"])
        .sort_values("event_time", kind="stable")
        .reset_index(drop=True)
    )
    frame[config.EVENT_COLUMN] = frame["event_time"]
    disputes = iceberg.read(
        "disputes",
        columns=("txn_id", "card_id", "dispute_time_millis"),
        snapshot_id=snapshots["disputes"],
    )
    investigations = iceberg.read(
        "investigations",
        columns=("txn_id", "card_id", "investigated_at_millis", "outcome"),
        snapshot_id=snapshots["investigations"],
    )
    return TrainingSet(
        frame, known.fraud_feedback(disputes, investigations), cutoff_millis
    )


def read_features(store: FeatureStore, entities: pd.DataFrame) -> pd.DataFrame:
    """Reads the features of `fraud_v1` as of each row's `event_timestamp`.

    Args:
        store: The Feast feature store.
        entities: The rows to read the features for.

    Returns:
        The entity rows with the feature columns added, in the frame's order.
    """
    service: FeatureService = store.get_feature_service(config.FEATURE_SERVICE)
    asked = [
        "card_id",
        "merchant_id",
        "amount",
        "event_time_millis",
        config.EVENT_COLUMN,
        "txn_id",
    ]
    features = store.get_historical_features(
        entity_df=entities[asked], features=service
    ).to_df()
    merged = entities.merge(
        features.drop(columns=pd.Index(asked).drop("txn_id")),
        on="txn_id",
        how="left",
    )
    return merged[entities.columns.tolist() + feature_columns(merged)]


def _fields(views) -> dict[str, str]:
    """Returns each feature of the views with its `view:name` reference, in the views' order."""
    references = {}
    for view in views:
        for field in view.features:
            references[field.name] = f"{view.name}:{field.name}"
    return references


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Returns the Feast feature columns of a frame, in the order the service lists them."""
    names = pd.Index(list(_fields(_VIEWS)))
    return names[names.isin(frame.columns)].tolist()


def references() -> dict[str, str]:
    """Returns each feature the served model reads from the feature server, with its `view:name` reference.

    It is every feature of the service, the window features and the request context included, so
    training and serving read the same values for a transaction.
    """
    return _fields(_VIEWS)


def model_columns(features: list[str]) -> list[str]:
    """Returns the encoder's input columns: the passed features, the derived ones and the served ones."""
    return [*serving.PASSED[:-1], *serving.DERIVED, *features]
