"""The Feast definitions of the fraud project: three entities, four feature views, one on-demand view and a service.

This file imports only Feast, because the feature server in odctl's `feast` profile loads it from
S3 and has no `ccfraud` package. `ccfraud/feature_repo/feature_store.yaml` is the repository
configuration the server reads beside it.
"""

import warnings
from datetime import timedelta

import pandas as pd
from feast import (
    Entity,
    FeatureService,
    FeatureView,
    Field,
    PushSource,
    RequestSource,
    ValueType,
)
from feast.infra.data_sources.contrib.iceberg_catalog.iceberg_source import (
    IcebergSource,
)
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Float64, Int64, String

# Feast warns that on-demand views do not scale for large offline reads. The ratio is computed for
# one request at serving and for the rows of a training set, so the warning does not apply.
warnings.filterwarnings(
    "ignore", message="On demand feature view is an experimental feature"
)

NAMESPACE = "ccfraud"

_card = Entity(
    name="card",
    join_keys=["card_id"],
    value_type=ValueType.STRING,
    description="A payment card, the key of its profile and of its streaming features",
)
_txn = Entity(
    name="txn",
    join_keys=["txn_id"],
    value_type=ValueType.STRING,
    description="A transaction, the key of the window features that Flink computed for it",
)
_merchant = Entity(
    name="merchant",
    join_keys=["merchant_id"],
    value_type=ValueType.STRING,
    description="A merchant, the key of its category and chargeback rates",
)


def iceberg_source(table: str, timestamp_field: str) -> IcebergSource:
    """Returns an Iceberg source of the namespace.

    An empty warehouse and the catalog name `odctl` make PyIceberg read the catalog's address and
    credentials from the PYICEBERG_CATALOG__ODCTL__* variables, so the host and the containers
    each use their own address.

    Args:
        table: The Iceberg table's name.
        timestamp_field: The column that holds the time of each row.
    """
    return IcebergSource(
        name=table,
        warehouse="",
        namespace=NAMESPACE,
        table=table,
        catalog_name="odctl",
        timestamp_field=timestamp_field,
    )


_cards_source = iceberg_source("cards", "timestamp")
_merchants_source = iceberg_source("merchants", "timestamp")
_card_windows_batch = iceberg_source("card_windows", "event_time")
_merchant_risk_source = iceberg_source("merchant_risk", "timestamp")

# The Flink job posts each row of its windows to this source.
card_windows_push = PushSource(
    name="card_windows_push", batch_source=_card_windows_batch
)

card_profile = FeatureView(
    name="card_profile",
    entities=[_card],
    ttl=timedelta(days=365),
    schema=[
        Field(name="debt_end_prev_month", dtype=Float64),
        Field(name="credit_rating", dtype=Int64),
        Field(name="days_since_bank_cr_changed", dtype=Int64),
    ],
    source=_cards_source,
    online=True,
    description="The card's account and bank features, joined to the card so that serving needs only its id",
)

merchant_profile = FeatureView(
    name="merchant_profile",
    entities=[_merchant],
    ttl=timedelta(days=365),
    schema=[
        Field(name="category", dtype=String),
        Field(name="chargeback_rate_day", dtype=Float64),
        Field(name="chargeback_rate_week", dtype=Float64),
        Field(name="chargeback_rate_month", dtype=Float64),
    ],
    source=_merchants_source,
    online=True,
    description="The merchant's category and its chargeback rates",
)

card_windows = FeatureView(
    name="card_windows",
    entities=[_txn],
    # Flink pushes one row for each transaction, keyed by the transaction, so a model that scores a
    # transaction reads the same values that training reads for it at its event time, whenever it
    # scores. The row is read at its own time, so the ttl only has to be longer than a replay.
    ttl=timedelta(days=365),
    schema=[
        Field(name="sum_10m", dtype=Float64),
        Field(name="count_10m", dtype=Int64),
        Field(name="sum_1h", dtype=Float64),
        Field(name="count_1h", dtype=Int64),
        Field(name="sum_1d", dtype=Float64),
        Field(name="count_1d", dtype=Int64),
        Field(name="sum_7d", dtype=Float64),
        Field(name="count_7d", dtype=Int64),
        Field(name="time_since_last_trans", dtype=Int64),
        Field(name="distance_km", dtype=Float64),
    ],
    source=card_windows_push,
    online=True,
    description="The card's rolling sums and counts up to each transaction, and the distance and time from its previous transaction, computed by Flink and keyed by the transaction",
)

# The terminal risk features of the Fraud Detection Handbook (Chapter 3, Baseline feature
# transformation): each merchant's number of transactions and share of fraud over 1, 7 and 30 days,
# counted over windows that end one delay period before the row's time, from the feedback known at that
# time. A row is written for each merchant each day, so a compromised merchant's risk rises only after
# its first feedback is known. The row's time is the start of its day, and the view's ttl is two days.
merchant_risk = FeatureView(
    name="merchant_risk",
    entities=[_merchant],
    ttl=timedelta(days=2),
    schema=[
        Field(name="nb_tx_1d", dtype=Int64),
        Field(name="nb_tx_7d", dtype=Int64),
        Field(name="nb_tx_30d", dtype=Int64),
        Field(name="risk_1d", dtype=Float64),
        Field(name="risk_7d", dtype=Float64),
        Field(name="risk_30d", dtype=Float64),
    ],
    source=_merchant_risk_source,
    online=True,
    description="The merchant's transaction counts and fraud shares, from the feedback known one delay period earlier",
)

_request = RequestSource(
    name="request",
    schema=[
        Field(name="amount", dtype=Float64),
        Field(name="event_time_millis", dtype=Int64),
    ],
)


@on_demand_feature_view(
    sources=[card_windows, _request],
    schema=[
        Field(name="amount_ratio", dtype=Float64),
        Field(name="is_night", dtype=Int64),
        Field(name="is_weekend", dtype=Int64),
    ],
    description="The request's amount over the card's mean amount in the last 7 days (1 for a card with no transaction in them), and whether it falls at night or on a weekend, in UTC",
)
def request_context(inputs: pd.DataFrame) -> pd.DataFrame:
    """Returns the amount ratio, the night flag and the weekend flag, computed each time the features are read."""
    count = inputs["count_7d"].where(inputs["count_7d"] > 0)
    mean = inputs["sum_7d"] / count
    hour = (inputs["event_time_millis"] // 3_600_000) % 24
    # The Unix epoch, day 0, was a Thursday, which is 3 when Monday is 0.
    weekday = (inputs["event_time_millis"] // 86_400_000 + 3) % 7
    out = pd.DataFrame()
    out["amount_ratio"] = (inputs["amount"] / mean).fillna(1.0)
    out["is_night"] = ((hour < 6) | (hour >= 22)).astype("int64")
    out["is_weekend"] = (weekday >= 5).astype("int64")
    return out


# One service for each model version: the features the model of Step 1, Training, reads.
fraud_v1 = FeatureService(
    name="fraud_v1",
    features=[
        card_windows,
        card_profile,
        merchant_profile,
        merchant_risk,
        request_context,
    ],
    description="The features of the fraud model",
)

OBJECTS = {
    "entities": [_card, _txn, _merchant],
    "data_sources": [
        _cards_source,
        _merchants_source,
        _card_windows_batch,
        card_windows_push,
        _merchant_risk_source,
        _request,
    ],
    "feature_views": [card_profile, merchant_profile, merchant_risk, card_windows],
    "on_demand_feature_views": [request_context],
    "feature_services": [fraud_v1],
}
