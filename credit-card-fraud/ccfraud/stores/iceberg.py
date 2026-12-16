"""The Iceberg tables of the `ccfraud` namespace: the simulation's tables, their keys and the reads.

The simulation writes `banks`, `merchants`, `cards`, `ground_truth`, `disputes` and `scenario_changes`.
The Flink job writes `transactions` and `card_windows`; its DDL in `ccfraud/jobs/00-ddl.sql` creates
them. The scoring client and the DAGs write the serving tables.
"""

from dataclasses import dataclass

# Imported first: `config` sets the PyIceberg environment variables, which PyIceberg reads when it is imported.
from ccfraud.core import config  # isort: skip

import pandas as pd
import pyarrow as pa
from pyiceberg.catalog import Catalog, load_catalog
from pyiceberg.expressions import BooleanExpression
from pyiceberg.table import Table

_TS = pa.timestamp("us")


@dataclass(frozen=True)
class _TableSpec:
    """One table that code of the project writes: its name, its columns and the columns that identify a row."""

    name: str
    schema: pa.Schema
    keys: tuple[str, ...]

    @property
    def identifier(self) -> str:
        """Returns the `namespace.table` name."""
        return f"{config.NAMESPACE}.{self.name}"


def _schema(*fields: tuple[str, pa.DataType]) -> pa.Schema:
    return pa.schema([pa.field(name, kind) for name, kind in fields])


# `timestamp` is the simulated time at which the row was written, so it is the time a Feast view
# reads each row at.
TABLES: dict[str, _TableSpec] = {
    spec.name: spec
    for spec in (
        _TableSpec(
            "banks",
            _schema(
                ("timestamp", _TS),
                ("bank_id", pa.string()),
                ("credit_rating", pa.int64()),
                ("days_since_bank_cr_changed", pa.int64()),
            ),
            ("bank_id",),
        ),
        _TableSpec(
            "merchants",
            _schema(
                ("timestamp", _TS),
                ("merchant_id", pa.string()),
                ("category", pa.string()),
                ("name", pa.string()),
                ("chargeback_rate_day", pa.float64()),
                ("chargeback_rate_week", pa.float64()),
                ("chargeback_rate_month", pa.float64()),
            ),
            ("merchant_id",),
        ),
        _TableSpec(
            "cards",
            _schema(
                ("timestamp", _TS),
                ("card_id", pa.string()),
                ("account_id", pa.string()),
                ("bank_id", pa.string()),
                ("home_lat", pa.float64()),
                ("home_lon", pa.float64()),
                ("debt_end_prev_month", pa.float64()),
                ("credit_rating", pa.int64()),
                ("days_since_bank_cr_changed", pa.int64()),
            ),
            ("card_id",),
        ),
        _TableSpec(
            "ground_truth",
            _schema(
                ("timestamp", _TS),
                ("txn_id", pa.string()),
                ("card_id", pa.string()),
                ("merchant_id", pa.string()),
                ("is_fraud", pa.int64()),
                ("fraud_kind", pa.string()),
                ("event_time_millis", pa.int64()),
            ),
            ("txn_id",),
        ),
        _TableSpec(
            "disputes",
            _schema(
                ("timestamp", _TS),
                ("txn_id", pa.string()),
                ("card_id", pa.string()),
                ("event_time_millis", pa.int64()),
                ("dispute_time_millis", pa.int64()),
            ),
            ("txn_id",),
        ),
    )
}
# The scoring client, the DAGs and the merchant-risk job write these. `scores` has a row for each
# transaction the client saw, declined or scored, with the champion's and the challenger's scores.
# `alerts` has the k cards a day with the highest risk, and `investigations` and `blocks` are what the
# investigators decide about them.
_SERVING_TABLES: dict[str, _TableSpec] = {
    spec.name: spec
    for spec in (
        _TableSpec(
            "scores",
            _schema(
                ("timestamp", _TS),
                ("txn_id", pa.string()),
                ("card_id", pa.string()),
                ("merchant_id", pa.string()),
                ("amount", pa.float64()),
                ("card_present", pa.bool_()),
                ("event_time_millis", pa.int64()),
                ("decision", pa.string()),
                ("features", pa.string()),
                ("rules_version", pa.string()),
                ("rule", pa.string()),
                ("rule_score", pa.float64()),
                ("champion_version", pa.string()),
                ("model_score", pa.float64()),
                ("risk", pa.float64()),
                ("driver_1", pa.string()),
                ("driver_2", pa.string()),
                ("driver_3", pa.string()),
                ("challenger_version", pa.string()),
                ("challenger_score", pa.float64()),
                ("challenger_risk", pa.float64()),
                ("latency_ms", pa.float64()),
            ),
            ("txn_id",),
        ),
        _TableSpec(
            "alerts",
            _schema(
                ("timestamp", _TS),
                ("day", pa.int64()),
                ("rank", pa.int64()),
                ("card_id", pa.string()),
                ("txn_id", pa.string()),
                ("risk", pa.float64()),
                ("model_score", pa.float64()),
                ("rule_score", pa.float64()),
                ("rule", pa.string()),
                ("champion_version", pa.string()),
                ("rules_version", pa.string()),
                ("driver_1", pa.string()),
                ("driver_2", pa.string()),
                ("driver_3", pa.string()),
            ),
            ("day", "card_id"),
        ),
        _TableSpec(
            "investigations",
            _schema(
                ("timestamp", _TS),
                ("txn_id", pa.string()),
                ("card_id", pa.string()),
                ("day", pa.int64()),
                ("investigated_at_millis", pa.int64()),
                ("outcome", pa.string()),
            ),
            ("txn_id", "day"),
        ),
        _TableSpec(
            "blocks",
            _schema(
                ("timestamp", _TS),
                ("card_id", pa.string()),
                ("day", pa.int64()),
                ("blocked_at_millis", pa.int64()),
            ),
            ("card_id",),
        ),
        # One row for each merchant for each day: its counts and fraud shares over windows that end one
        # delay period earlier, from the feedback known by `timestamp`.
        _TableSpec(
            "merchant_risk",
            _schema(
                ("timestamp", _TS),
                ("merchant_id", pa.string()),
                ("nb_tx_1d", pa.int64()),
                ("nb_tx_7d", pa.int64()),
                ("nb_tx_30d", pa.int64()),
                ("risk_1d", pa.float64()),
                ("risk_7d", pa.float64()),
                ("risk_30d", pa.float64()),
            ),
            ("merchant_id", "timestamp"),
        ),
        # The drift DAG writes a row for each day it reports on, so that a second run replaces the
        # reports instead of adding more.
        _TableSpec(
            "drift_days",
            _schema(
                ("timestamp", _TS),
                ("day", pa.int64()),
                ("as_of_millis", pa.int64()),
                ("champion_version", pa.string()),
                ("rows", pa.int64()),
                ("drifted_share", pa.float64()),
                ("drift_flagged", pa.bool_()),
                ("cp_at_k_feedback", pa.float64()),
                ("ap_feedback", pa.float64()),
                ("cp_at_k_truth", pa.float64()),
                ("ap_truth", pa.float64()),
                ("recall_feedback", pa.float64()),
                ("recall_truth", pa.float64()),
                ("drift_report", pa.string()),
            ),
            ("day", "as_of_millis"),
        ),
    )
}
# The sink creates this table itself from the first record, because its rows are one fixed change.
SCENARIO_CHANGES = f"{config.NAMESPACE}.scenario_changes"
# Every table of the namespace, for a reset.
_ALL_TABLES = (
    *[spec.identifier for spec in TABLES.values()],
    SCENARIO_CHANGES,
    *[spec.identifier for spec in _SERVING_TABLES.values()],
)
_FLINK_TABLES = ("transactions", "card_windows")
# A table that an earlier build of the project created and the project no longer uses.
_RETIRED_TABLES = ("labels",)


def get_catalog() -> Catalog:
    """Returns odctl's REST catalog, with its address and credentials read from the environment."""
    return load_catalog(config.CATALOG_NAME)


def load(name: str, catalog: Catalog | None = None) -> Table:
    """Loads a table of the namespace by its name, such as `transactions`.

    Args:
        name: The table's name.
        catalog: The catalog, or None for the project's.
    """
    return (catalog or get_catalog()).load_table(f"{config.NAMESPACE}.{name}")


def reset(catalog: Catalog | None = None) -> None:
    """Drops every table of the namespace and creates the simulation and serving tables empty."""
    catalog = catalog or get_catalog()
    catalog.create_namespace_if_not_exists(config.NAMESPACE)
    for identifier in (
        *_ALL_TABLES,
        *[f"{config.NAMESPACE}.{name}" for name in _RETIRED_TABLES],
    ):
        if catalog.table_exists(identifier):
            catalog.drop_table(identifier)
    drop_flink_tables(catalog)
    for spec in TABLES.values():
        catalog.create_table(spec.identifier, schema=spec.schema)
    ensure_serving_tables(catalog)


def reset_serving(catalog: Catalog | None = None) -> None:
    """Drops the serving tables and creates them empty, leaving the simulation and Flink tables as they are.

    Args:
        catalog: The catalog, or None for the project's.
    """
    catalog = catalog or get_catalog()
    for identifier in (
        *[spec.identifier for spec in _SERVING_TABLES.values()],
        *[f"{config.NAMESPACE}.{name}" for name in _RETIRED_TABLES],
    ):
        if catalog.table_exists(identifier):
            catalog.drop_table(identifier)
    ensure_serving_tables(catalog)


def ensure_serving_tables(catalog: Catalog | None = None) -> None:
    """Creates the serving tables when they do not exist. A table that exists is left as it is."""
    catalog = catalog or get_catalog()
    catalog.create_namespace_if_not_exists(config.NAMESPACE)
    for spec in _SERVING_TABLES.values():
        if not catalog.table_exists(spec.identifier):
            catalog.create_table(spec.identifier, schema=spec.schema)


def drop_flink_tables(catalog: Catalog | None = None) -> None:
    """Drops the two tables that the Flink job writes, so its next run creates them empty."""
    catalog = catalog or get_catalog()
    for name in _FLINK_TABLES:
        drop_table(name, catalog)


def drop_table(name: str, catalog: Catalog | None = None) -> None:
    """Drops a table of the namespace if it exists.

    Args:
        name: The table's name.
        catalog: The catalog, or None for the project's.
    """
    catalog = catalog or get_catalog()
    identifier = f"{config.NAMESPACE}.{name}"
    if catalog.table_exists(identifier):
        catalog.drop_table(identifier)


def row_count(name: str, catalog: Catalog | None = None) -> int:
    """Returns how many rows a table holds, or 0 when it does not exist.

    Args:
        name: The table's name.
        catalog: The catalog, or None for the project's.
    """
    catalog = catalog or get_catalog()
    identifier = f"{config.NAMESPACE}.{name}"
    if not catalog.table_exists(identifier):
        return 0
    return catalog.load_table(identifier).scan().count()


def held_rows(catalog: Catalog | None = None) -> dict[str, int]:
    """Returns the tables of the namespace that hold rows, with their row counts.

    These are the simulation's tables, the record of its changes, the Flink job's two tables and the serving tables.
    """
    catalog = catalog or get_catalog()
    names = (*TABLES, "scenario_changes", *_FLINK_TABLES, *_SERVING_TABLES)
    held = {}
    for name in names:
        count = row_count(name, catalog)
        if count:
            held[name] = count
    return held


def instant(millis: int) -> str:
    """Returns an instant as ISO-8601 text with a zone offset, for a filter on a `timestamptz` column.

    Args:
        millis: Epoch milliseconds.
    """
    return pd.Timestamp(millis, unit="ms", tz="UTC").isoformat()


def local_instant(millis: int) -> str:
    """Returns an instant as ISO-8601 text without a zone, for a filter on a `timestamp` column.

    Args:
        millis: Epoch milliseconds, read as UTC.
    """
    return pd.Timestamp(millis, unit="ms").isoformat()


def read(
    name: str,
    row_filter: str | BooleanExpression = "True",
    columns: tuple[str, ...] = ("*",),
    snapshot_id: int | None = None,
) -> pd.DataFrame:
    """Reads rows of a table that match a PyIceberg filter, as a DataFrame.

    Args:
        name: The table's name.
        row_filter: A PyIceberg filter, or `True` for every row.
        columns: The columns to read, or `("*",)` for all.
        snapshot_id: The snapshot to read, or None for the newest.
    """
    table = load(name)
    scan = table.scan(
        row_filter=row_filter, selected_fields=columns, snapshot_id=snapshot_id
    )
    return scan.to_pandas()


def _arrow(name: str, frame: pd.DataFrame) -> pa.Table:
    """Returns the frame as an Arrow table in the column order and types of a serving table."""
    return pa.Table.from_pandas(
        frame.reindex(columns=_SERVING_TABLES[name].schema.names).reset_index(
            drop=True
        ),
        schema=_SERVING_TABLES[name].schema,
        preserve_index=False,
    )


def append(name: str, frame: pd.DataFrame) -> None:
    """Appends rows to a serving table, in the table's own column order and types.

    Args:
        name: The table's name.
        frame: The rows to append.
    """
    if not frame.empty:
        load(name).append(_arrow(name, frame))


def replace(
    name: str, frame: pd.DataFrame, row_filter: str | BooleanExpression
) -> None:
    """Replaces the rows of a serving table that match a filter with the rows of a frame.

    A DAG that runs twice for the same day therefore leaves one set of rows, not two.

    Args:
        name: The table's name.
        frame: The new rows.
        row_filter: The filter that matches the rows to replace.
    """
    table = load(name)
    if frame.empty:
        table.delete(row_filter)
    else:
        table.overwrite(_arrow(name, frame), overwrite_filter=row_filter)
