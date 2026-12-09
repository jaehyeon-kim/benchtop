"""The four Iceberg tables of the `airq` namespace: their schemas, keys, properties and reads."""

from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import pyarrow as pa
from pyiceberg.catalog import Catalog, load_catalog
from pyiceberg.expressions import BooleanExpression
from pyiceberg.table import Table

from airq.core import config

SEED_PROPERTY = "airq.seed"
FIRST_HOUR_PROPERTY = "airq.first_hour"
TS = pa.timestamp("us")


@dataclass(frozen=True)
class TableSpec:
    """One table: its name in the namespace, its columns and the columns that identify a row."""

    name: str
    schema: pa.Schema
    keys: tuple[str, ...]

    @property
    def identifier(self) -> str:
        """Returns the `namespace.table` name."""
        return f"{config.NAMESPACE}.{self.name}"


def _schema(*fields: tuple[str, pa.DataType]) -> pa.Schema:
    return pa.schema([pa.field(name, kind) for name, kind in fields])


TABLES: dict[str, TableSpec] = {
    spec.name: spec
    for spec in (
        TableSpec(
            "observations",
            _schema(
                ("station_id", pa.string()),
                ("ts", TS),
                ("temperature_2m", pa.float64()),
                ("wind_speed_10m", pa.float64()),
                ("precipitation", pa.float64()),
                ("pm2_5", pa.float64()),
            ),
            ("station_id", "ts"),
        ),
        TableSpec(
            "weather_forecasts",
            _schema(
                ("station_id", pa.string()),
                ("ts", TS),
                ("lead_days", pa.int64()),
                ("temperature_2m", pa.float64()),
                ("wind_speed_10m", pa.float64()),
                ("precipitation", pa.float64()),
            ),
            ("station_id", "ts", "lead_days"),
        ),
        TableSpec(
            "daily_weather",
            _schema(
                ("station_id", pa.string()),
                ("lead_days", pa.int64()),
                ("day", TS),
                ("temperature_2m_mean", pa.float64()),
                ("wind_speed_10m_mean", pa.float64()),
                ("wet_hours", pa.int64()),
            ),
            ("station_id", "lead_days", "day"),
        ),
        TableSpec(
            "daily_air_quality",
            _schema(
                ("station_id", pa.string()),
                ("day", TS),
                ("pm2_5", pa.float64()),
                ("is_weekend", pa.int64()),
                ("pm2_5_lag1", pa.float64()),
            ),
            ("station_id", "day"),
        ),
        TableSpec(
            "predictions",
            _schema(
                ("station_id", pa.string()),
                ("as_of", TS),
                ("day", TS),
                ("lead_days", pa.int64()),
                ("model_version", pa.int64()),
                ("pm2_5_predicted", pa.float64()),
            ),
            ("station_id", "as_of", "day", "model_version"),
        ),
    )
}
# The simulation writes these four. The inference pipeline writes `predictions`.
FEATURE_TABLES = tuple(name for name in TABLES if name != "predictions")


def get_catalog() -> Catalog:
    """Returns odctl's REST catalog, with its address and credentials read from the environment."""
    return load_catalog(config.CATALOG_NAME)


def load(name: str, catalog: Catalog | None = None) -> Table:
    """Loads one of the four tables."""
    return (catalog or get_catalog()).load_table(TABLES[name].identifier)


def reset(seed: int, first_hour: datetime, catalog: Catalog | None = None) -> None:
    """Drops and creates the four tables, storing the seed and the first hour on each.

    The predictions of the old data are dropped too, because they describe days that no longer exist.
    """
    catalog = catalog or get_catalog()
    catalog.create_namespace_if_not_exists(config.NAMESPACE)
    properties = {SEED_PROPERTY: str(seed), FIRST_HOUR_PROPERTY: first_hour.isoformat()}
    if catalog.table_exists(TABLES["predictions"].identifier):
        catalog.drop_table(TABLES["predictions"].identifier)
    for name in FEATURE_TABLES:
        spec = TABLES[name]
        if catalog.table_exists(spec.identifier):
            catalog.drop_table(spec.identifier)
        catalog.create_table(spec.identifier, schema=spec.schema, properties=properties)


def ensure(name: str, catalog: Catalog | None = None) -> Table:
    """Returns a table, creating it first when it does not exist yet."""
    catalog = catalog or get_catalog()
    spec = TABLES[name]
    catalog.create_namespace_if_not_exists(config.NAMESPACE)
    return catalog.create_table_if_not_exists(spec.identifier, schema=spec.schema)


def stored_settings(catalog: Catalog | None = None) -> tuple[int, datetime]:
    """Reads back the seed and the first hour that the last reset stored.

    Raises:
        LookupError: When the tables do not exist or carry no settings, so `--reset` is needed.
    """
    catalog = catalog or get_catalog()
    if not catalog.table_exists(TABLES["observations"].identifier):
        raise LookupError("The tables do not exist: run the load once with --reset")
    properties = load("observations", catalog).properties
    return int(properties[SEED_PROPERTY]), datetime.fromisoformat(
        properties[FIRST_HOUR_PROPERTY]
    )


def read(
    name: str,
    row_filter: str | BooleanExpression = "True",
    columns: tuple[str, ...] = ("*",),
    snapshot_id: int | None = None,
) -> pd.DataFrame:
    """Reads rows of a table that match a PyIceberg filter, as a DataFrame."""
    table = load(name)
    scan = table.scan(
        row_filter=row_filter, selected_fields=columns, snapshot_id=snapshot_id
    )
    return scan.to_pandas()


def snapshot_id(name: str) -> int | None:
    """Returns the id of the table's current snapshot, or None when the table holds no data."""
    current = load(name).current_snapshot()
    return current.snapshot_id if current else None
