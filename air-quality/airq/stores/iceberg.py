"""The four Iceberg tables of the `airq` namespace: their schemas, keys, properties and reads."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import NamedTuple

import pandas as pd
import pyarrow as pa
from pyiceberg.catalog import Catalog, load_catalog
from pyiceberg.expressions import BooleanExpression
from pyiceberg.table import Table

from airq.core import config

_SEED_PROPERTY = "airq.seed"
_FIRST_HOUR_PROPERTY = "airq.first_hour"
_END_DATE_PROPERTY = "airq.end_date"
_TS = pa.timestamp("us")


@dataclass(frozen=True)
class _TableSpec:
    """One table: its name in the namespace, its columns and the columns that identify a row."""

    name: str
    schema: pa.Schema
    keys: tuple[str, ...]

    @property
    def identifier(self) -> str:
        """Returns the `namespace.table` name."""
        return f"{config.NAMESPACE}.{self.name}"


class _StoredSettings(NamedTuple):
    """The seed, the first hour and the end date that the last reset stored on the tables."""

    seed: int
    first_hour: datetime
    end_date: date


def _schema(*fields: tuple[str, pa.DataType]) -> pa.Schema:
    return pa.schema([pa.field(name, kind) for name, kind in fields])


TABLES: dict[str, _TableSpec] = {
    spec.name: spec
    for spec in (
        _TableSpec(
            "observations",
            _schema(
                ("station_id", pa.string()),
                ("ts", _TS),
                ("temperature_2m", pa.float64()),
                ("wind_speed_10m", pa.float64()),
                ("precipitation", pa.float64()),
                ("pm2_5", pa.float64()),
            ),
            ("station_id", "ts"),
        ),
        _TableSpec(
            "weather_forecasts",
            _schema(
                ("station_id", pa.string()),
                ("ts", _TS),
                ("lead_days", pa.int64()),
                ("temperature_2m", pa.float64()),
                ("wind_speed_10m", pa.float64()),
                ("precipitation", pa.float64()),
            ),
            ("station_id", "ts", "lead_days"),
        ),
        _TableSpec(
            "daily_weather",
            _schema(
                ("station_id", pa.string()),
                ("lead_days", pa.int64()),
                ("day", _TS),
                ("temperature_2m_mean", pa.float64()),
                ("wind_speed_10m_mean", pa.float64()),
                ("wet_hours", pa.int64()),
            ),
            ("station_id", "lead_days", "day"),
        ),
        _TableSpec(
            "daily_air_quality",
            _schema(
                ("station_id", pa.string()),
                ("day", _TS),
                ("pm2_5", pa.float64()),
                ("is_weekend", pa.int64()),
                ("pm2_5_lag1", pa.float64()),
            ),
            ("station_id", "day"),
        ),
        _TableSpec(
            "predictions",
            _schema(
                ("station_id", pa.string()),
                ("as_of", _TS),
                ("day", _TS),
                ("lead_days", pa.int64()),
                ("model_version", pa.int64()),
                ("pm2_5_predicted", pa.float64()),
            ),
            ("station_id", "as_of", "day", "model_version"),
        ),
    )
}


def _feature_tables() -> tuple[str, ...]:
    """Returns the names of the tables the simulation writes: every table but `predictions`."""
    names = []
    for name in TABLES:
        if name != "predictions":
            names.append(name)
    return tuple(names)


# The simulation writes these four. The inference pipeline writes `predictions`.
FEATURE_TABLES = _feature_tables()


def get_catalog() -> Catalog:
    """Returns odctl's REST catalog, with its address and credentials read from the environment.

    Returns:
        The catalog named `config.CATALOG_NAME`.
    """
    return load_catalog(config.CATALOG_NAME)


def load(name: str, catalog: Catalog | None = None) -> Table:
    """Loads one of the four tables.

    Args:
        name: The table's name in the namespace.
        catalog: The catalog to load it from, `get_catalog()` by default.

    Returns:
        The table.
    """
    return (catalog or get_catalog()).load_table(TABLES[name].identifier)


def reset(
    seed: int, first_hour: datetime, end_date: date, catalog: Catalog | None = None
) -> None:
    """Drops and creates the four tables, storing the seed, the first hour and the end date on each.

    The predictions of the old data are dropped too, because they describe days that no longer exist.

    Args:
        seed: The seed of the world, stored on each table.
        first_hour: The first hour of the history, stored on each table.
        end_date: The run's last day of data, stored on each table.
        catalog: The catalog, `get_catalog()` by default.
    """
    catalog = catalog or get_catalog()
    catalog.create_namespace_if_not_exists(config.NAMESPACE)
    properties = {
        _SEED_PROPERTY: str(seed),
        _FIRST_HOUR_PROPERTY: first_hour.isoformat(),
        _END_DATE_PROPERTY: end_date.isoformat(),
    }
    if catalog.table_exists(TABLES["predictions"].identifier):
        catalog.drop_table(TABLES["predictions"].identifier)
    for name in FEATURE_TABLES:
        spec = TABLES[name]
        if catalog.table_exists(spec.identifier):
            catalog.drop_table(spec.identifier)
        catalog.create_table(spec.identifier, schema=spec.schema, properties=properties)


def ensure(name: str, catalog: Catalog | None = None) -> Table:
    """Returns a table, creating it first when it does not exist yet.

    Args:
        name: The table's name in the namespace.
        catalog: The catalog, `get_catalog()` by default.

    Returns:
        The table.
    """
    catalog = catalog or get_catalog()
    spec = TABLES[name]
    catalog.create_namespace_if_not_exists(config.NAMESPACE)
    return catalog.create_table_if_not_exists(spec.identifier, schema=spec.schema)


def stored_settings(catalog: Catalog | None = None) -> _StoredSettings:
    """Reads back the seed, the first hour and the end date that the last reset stored.

    Args:
        catalog: The catalog, `get_catalog()` by default.

    Returns:
        The seed, the first hour and the end date.

    Raises:
        LookupError: When the tables do not exist or carry no settings, so `--reset` is needed.
    """
    catalog = catalog or get_catalog()
    if not catalog.table_exists(TABLES["observations"].identifier):
        raise LookupError("The tables do not exist: run the load once with --reset")
    properties = load("observations", catalog).properties
    if _END_DATE_PROPERTY not in properties:
        raise LookupError(
            "The tables carry no end date, because an older build wrote them: run the load once with --reset"
        )
    return _StoredSettings(
        int(properties[_SEED_PROPERTY]),
        datetime.fromisoformat(properties[_FIRST_HOUR_PROPERTY]),
        date.fromisoformat(properties[_END_DATE_PROPERTY]),
    )


def read(
    name: str,
    row_filter: str | BooleanExpression = "True",
    columns: tuple[str, ...] = ("*",),
    snapshot_id: int | None = None,
) -> pd.DataFrame:
    """Reads rows of a table that match a PyIceberg filter, as a DataFrame.

    Args:
        name: The table's name in the namespace.
        row_filter: A PyIceberg filter, every row by default.
        columns: The columns to read, every column by default.
        snapshot_id: The snapshot to read, the current one by default.

    Returns:
        The rows.
    """
    table = load(name)
    scan = table.scan(
        row_filter=row_filter, selected_fields=columns, snapshot_id=snapshot_id
    )
    return scan.to_pandas()


def snapshot_id(name: str) -> int | None:
    """Returns the id of the table's current snapshot, or None when the table holds no data.

    Args:
        name: The table's name in the namespace.

    Returns:
        The snapshot id, or None.
    """
    current = load(name).current_snapshot()
    return current.snapshot_id if current else None
