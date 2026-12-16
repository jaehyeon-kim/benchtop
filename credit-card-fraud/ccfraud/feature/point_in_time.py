"""Checks the point-in-time read of `card_windows`, and what a renamed Flink column does to it.

python -m ccfraud.feature.point_in_time

The checks use a throwaway Feast repository in a temporary folder, with its own file registry, so
they change nothing in the project's registry. Its `card_windows` view has the same fields as the
project's, and reads an Iceberg table of the namespace: the real `card_windows`, and a copy of it
with one column renamed.

The first check asks for each sampled transaction's features 1 ms before its own time, at it and one
hour after it. A read 1 ms before must return nothing, because the transaction's row is dated later,
so it shows that no later row is read. A read at it or after it must return the row. The second check
reads the renamed column with `enable_validation` on and off.
The DuckDB offline store stops with the same error in both, so the setting adds no check there.
"""

import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import Entity, FeatureStore, FeatureView, Field, RepoConfig, ValueType
from feast.types import Float64, Int64

from ccfraud.core import config
from ccfraud.feature_repo import definitions
from ccfraud.stores import iceberg

_RENAMED = "card_windows_renamed"
_SAMPLE = 300


def _make_view(table: str, entity: Entity, validate: bool = True) -> FeatureView:
    """Returns a `card_windows` view over a table, with the schema and validation of the project's."""
    return FeatureView(
        name="card_windows",
        entities=[entity],
        ttl=timedelta(days=365),
        schema=[
            Field(
                name=name,
                dtype=Int64
                if name.startswith("count_") or name == "time_since_last_trans"
                else Float64,
            )
            for name in config.FEATURE_COLUMNS
        ],
        source=definitions.iceberg_source(table, "event_time"),
        enable_validation=validate,
    )


def _make_store(folder: str) -> FeatureStore:
    """Returns a feature store whose registry and online store are files in a folder."""
    return FeatureStore(
        config=RepoConfig(
            project="pit",
            provider="local",
            registry=str(Path(folder) / "registry.db"),
            online_store={"type": "sqlite", "path": str(Path(folder) / "online.db")},
            offline_store={"type": "duckdb"},
            entity_key_serialization_version=3,
        )
    )


def requests(windows: pd.DataFrame) -> pd.DataFrame:
    """Returns request times for the sampled rows: 1 ms before each row's own time, at it, and an hour after it."""
    sample = windows.sort_values(["txn_id"]).iloc[:: max(1, len(windows) // _SAMPLE)]
    asked = [
        sample.assign(event_timestamp=sample["event_time"] + offset)
        for offset in (
            pd.Timedelta(-1, unit="ms"),
            pd.Timedelta(0),
            pd.Timedelta(1, unit="h"),
        )
    ]
    return pd.concat(asked)[["txn_id", "event_timestamp"]].reset_index(drop=True)


def expected_rows(windows: pd.DataFrame, asked: pd.DataFrame) -> pd.DataFrame:
    """Returns for each request the transaction's row when it is dated at or before the request, else nulls."""
    both = asked.merge(windows, on="txn_id", how="left")
    later = both["event_time"] > both["event_timestamp"]
    both.loc[later, config.FEATURE_COLUMNS] = None
    return both


def _read(store: FeatureStore, asked: pd.DataFrame) -> pd.DataFrame:
    """Reads the ten features of `card_windows` as of each request time."""
    names = [f"card_windows:{name}" for name in config.FEATURE_COLUMNS]
    return store.get_historical_features(entity_df=asked, features=names).to_df()


def _wrong_values(got: pd.DataFrame, want: pd.DataFrame) -> int:
    """Returns how many feature values of Feast's read differ from the as-of join, nulls included."""
    merged = got.merge(want, on=["txn_id", "event_timestamp"], suffixes=("", "_want"))
    wrong = 0
    for name in config.FEATURE_COLUMNS:
        a, b = merged[name].astype(float), merged[f"{name}_want"].astype(float)
        wrong += int(((a - b).abs() > 1e-6).sum() + (a.isna() != b.isna()).sum())
    return wrong


def _renamed_reads(
    store: FeatureStore, entity: Entity, asked: pd.DataFrame
) -> dict[str, object]:
    """Reads the table with a renamed column, with `enable_validation` on and off, and returns each result."""
    out: dict[str, object] = {}
    for validate in (True, False):
        store.apply([_make_view(_RENAMED, entity, validate)])
        label = f"read of a renamed column, enable_validation={validate}"
        try:
            _read(store, asked.iloc[:5])
            out[label] = "no error"
        except Exception as error:  # noqa: BLE001 - the error is the result
            out[label] = f"{type(error).__name__}: {str(error)[:120]}"
    return out


def _run() -> dict[str, object]:
    """Runs both checks and returns what they found."""
    windows = iceberg.read("card_windows")
    windows["event_time"] = pd.to_datetime(windows["event_time"], utc=True)
    asked = requests(windows)
    entity = Entity(name="txn", join_keys=["txn_id"], value_type=ValueType.STRING)
    catalog = iceberg.get_catalog()
    iceberg.drop_table(_RENAMED, catalog)
    arrow = iceberg.load("card_windows", catalog).scan().to_arrow()
    arrow = arrow.rename_columns(
        ["sum_10min" if c == "sum_10m" else c for c in arrow.column_names]
    )
    try:
        catalog.create_table(
            f"{config.NAMESPACE}.{_RENAMED}", schema=arrow.schema
        ).append(arrow)
        with tempfile.TemporaryDirectory() as folder:
            store = _make_store(folder)
            store.apply([entity, _make_view("card_windows", entity)])
            wrong = _wrong_values(_read(store, asked), expected_rows(windows, asked))
            out: dict[str, object] = {
                "requests": len(asked),
                "values that differ from the transaction's row, or from nothing before its time": wrong,
            }
            out.update(_renamed_reads(store, entity, asked))
    finally:
        iceberg.drop_table(_RENAMED, catalog)
    return out


def main() -> None:
    """Prints what the checks found."""
    for name, value in _run().items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
