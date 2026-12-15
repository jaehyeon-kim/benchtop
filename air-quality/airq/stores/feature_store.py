"""The Feast definitions and the command that plans and applies them.

    python -m airq.stores.feature_store plan v1     # print the registry diff, change nothing
    python -m airq.stores.feature_store apply v1    # register entities and the weather view
    python -m airq.stores.feature_store apply v2    # add the calendar view

Feast is offline only here: the registry is in PostgreSQL, the offline store is DuckDB reading
Iceberg in the caller's process, and no online store is used.
"""

import argparse
import warnings
from datetime import timedelta

import pandas as pd
from feast import (
    Entity,
    FeatureStore,
    FeatureView,
    Field,
    Project,
    RepoConfig,
    RequestSource,
    ValueType,
)
from feast.diff.registry_diff import FeastObjectType, TransitionType
from feast.infra.data_sources.contrib.iceberg_catalog.iceberg_source import (
    IcebergSource,
)
from feast.on_demand_feature_view import on_demand_feature_view
from feast.repo_contents import RepoContents
from feast.repo_operations import apply_total_with_repo_instance
from feast.types import Float64, Int64, UnixTimestamp

from airq.core import config

_VERSIONS = ("v1", "v2")

# Feast warns that on-demand views do not scale for large offline reads. The calendar view reads
# one day for each row, so the warning does not apply here.
warnings.filterwarnings(
    "ignore", message="On demand feature view is an experimental feature"
)

station = Entity(
    name="station",
    join_keys=["station_id"],
    value_type=ValueType.STRING,
    description="The air quality station that measures PM2.5 and receives the forecasts",
)
lead = Entity(
    name="lead",
    join_keys=["lead_days"],
    value_type=ValueType.INT64,
    description="How many days before the day the forecast was issued, from 1 to 7",
)

_daily_weather = IcebergSource(
    name="daily_weather",
    # An empty warehouse and the catalog name `odctl` make PyIceberg read the catalog's address
    # and credentials from the PYICEBERG_CATALOG__ODCTL__* variables (odctl's `feast` notes).
    warehouse="",
    namespace=config.NAMESPACE,
    table="daily_weather",
    catalog_name=config.CATALOG_NAME,
    timestamp_field="day",
)

weather_v1 = FeatureView(
    name="weather_v1",
    entities=[station, lead],
    # A row is stamped with the day it forecasts, and the training and inference joins ask for
    # that day exactly, so a row never serves another day.
    ttl=timedelta(hours=12),
    schema=[
        Field(name="temperature_2m_mean", dtype=Float64),
        Field(name="wind_speed_10m_mean", dtype=Float64),
        Field(name="wet_hours", dtype=Int64),
    ],
    source=_daily_weather,
    online=False,
    description="The mean temperature, mean wind speed and wet hours of one day, as forecast at one lead",
)

_calendar_request = RequestSource(
    name="calendar_request",
    schema=[Field(name="day", dtype=UnixTimestamp)],
)


@on_demand_feature_view(
    name="calendar_v2",
    sources=[_calendar_request],
    schema=[Field(name="is_weekend", dtype=Int64)],
    description="Whether the day is a Saturday or a Sunday, worked out from the day itself",
)
def _calendar_v2(inputs: pd.DataFrame) -> pd.DataFrame:
    """Returns 1 for a Saturday or a Sunday and 0 for any other day, for days with no stored row."""
    out = pd.DataFrame()
    out["is_weekend"] = (
        pd.to_datetime(inputs["day"], utc=True).dt.dayofweek >= 5
    ).astype("int64")
    return out


def _repo_config() -> RepoConfig:
    """Returns the repository configuration: PostgreSQL registry, DuckDB offline store, no online store."""
    return RepoConfig(
        project=config.FEAST_PROJECT,
        provider="local",
        registry={
            "registry_type": "sql",
            "path": config.FEAST_REGISTRY,
            "cache_ttl_seconds": 0,
        },
        offline_store={"type": "duckdb"},
        online_store=None,
        entity_key_serialization_version=3,
    )


def get_store() -> FeatureStore:
    """Returns the feature store that reads the registry in PostgreSQL.

    Returns:
        The feature store.
    """
    return FeatureStore(config=_repo_config())


def repo_contents(version: str) -> RepoContents:
    """Returns the objects a version of the project defines: v1 is the weather view, v2 adds the calendar view.

    Args:
        version: `v1` or `v2`.

    Returns:
        The entities, sources and views of the version.

    Raises:
        ValueError: When the version is not `v1` or `v2`.
    """
    if version not in _VERSIONS:
        raise ValueError(f"version must be one of {_VERSIONS}, not {version!r}")
    views = [_calendar_v2] if version == "v2" else []
    return RepoContents(
        projects=[Project(name=config.FEAST_PROJECT)],
        data_sources=[_daily_weather, _calendar_request],
        feature_views=[weather_v1],
        on_demand_feature_views=views,
        stream_feature_views=[],
        label_views=[],
        entities=[station, lead],
        feature_services=[],
        permissions=[],
    )


def _project_first(diff) -> tuple[bool, str, str]:
    """Returns the sort key of one diff of the registry: the project first, then each kind by name."""
    return (
        diff.feast_object_type != FeastObjectType.PROJECT,
        diff.feast_object_type.value,
        diff.name,
    )


def _is_unchanged_of_ours(diff) -> bool:
    """Returns whether a diff is an entity or a view that stays as it is, and that this project defines."""
    is_unchanged = diff.transition_type == TransitionType.UNCHANGED
    is_entity_or_view = diff.feast_object_type in (
        FeastObjectType.ENTITY,
        FeastObjectType.FEATURE_VIEW,
    )
    # Feast adds its own `__dummy` entity for views without one, and it is not ours.
    return is_unchanged and is_entity_or_view and diff.name != "__dummy"


def plan(version: str) -> str:
    """Returns what applying a version would change in the registry, and changes nothing.

    Feast prints only the changes. A last line names the entities and views that stay as they are,
    which is how a reader sees that adding v2 leaves `weather_v1` alone.

    Args:
        version: `v1` or `v2`.

    Returns:
        Feast's diff, then a line `Unchanged:` with the names that stay as they are.

    Raises:
        ValueError: When the version is not `v1` or `v2`.
    """
    registry_diff, _, _ = get_store().plan(repo_contents(version))
    # Feast builds the diff from sets, so its order changes between runs. Sort it, project first,
    # so every run prints the same lines in the same order.
    registry_diff.feast_object_diffs.sort(key=_project_first)
    unchanged = []
    for diff in registry_diff.feast_object_diffs:
        if _is_unchanged_of_ours(diff):
            unchanged.append(diff.name)
    return f"{registry_diff.to_string()}Unchanged: {', '.join(sorted(unchanged))}"


def _apply(version: str) -> None:
    """Registers a version's objects. Feast prints a `Deploying infrastructure for` line, not the diff."""
    store = get_store()
    # Feast's check of an Iceberg source calls the REST catalog at the address stored in the
    # source. The source has none, so one registry serves your machine and Airflow's container,
    # and PyIceberg takes the address from the environment of whichever reads the table.
    apply_total_with_repo_instance(
        store,
        config.FEAST_PROJECT,
        store.registry,
        repo_contents(version),
        skip_source_validation=True,
    )


def main() -> None:
    """Parses the command line and runs `plan` or `apply`."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["plan", "apply"])
    parser.add_argument("version", choices=_VERSIONS)
    args = parser.parse_args()
    if args.command == "plan":
        print(plan(args.version))
    else:
        _apply(args.version)


if __name__ == "__main__":
    main()
