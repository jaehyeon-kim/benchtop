"""The Feast repository: the registry on your machine, and the copy the feature server loads.

    python -m ccfraud.stores.feature_store plan     # print the registry diff, change nothing
    python -m ccfraud.stores.feature_store apply    # register the objects, publish the repository

Feast reads Iceberg through DuckDB in the caller's process, keeps its registry in PostgreSQL and
serves online values from Valkey. The definitions are in `ccfraud/feature_repo/definitions.py`.
"""

import argparse
import subprocess
import time
from pathlib import Path

import requests
from feast import FeatureStore, Project, RepoConfig
from feast.feature_view import DUMMY_ENTITY
from feast.infra.online_stores.redis import RedisOnlineStore
from feast.repo_contents import RepoContents
from feast.repo_operations import apply_total_with_repo_instance

from ccfraud.core import config
from ccfraud.feature_repo import definitions
from ccfraud.stores import s3

_REPO_DIR = Path(definitions.__file__).parent
# The feature server loads its repository from this prefix and checks it every 15 seconds.
_REPO_BUCKET = "feast"
_REPO_PREFIX = "repo"
_REPO_FILES = ("feature_store.yaml", "definitions.py")


def _repo_config() -> RepoConfig:
    """Returns the configuration your machine uses: PostgreSQL registry, DuckDB offline, Valkey online."""
    return RepoConfig(
        project=config.FEAST_PROJECT,
        provider="local",
        registry={
            "registry_type": "sql",
            "path": config.FEAST_REGISTRY,
            "cache_ttl_seconds": 0,
        },
        offline_store={"type": "duckdb"},
        online_store={
            "type": "redis",
            "connection_string": config.FEAST_ONLINE_STORE,
        },
        entity_key_serialization_version=3,
        # Your machine's store logs to MLflow. The feature server's file has no such block.
        mlflow={
            "enabled": True,
            "tracking_uri": config.MLFLOW_URI,
            "auto_log_entity_df": True,
        },
    )


def get_store() -> FeatureStore:
    """Returns the feature store that reads the registry in PostgreSQL."""
    return FeatureStore(config=_repo_config())


def _repo_contents() -> RepoContents:
    """Returns every object the definitions file declares, and Feast's placeholder entity.

    `feast apply` always adds the placeholder `__dummy`. The feature server looks it up when it reads
    an on-demand view, and fails with `EntityNotFoundException` when the registry lacks it.
    """
    objects = definitions.OBJECTS
    return RepoContents(
        projects=[Project(name=config.FEAST_PROJECT)],
        data_sources=objects["data_sources"],
        feature_views=objects["feature_views"],
        on_demand_feature_views=objects["on_demand_feature_views"],
        stream_feature_views=[],
        label_views=[],
        entities=[*objects["entities"], DUMMY_ENTITY],
        feature_services=objects["feature_services"],
        permissions=[],
    )


def _plan() -> str:
    """Returns what applying the definitions would change in the registry, and changes nothing."""
    registry_diff, _, _ = get_store().plan(_repo_contents())
    return registry_diff.to_string()


def _apply() -> None:
    """Registers the objects, then publishes the repository for the feature server."""
    store = get_store()
    # Feast's check of an Iceberg source calls the REST catalog at the address stored in the
    # source. The source has none, so one registry serves your machine and the containers, and
    # PyIceberg takes the address from the environment of whichever reads the table.
    apply_total_with_repo_instance(
        store,
        config.FEAST_PROJECT,
        store.registry,
        _repo_contents(),
        skip_source_validation=True,
    )
    _upload_repo()


def _upload_repo() -> None:
    """Uploads the repository files to the prefix the feature server loads, and waits for the server.

    The server checks the prefix every 15 seconds and restarts Feast when a file changed. A client
    that posts during the restart loses its requests, so the wait ends only after the server has
    loaded the new files and answers for this project. Files that did not change cause no restart.

    Raises:
        TimeoutError: When the server has not restarted and answered within two minutes.
    """
    bucket = s3.resource().Bucket(_REPO_BUCKET)
    before = _etags(bucket)
    loads = _server_loads()
    for name in _REPO_FILES:
        bucket.upload_file(str(_REPO_DIR / name), f"{_REPO_PREFIX}/{name}")
    if _etags(bucket) == before:
        return
    deadline = time.monotonic() + 120
    while _server_loads() == loads or not serves_project():
        if time.monotonic() > deadline:
            raise TimeoutError(
                "feast-serve did not load the ccfraud repository in 2 minutes"
            )
        time.sleep(5)


def _etags(bucket) -> dict[str, str]:
    """Returns the ETag of each repository file in the bucket, so a change can be told from a re-upload."""
    etags = {}
    for item in bucket.objects.filter(Prefix=f"{_REPO_PREFIX}/"):
        etags[item.key] = item.e_tag
    return etags


def _server_loads() -> int:
    """Returns how many times the feature server has loaded its repository from S3."""
    logs = subprocess.run(
        ["docker", "logs", "feast-serve"], capture_output=True, text=True, check=False
    )
    return (logs.stdout + logs.stderr).count(
        f"Feature repository: s3://{_REPO_BUCKET}/{_REPO_PREFIX}"
    )


def serves_project() -> bool:
    """Returns whether the feature server serves the `card_windows` view of this project."""
    try:
        reply = requests.post(
            f"{config.FEAST_SERVE_URL}/get-online-features",
            json={
                "features": ["card_windows:sum_10m"],
                "entities": {"txn_id": ["probe"]},
            },
            timeout=10,
        )
    except requests.RequestException:
        return False
    return reply.status_code == 200


def clear_card_windows() -> None:
    """Deletes the online values of the `card_windows` view and leaves the other views' values.

    Feast's Redis store keeps one hash for each entity key, with every view's features as its
    fields, so deleting by key would also delete the card and merchant profiles. The store's own
    `delete_table` removes only the fields of one view. It takes the view from the registry,
    because a view built from the definitions file has no join keys until Feast resolves its
    entities, and the store scans for keys by them.
    """
    store = get_store()
    view = store.get_feature_view(definitions.card_windows.name)
    RedisOnlineStore().delete_table(store.config, view)


def main() -> None:
    """Parses the command line and runs `_plan` or `_apply`."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["plan", "apply"])
    args = parser.parse_args()
    if args.command == "plan":
        print(_plan())
    else:
        _apply()


if __name__ == "__main__":
    main()
