"""Removes everything this project has written, and keeps the services running.

python -m airq.stores.cleanup

It returns the stack to the state straight after `python -m airq.stack up`, so the steps can be
run again from the start. It removes only this project's objects:

- Airflow: this project's DAG and package files in `s3://airflow/dags`, keeping other projects'
  files there, then the DAGs and their run history.
- MLflow: the registered model, the prompt, the evaluation dataset, and the runs, logged models,
  traces and artifact files of the two experiments. The experiments stay, empty, because MLflow
  does not let a deleted experiment's name be used again.
- Feast: the project's entities and views, and their version history.
- Iceberg: every table in the namespace, the namespace, and their files.

Airflow goes first, so no scheduled run writes while the rest is removed. A part that is already
gone is skipped, so running it twice is safe.
"""

import argparse
import time
from collections.abc import Callable

import mlflow
import requests
from feast.errors import ProjectNotFoundException, ProjectObjectNotFoundException
from feast.infra.registry.sql import feature_view_version_history
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sqlalchemy import delete

from airq.core import config
from airq.stores import airflow, feature_store, iceberg, s3

STALE_SECONDS = 120  # how long Airflow may take to notice that a DAG's file is gone
DAG_IDS = ["airq_features", "airq_training", "airq_inference", "airq_assistant_eval"]


def delete_prefix(
    bucket: str, prefix: str, only: Callable[[str], bool] | None = None
) -> int:
    """Deletes the objects under a prefix and returns how many it deleted.

    Args:
        bucket: The bucket.
        prefix: The prefix whose objects are deleted.
        only: When given, only the keys it returns True for are deleted.
    """
    client = s3.client()
    count = 0
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        keys = [
            {"Key": item["Key"]}
            for item in page.get("Contents", [])
            if only is None or only(item["Key"])
        ]
        if keys:
            client.delete_objects(Bucket=bucket, Delete={"Objects": keys})
            count += len(keys)
    return count


def remove_airflow() -> None:
    """Deletes the DAG files, waits until Airflow marks each DAG stale, then deletes the DAGs.

    A DAG whose file still exists would be listed again, so the files go first. Only this
    project's files are deleted; other projects' files under the DAG prefix stay.
    """
    files = delete_prefix(
        config.DAG_BUCKET, f"{config.DAG_PREFIX}/", only=s3.is_project_key
    )
    try:
        headers = airflow.headers()
    except requests.ConnectionError:
        print(
            f"Airflow: deleted {files} DAG files; Airflow does not answer, so no DAG records"
        )
        return
    deleted = 0
    for dag_id in DAG_IDS:
        url = f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}"
        deadline = time.monotonic() + STALE_SECONDS
        while True:
            reply = requests.get(url, headers=headers, timeout=airflow.TIMEOUT)
            if reply.status_code == 404:
                break
            if reply.json().get("is_stale") or time.monotonic() > deadline:
                requests.delete(
                    url, headers=headers, timeout=airflow.TIMEOUT
                ).raise_for_status()
                deleted += 1
                break
            time.sleep(5)
    print(f"Airflow: deleted {files} DAG files and {deleted} DAGs with their runs")


def remove_mlflow() -> None:
    """Deletes the model, the prompt, the dataset, and the contents of both experiments."""
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    client = MlflowClient()
    deleted = []
    for name, remove, kind in (
        (config.MODEL_NAME, client.delete_registered_model, "the model"),
        (config.PROMPT_NAME, client.delete_prompt, "the prompt"),
    ):
        try:
            remove(name)
            deleted.append(kind)
        except MlflowException:
            pass  # not registered
    try:
        dataset = mlflow.genai.datasets.get_dataset(name=config.DATASET_NAME)
        mlflow.genai.datasets.delete_dataset(dataset_id=dataset.dataset_id)
        deleted.append("the dataset")
    except MlflowException:
        pass  # not created
    runs = files = traces = 0
    for name in (config.EXPERIMENT, config.ASSISTANT_EXPERIMENT):
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            continue
        ids = [experiment.experiment_id]
        traces += client.delete_traces(
            experiment.experiment_id, max_timestamp_millis=int(time.time() * 1000)
        )
        for model in mlflow.search_logged_models(ids, output_format="list"):
            client.delete_logged_model(model.model_id)
        for run in mlflow.search_runs(ids, output_format="list"):
            client.delete_run(run.info.run_id)
            runs += 1
        files += delete_prefix("mlflow", f"{experiment.experiment_id}/")
    deleted += [f"{runs} runs", f"{traces} traces", f"{files} files"]
    print(f"MLflow: deleted {', '.join(deleted)}")


def remove_feast() -> None:
    """Deletes the project, and the views' version history, which `delete_project` leaves."""
    store = feature_store.get_store()
    found = True
    try:
        store.delete_project(config.FEAST_PROJECT)
    except (ProjectNotFoundException, ProjectObjectNotFoundException):
        found = False  # not registered

    with store.registry.write_engine.begin() as conn:
        conn.execute(
            delete(feature_view_version_history).where(
                feature_view_version_history.c.project_id == config.FEAST_PROJECT
            )
        )
    print(
        f"Feast: deleted the project {config.FEAST_PROJECT}"
        if found
        else f"Feast: no project {config.FEAST_PROJECT} to delete"
    )


def remove_iceberg() -> None:
    """Drops every table in the namespace and the namespace, then deletes their files."""
    catalog = iceberg.get_catalog()
    tables = (
        catalog.list_tables(config.NAMESPACE)
        if catalog.namespace_exists(config.NAMESPACE)
        else []
    )
    for identifier in tables:
        catalog.drop_table(identifier)
    if catalog.namespace_exists(config.NAMESPACE):
        catalog.drop_namespace(config.NAMESPACE)
    files = delete_prefix("warehouse", f"{config.NAMESPACE}/")
    print(f"Iceberg: dropped {len(tables)} tables and deleted {files} files")


def main() -> None:
    """Parses the command line, so `--help` prints this text and removes nothing, then removes."""
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    remove_airflow()
    remove_mlflow()
    remove_feast()
    remove_iceberg()


if __name__ == "__main__":
    main()
