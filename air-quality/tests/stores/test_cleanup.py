import requests

from airq.core import config
from airq.stores import airflow, cleanup, s3


class FakeS3:
    """Holds keys in memory, as the bucket's paginated list and batch delete see them."""

    def __init__(self, keys):
        self.keys = set(keys)

    def get_paginator(self, name):
        return self

    def paginate(self, Bucket, Prefix):
        return [{"Contents": [{"Key": k} for k in self.keys if k.startswith(Prefix)]}]

    def delete_objects(self, Bucket, Delete):
        self.keys -= {item["Key"] for item in Delete["Objects"]}


def test_the_cleanup_deletes_the_project_dag_files_and_keeps_other_projects_files(
    monkeypatch,
):
    prefix = config.DAG_PREFIX
    foreign = {
        f"{prefix}/liu_nasdaq_nn_retrain.py",
        f"{prefix}/ch06/nasdaq_train.py",
        f"{prefix}/odctl_catalog.py",
    }
    fake = FakeS3(foreign | set(s3.dag_files()))
    monkeypatch.setattr(s3, "client", lambda: fake)

    def no_airflow():
        raise requests.ConnectionError

    monkeypatch.setattr(airflow, "headers", no_airflow)
    cleanup.remove_airflow()
    assert fake.keys == foreign
