import requests

from airq.core import config
from airq.stores import airflow, cleanup, s3


class FakeObjects:
    """The objects of a bucket under a prefix, as boto3's collection lists and deletes them."""

    def __init__(self, keys, prefix):
        self.keys = keys
        self.prefix = prefix

    def __iter__(self):
        return iter(sorted(self.matching()))

    def matching(self):
        matching = []
        for key in self.keys:
            if key.startswith(self.prefix):
                matching.append(key)
        return matching

    def delete(self):
        self.keys.difference_update(self.matching())


class FakeBucket:
    """Holds keys in memory, as the bucket's `objects.filter(Prefix=...)` sees them."""

    def __init__(self, keys):
        self.keys = set(keys)
        self.objects = self

    def filter(self, Prefix):
        return FakeObjects(self.keys, Prefix)


def test_the_cleanup_deletes_the_project_dag_files_and_keeps_other_projects_files(
    monkeypatch,
):
    prefix = config.DAG_PREFIX
    foreign = {
        f"{prefix}/liu_nasdaq_nn_retrain.py",
        f"{prefix}/ch06/nasdaq_train.py",
        f"{prefix}/odctl_catalog.py",
    }
    fake = FakeBucket(foreign | set(s3.dag_files()))
    monkeypatch.setattr(s3, "bucket", lambda name: fake)

    def no_airflow():
        raise requests.ConnectionError

    monkeypatch.setattr(airflow, "headers", no_airflow)
    cleanup.remove_airflow()
    assert fake.keys == foreign
