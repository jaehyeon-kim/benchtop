from types import SimpleNamespace

from airq.core import config
from airq.stores import s3


def _is_data_file(path):
    return path.is_file() and path.suffix not in (".py", ".pyc")


def test_the_dag_upload_holds_the_data_files_the_package_reads():
    """The evaluation DAG builds the judge, whose prompt reads judge_labels.json."""
    keys = s3.dag_files()
    assert f"{config.DAG_PREFIX}/airq/app/judge_labels.json" in keys
    for path in (config.PROJECT_ROOT / "airq").rglob("*"):
        if _is_data_file(path):
            assert (
                f"{config.DAG_PREFIX}/{path.relative_to(config.PROJECT_ROOT)}" in keys
            )


class FakeObject:
    """One object of a bucket, which deletes itself from the bucket's keys."""

    def __init__(self, keys, key):
        self.keys = keys
        self.key = key

    def delete(self):
        self.keys.discard(self.key)


class FakeBucket:
    """Holds keys in memory, as the bucket's upload, listing and delete calls see them."""

    def __init__(self, keys):
        self.keys = set(keys)
        self.objects = self

    def upload_file(self, path, key):
        self.keys.add(key)

    def filter(self, Prefix):
        matching = []
        for key in sorted(self.keys):
            if key.startswith(Prefix):
                matching.append(SimpleNamespace(key=key))
        return matching

    def Object(self, key):
        return FakeObject(self.keys, key)


def test_the_upload_deletes_the_project_old_files_and_keeps_other_projects_files(
    monkeypatch,
):
    prefix = config.DAG_PREFIX
    foreign = [
        f"{prefix}/liu_nasdaq_nn_retrain.py",
        f"{prefix}/ch06/nasdaq_train.py",
        f"{prefix}/odctl_catalog.py",
    ]
    stale = [f"{prefix}/airq/app/removed.py", f"{prefix}/dags/airq_removed.py"]
    fake = FakeBucket(foreign + stale)
    monkeypatch.setattr(s3, "bucket", lambda name: fake)
    result = s3.upload_dags()
    assert result.uploaded == len(s3.dag_files())
    assert result.deleted == len(stale)
    assert fake.keys == set(foreign) | set(s3.dag_files())
