from airq.core import config
from airq.stores import s3


def test_the_dag_upload_holds_the_data_files_the_package_reads():
    """The evaluation DAG builds the judge, whose prompt reads judge_labels.json."""
    keys = s3.dag_files()
    assert f"{config.DAG_PREFIX}/airq/app/judge_labels.json" in keys
    data_files = [
        path
        for path in (config.PROJECT_ROOT / "airq").rglob("*")
        if path.is_file() and path.suffix not in (".py", ".pyc")
    ]
    for path in data_files:
        assert f"{config.DAG_PREFIX}/{path.relative_to(config.PROJECT_ROOT)}" in keys


class FakeS3:
    """Holds keys in memory, as the bucket's list, upload and delete calls see them."""

    def __init__(self, keys):
        self.keys = set(keys)

    def upload_file(self, path, bucket, key):
        self.keys.add(key)

    def list_objects_v2(self, Bucket, Prefix):
        return {"Contents": [{"Key": k} for k in self.keys if k.startswith(Prefix)]}

    def delete_object(self, Bucket, Key):
        self.keys.discard(Key)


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
    fake = FakeS3(foreign + stale)
    monkeypatch.setattr(s3, "client", lambda: fake)
    uploaded, deleted = s3.upload_dags()
    assert (uploaded, deleted) == (len(s3.dag_files()), len(stale))
    assert fake.keys == set(foreign) | set(s3.dag_files())
