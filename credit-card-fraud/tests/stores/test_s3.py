from ccfraud.core import config
from ccfraud.stores import s3


def test_the_dag_files_hold_the_dags_the_package_and_the_feast_config_under_the_dag_prefix():
    keys = set(s3.dag_files())
    prefix = config.DAG_PREFIX
    assert f"{prefix}/dags/ccfraud_features.py" in keys
    assert f"{prefix}/ccfraud/feature_repo/definitions.py" in keys
    assert f"{prefix}/ccfraud/feature_repo/feature_store.yaml" in keys
    assert all(
        key.startswith((f"{prefix}/dags/", f"{prefix}/ccfraud/")) for key in keys
    )


def test_only_this_projects_keys_may_be_deleted():
    prefix = config.DAG_PREFIX
    assert s3.is_project_key(f"{prefix}/dags/ccfraud_features.py")
    assert s3.is_project_key(f"{prefix}/ccfraud/replay.py")
    assert not s3.is_project_key(f"{prefix}/dags/airq_features.py")
    assert not s3.is_project_key(f"{prefix}/airq/core/config.py")
