"""S3 as your machine reaches it: uploading the DAGs for Airflow.

python -m ccfraud.stores.s3 upload-dags    # make Airflow read the DAGs and the ccfraud package
"""

import argparse
from pathlib import Path

import boto3

from ccfraud.core import config


def resource():
    """Returns an S3 resource for the stack's SeaweedFS."""
    return boto3.resource(
        "s3",
        endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.S3_ACCESS_KEY,
        aws_secret_access_key=config.S3_SECRET_KEY,
        region_name="us-east-1",
    )


def dag_files() -> dict[str, Path]:
    """Returns each file Airflow needs, by its key under the DAG prefix.

    These are `dags/*.py`, `ccfraud/**/*.py`, the Feast repository's `feature_store.yaml` and the rules
    file, which the retrain DAG logs with each model version.
    """
    root = config.PROJECT_ROOT
    files = [
        *root.glob("dags/*.py"),
        *root.glob("ccfraud/**/*.py"),
        *root.glob("ccfraud/feature_repo/feature_store.yaml"),
        config.RULES_FILE,
    ]
    return {f"{config.DAG_PREFIX}/{path.relative_to(root)}": path for path in files}


def is_project_key(key: str) -> bool:
    """Returns whether a key under the DAG prefix is this project's: a `ccfraud_` DAG or the package."""
    return key.startswith(
        (f"{config.DAG_PREFIX}/dags/ccfraud_", f"{config.DAG_PREFIX}/ccfraud/")
    )


def _upload_dags() -> tuple[int, int]:
    """Uploads the project's DAG and package files, and deletes the project's files it no longer has.

    Other projects' files under the DAG prefix are kept.

    Returns:
        The number of files uploaded and the number of old files deleted.
    """
    bucket = resource().Bucket(config.DAG_BUCKET)
    wanted = dag_files()
    for key, path in wanted.items():
        bucket.upload_file(str(path), key)
    stale = 0
    for item in bucket.objects.filter(Prefix=f"{config.DAG_PREFIX}/"):
        if item.key not in wanted and is_project_key(item.key):
            item.delete()
            stale += 1
    return len(wanted), stale


def main() -> None:
    """Parses the command line and uploads the DAGs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["upload-dags"])
    parser.parse_args()
    uploaded, deleted = _upload_dags()
    print(
        f"uploaded {uploaded} files to s3://{config.DAG_BUCKET}/{config.DAG_PREFIX}/, deleted {deleted}"
    )


if __name__ == "__main__":
    main()
