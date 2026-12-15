"""S3 as your machine reaches it: uploading the DAGs for Airflow.

python -m airq.stores.s3 upload-dags    # make Airflow read the DAGs and the airq package
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import boto3

from airq.core import config


class _Upload(NamedTuple):
    """What `upload_dags` did: the files it uploaded and the old files it deleted."""

    uploaded: int
    deleted: int


def bucket(name: str):
    """Returns a bucket of the stack's SeaweedFS.

    Args:
        name: The bucket's name.

    Returns:
        The boto3 bucket resource.
    """
    resource = boto3.resource(
        "s3",
        endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.S3_ACCESS_KEY,
        aws_secret_access_key=config.S3_SECRET_KEY,
        region_name=config.S3_REGION,
    )
    return resource.Bucket(name)


def dag_files() -> dict[str, Path]:
    """Returns each file Airflow needs, by its key under the DAG prefix.

    These are `dags/*.py`, `airq/**/*.py` and the data files the package reads, `airq/**/*.json`,
    such as the labelled answers the judge's prompt takes its examples from.

    Returns:
        The path of each file, by its key.
    """
    root = config.PROJECT_ROOT
    files = [
        *root.glob("dags/*.py"),
        *root.glob("airq/**/*.py"),
        *root.glob("airq/**/*.json"),
    ]
    return {f"{config.DAG_PREFIX}/{path.relative_to(root)}": path for path in files}


def upload_dags() -> _Upload:
    """Uploads the project's DAG and package files, and deletes the project's files it no longer has.

    Other projects' files under the DAG prefix are kept.

    Returns:
        The number of files uploaded and the number of old files deleted.
    """
    dags = bucket(config.DAG_BUCKET)
    wanted = dag_files()
    for key, path in wanted.items():
        dags.upload_file(str(path), key)
    stale = []
    for item in dags.objects.filter(Prefix=f"{config.DAG_PREFIX}/"):
        is_project_key = item.key.startswith(config.DAG_PROJECT_PREFIXES)
        if item.key not in wanted and is_project_key:
            stale.append(item.key)
    for key in stale:
        dags.Object(key).delete()
    return _Upload(len(wanted), len(stale))


def main() -> None:
    """Parses the command line and uploads the DAGs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["upload-dags"])
    parser.parse_args()
    result = upload_dags()
    print(
        f"uploaded {result.uploaded} files to s3://{config.DAG_BUCKET}/{config.DAG_PREFIX}/, deleted {result.deleted}"
    )


if __name__ == "__main__":
    main()
