"""S3 as your machine reaches it: uploading the DAGs for Airflow.

python -m airq.stores.s3 upload-dags    # make Airflow read the DAGs and the airq package
"""

import argparse
from pathlib import Path

import boto3

from airq.core import config


def client():
    """Returns an S3 client for the stack's SeaweedFS."""
    return boto3.client(
        "s3",
        endpoint_url=config.S3_ENDPOINT,
        aws_access_key_id=config.S3_ACCESS_KEY,
        aws_secret_access_key=config.S3_SECRET_KEY,
        region_name="us-east-1",
    )


def dag_files() -> dict[str, Path]:
    """Returns each file Airflow needs, by its key under the DAG prefix: `dags/*.py` and `airq/**/*.py`."""
    root = config.PROJECT_ROOT
    files = [*root.glob("dags/*.py"), *root.glob("airq/**/*.py")]
    return {f"{config.DAG_PREFIX}/{path.relative_to(root)}": path for path in files}


def upload_dags() -> tuple[int, int]:
    """Makes the DAG prefix hold exactly the project's DAG and package files.

    Returns:
        The number of files uploaded and the number of old files deleted.
    """
    s3 = client()
    wanted = dag_files()
    for key, path in wanted.items():
        s3.upload_file(str(path), config.DAG_BUCKET, key)
    listed = s3.list_objects_v2(
        Bucket=config.DAG_BUCKET, Prefix=f"{config.DAG_PREFIX}/"
    )
    stale = [
        item["Key"] for item in listed.get("Contents", []) if item["Key"] not in wanted
    ]
    for key in stale:
        s3.delete_object(Bucket=config.DAG_BUCKET, Key=key)
    return len(wanted), len(stale)


def main() -> None:
    """Parses the command line and uploads the DAGs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["upload-dags"])
    parser.parse_args()
    uploaded, deleted = upload_dags()
    print(
        f"uploaded {uploaded} files to s3://{config.DAG_BUCKET}/{config.DAG_PREFIX}/, deleted {deleted}"
    )


if __name__ == "__main__":
    main()
