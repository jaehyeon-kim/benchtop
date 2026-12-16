"""Uploads the DAGs, checks that Airflow imports them, and unpauses them.

python -m airq.stores.deploy_dags
"""

import sys
import time

import requests

from airq.core import config
from airq.stores import airflow, s3


def _fail(message: str) -> None:
    """Prints the message and stops with an error."""
    print(message, file=sys.stderr)
    sys.exit(1)


def _wait_for(what: str, check, seconds: int, hint: str):
    """Calls `check` until it returns a value that is not None, or stops after `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = check()
        except requests.RequestException:
            value = None
        if value is not None:
            return value
        time.sleep(5)
    _fail(f"{what} did not happen within {seconds} seconds. {hint}")


def _airflow_get(path: str, **params) -> dict:
    """Returns the JSON of a GET on Airflow's API."""
    reply = requests.get(
        f"{config.AIRFLOW_URL}/api/v2/{path}",
        params=params,
        headers=airflow.headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()
    return reply.json()


def _listed_dags() -> list[str] | None:
    """Returns the airq DAGs Airflow lists once all four are there, or None before."""
    errors = _airflow_get("importErrors")["import_errors"]
    if errors:
        _fail(
            "Airflow could not import a DAG:\n"
            + "\n".join(e["stack_trace"] for e in errors)
        )
    dags = [d["dag_id"] for d in _airflow_get("dags", dag_id_pattern="airq_")["dags"]]
    return sorted(dags) if set(config.DAG_IDS) <= set(dags) else None


def _unpause(dag_id: str) -> None:
    """Unpauses one DAG."""
    reply = requests.patch(
        f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}",
        json={"is_paused": False},
        headers=airflow.headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()


def main() -> None:
    """Uploads the DAGs, checks that Airflow imports all four, and unpauses them."""
    _wait_for(
        "Airflow's API answering",
        lambda: airflow.token() or None,
        600,
        "Run `odctl logs airflow` to see why.",
    )
    print(f"DAG files uploaded: {s3.upload_dags().uploaded}")
    dags = _wait_for(
        "Airflow listing the four airq DAGs",
        _listed_dags,
        300,
        "Run `docker exec airflow airflow dags list-import-errors`.",
    )
    print(f"DAGs listed, with no import errors: {', '.join(dags)}")
    for dag_id in config.DAG_IDS:
        _unpause(dag_id)
    print(f"Unpaused: {', '.join(config.DAG_IDS)}")


if __name__ == "__main__":
    main()
