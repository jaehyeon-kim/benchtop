"""Airflow's REST API as your machine reaches it: a login token, and running a DAG.

python -m ccfraud.stores.airflow run ccfraud_features    # trigger a DAG and wait for its result
"""

import argparse
import time
import uuid

import requests

from ccfraud.core import config

_TIMEOUT = 30
_FINISHED = {"success", "failed"}
# How long a DAG uploaded a moment ago may take to be listed by Airflow.
_LIST_WAIT_SECONDS = 300


def _headers() -> dict[str, str]:
    """Returns the authorization header, with a short-lived token for the stack's Airflow login."""
    reply = requests.post(
        f"{config.AIRFLOW_URL}/auth/token",
        json={"username": config.AIRFLOW_USER, "password": config.AIRFLOW_PASSWORD},
        timeout=_TIMEOUT,
    )
    reply.raise_for_status()
    return {"Authorization": f"Bearer {reply.json()['access_token']}"}


def _trigger(dag_id: str, conf: dict | None = None) -> str:
    """Starts a run of a DAG and returns its run id.

    Raises:
        requests.HTTPError: When Airflow refuses, for example because it has not loaded the DAG yet.
    """
    run_id = f"manual__{uuid.uuid4().hex[:12]}"
    reply = requests.post(
        f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}/dagRuns",
        json={"dag_run_id": run_id, "logical_date": None, "conf": conf or {}},
        headers=_headers(),
        timeout=_TIMEOUT,
    )
    reply.raise_for_status()
    return run_id


def _unpause(dag_id: str, wait_seconds: int = _LIST_WAIT_SECONDS) -> None:
    """Unpauses a DAG, because Airflow creates a new DAG paused and a paused DAG's run never starts.

    Airflow lists a DAG only after it has read the file from the DAG bucket, so a DAG uploaded a
    moment ago answers 404 for a while. This waits for it to be listed.

    Args:
        dag_id: The DAG.
        wait_seconds: How long to wait for Airflow to list the DAG.

    Raises:
        LookupError: When Airflow has not listed the DAG after `wait_seconds`.
    """
    deadline = time.monotonic() + wait_seconds
    while True:
        reply = requests.patch(
            f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}",
            json={"is_paused": False},
            headers=_headers(),
            timeout=_TIMEOUT,
        )
        if reply.status_code != 404:
            reply.raise_for_status()
            return
        if time.monotonic() >= deadline:
            raise LookupError(
                f"Airflow does not list {dag_id} after {wait_seconds} seconds. "
                "Run `python -m ccfraud.stores.s3 upload-dags`, then "
                "`docker exec airflow airflow dags list-import-errors`."
            )
        time.sleep(5)


def _state(dag_id: str, run_id: str) -> str:
    """Returns the state of a DAG run: `queued`, `running`, `success` or `failed`."""
    reply = requests.get(
        f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}/dagRuns/{run_id}",
        headers=_headers(),
        timeout=_TIMEOUT,
    )
    reply.raise_for_status()
    return reply.json()["state"]


def run(dag_id: str, conf: dict | None = None, wait_seconds: int = 900) -> str:
    """Triggers a DAG, waits for it to end and returns its final state.

    Args:
        dag_id: The DAG to run.
        conf: The run's parameters.
        wait_seconds: How long to wait for the run to end.

    Raises:
        TimeoutError: When the run has not ended after `wait_seconds`.
    """
    _unpause(dag_id)
    run_id = _trigger(dag_id, conf)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        result = _state(dag_id, run_id)
        if result in _FINISHED:
            return result
        time.sleep(5)
    raise TimeoutError(f"{dag_id} run {run_id} did not end in {wait_seconds} seconds")


def main() -> None:
    """Parses the command line, runs the DAG and prints its state."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["run"])
    parser.add_argument("dag_id")
    args = parser.parse_args()
    print(f"{args.dag_id}: {run(args.dag_id)}")


if __name__ == "__main__":
    main()
