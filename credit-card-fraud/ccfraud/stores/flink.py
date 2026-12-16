"""Submits the feature job in `ccfraud/jobs/` to Flink, and cancels it.

The job file runs with `00-ddl.sql` as its init file, because odctl's Flink keeps table
definitions only for one SQL client session.
"""

import logging
import subprocess
import tempfile
import time
from pathlib import Path

import requests

from ccfraud.core import config
from ccfraud.stores import feature_store, iceberg

_logger = logging.getLogger("ccfraud.stores.flink")  # __name__ is "__main__" under -m

SQL_DIR = Path(__file__).parent.parent / "jobs"
_ENDED = {"FINISHED", "CANCELED", "FAILED"}


def submit() -> None:
    """Cancels a running feature job, empties the tables it writes, and submits it again.

    The job reads the topic from its first message, so a second submission would write every row of
    `transactions` and `card_windows` again. The tables are therefore dropped first, and the
    job's DDL creates them empty. The online values of the `card_windows` view are deleted too: the
    replay would overwrite the cards that have a feature row, but a value left by an earlier run
    for a card that has none now would stay. The profile views' values are not touched.

    Raises:
        RuntimeError: When the feature server does not serve the project, because every push of the
            job would be lost, when the SQL client reports an error, or when the job does not start
            running.
    """
    if not feature_store.serves_project():
        raise RuntimeError(
            "feast-serve does not serve the ccfraud project: run `python -m "
            "ccfraud.stores.feature_store apply` first"
        )
    cancel()
    iceberg.drop_flink_tables()
    feature_store.clear_card_windows()
    run_sql(
        (SQL_DIR / "00-ddl.sql").read_text(), (SQL_DIR / "01-features.sql").read_text()
    )
    _logger.info("Submitted %s", config.JOB_NAME)


def run_sql(ddl: str, job: str, name: str = config.JOB_NAME) -> None:
    """Runs a job file in Flink's SQL client, with a DDL file as its init file, and waits for the job.

    Args:
        ddl: The SQL that defines the catalog and tables, run first in the same session.
        job: The SQL of the job. Its `pipeline.name` must be `name`.
        name: The job's name, to wait for.

    Raises:
        RuntimeError: When the SQL client reports an error, or the job does not start running.
    """
    # A folder that docker copied into keeps its mode, so every run copies into a new one.
    folder = f"/tmp/{name}-sql-{time.time_ns()}"
    with tempfile.TemporaryDirectory() as local:
        (Path(local) / "00-ddl.sql").write_text(ddl)
        (Path(local) / "01-job.sql").write_text(job)
        # The container's SQL client is not the user that docker copies the files as.
        Path(local).chmod(0o755)
        for name_ in ("00-ddl.sql", "01-job.sql"):
            (Path(local) / name_).chmod(0o644)
        subprocess.run(
            ["docker", "cp", f"{local}/.", f"{config.FLINK_CONTAINER}:{folder}"],
            check=True,
        )  # fmt: skip
    reply = subprocess.run(
        [
            "docker", "exec", config.FLINK_CONTAINER, "./bin/sql-client.sh",
            "-i", f"{folder}/00-ddl.sql", "-f", f"{folder}/01-job.sql",
        ],
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip
    if reply.returncode != 0 or "[ERROR]" in reply.stdout + reply.stderr:
        raise RuntimeError(
            f"The SQL client failed:\n{(reply.stdout + reply.stderr)[-1500:]}"
        )
    _wait_running(name)


def jobs() -> list[dict]:
    """Returns Flink's job list: each job's `jid`, `name` and `state`."""
    reply = requests.get(f"{config.FLINK_REST}/jobs/overview", timeout=10)
    reply.raise_for_status()
    return reply.json()["jobs"]


def running(job_list: list[dict], name: str = config.JOB_NAME) -> list[str]:
    """Picks the ids of a named job that have not ended from Flink's job list.

    Args:
        job_list: The `jobs` of Flink's `/jobs/overview`.
        name: The job's name, this project's feature job by default.

    Returns:
        The ids of the jobs with that name that are not finished, canceled or failed.
    """
    ids = []
    for job in job_list:
        if job["name"] == name and job["state"] not in _ENDED:
            ids.append(job["jid"])
    return ids


def push_errors(name: str = config.JOB_NAME) -> int:
    """Returns how many pushes to Feast the running job has lost.

    The HTTP sink counts a request that Feast rejected, that timed out or that found the server
    down in `numRecordsSendErrors`, logs it and does not send it again.

    Args:
        name: The job's name.

    Returns:
        The sum of the counter over the job's `feast_push` writer.

    Raises:
        RuntimeError: When the job is not running or has no `feast_push` writer.
    """
    ids = running(jobs(), name)
    if not ids:
        raise RuntimeError(f"{name} is not running, so its push errors cannot be read")
    base = f"{config.FLINK_REST}/jobs/{ids[0]}"
    vertices = requests.get(base, timeout=10).json()["vertices"]
    sinks = []
    for vertex in vertices:
        if "feast_push" in vertex["name"]:
            sinks.append(vertex["id"])
    if not sinks:
        raise RuntimeError(f"{name} has no feast_push writer")
    metrics = requests.get(f"{base}/vertices/{sinks[0]}/metrics", timeout=10).json()
    # A metric's id starts with its subtask number, and the aggregate takes the id without it.
    wanted = set()
    for metric in metrics:
        if metric["id"].endswith(".numRecordsSendErrors"):
            wanted.add(metric["id"].split(".", 1)[1])
    total = 0.0
    for metric in sorted(wanted):
        reply = requests.get(
            f"{base}/vertices/{sinks[0]}/subtasks/metrics",
            params={"get": metric},
            timeout=10,
        )
        total += reply.json()[0]["sum"]
    return int(total)


def cancel(name: str = config.JOB_NAME) -> None:
    """Cancels a running job of this project, leaving other jobs alone, and waits for it to end.

    Raises:
        RuntimeError: When the job is still running after 60 seconds.
    """
    for jid in running(jobs(), name):
        requests.patch(
            f"{config.FLINK_REST}/jobs/{jid}", params={"mode": "cancel"}, timeout=10
        )
    deadline = time.monotonic() + 60
    while running(jobs(), name):
        if time.monotonic() > deadline:
            raise RuntimeError(f"{name} did not stop within 60 seconds")
        time.sleep(1)


def _wait_running(name: str = config.JOB_NAME, seconds: int = 90) -> None:
    """Waits until a job is running.

    Raises:
        RuntimeError: When the job is not running after `seconds`, or its newest run has failed.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        states = []
        for job in jobs():
            if job["name"] == name:
                states.append(job["state"])
        if "RUNNING" in states:
            return
        if "FAILED" in states and not running(jobs(), name):
            raise RuntimeError(
                f"{name} failed: see the Flink UI at {config.FLINK_REST}"
            )
        time.sleep(2)
    raise RuntimeError(f"{name} is not running after {seconds} seconds")
