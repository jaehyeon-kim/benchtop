"""Reports a day's data and prediction drift to Evidently, and its CP@k, average precision and recall from the feedback so far.

A replay runs it with `{"day": n}` after the day's alerts. Without `day` it reports every scored day. A
day's features and scores are compared with the training period of the model that scored them. Its
quality uses the feedback that had arrived by the `as_of` parameter, an ISO time in UTC, which
defaults to the end of the day. A second run for the same day and `as_of` replaces that day's reports.
"""

from airflow.sdk import DAG, Param, task

_EVIDENTLY = "http://evidently:8000"

with DAG(
    dag_id="ccfraud_drift",
    schedule=None,
    catchup=False,
    tags=["ccfraud"],
    params={
        "day": Param(None, type=["null", "integer"]),
        "as_of": Param(None, type=["null", "string"]),
    },
) as dag:

    @task
    def days(params=None) -> list[int]:
        """Returns the day to report on, or every scored day."""
        from ccfraud.monitoring import drift

        day = params["day"]
        return drift.scored_days() if day is None else [int(day)]

    # One day at a time, because the days write to the same Iceberg table.
    @task(max_active_tis_per_dag=1)
    def report(day: int, params=None) -> dict:
        """Reports on one day and returns its drift share and quality.

        Args:
            day: The day to report on.
            params: The DAG run's parameters.
        """
        from ccfraud.monitoring import drift

        as_of = drift.as_of_millis(params["as_of"], day)
        row = drift.report_day(day, as_of, _EVIDENTLY)
        return {
            "day": day,
            "drifted_share": row["drifted_share"],
            "cp_at_k_feedback": row["cp_at_k_feedback"],
            "cp_at_k_truth": row["cp_at_k_truth"],
            "recall_feedback": row["recall_feedback"],
        }

    report.expand(day=days())
