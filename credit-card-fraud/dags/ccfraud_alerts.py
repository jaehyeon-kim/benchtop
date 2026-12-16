"""Ranks a day's cards by their highest risk and writes the top k to the Iceberg table `alerts`.

A replay runs it with `{"day": n}` after the scoring client has scored day n. Without `day` it ranks the
last scored day. A second run for the same day replaces that day's alerts.
"""

from airflow.sdk import DAG, task

with DAG(
    dag_id="ccfraud_alerts",
    schedule=None,
    catchup=False,
    tags=["ccfraud"],
    params={"day": None},
) as dag:

    @task
    def alerts(params=None) -> int:
        """Writes the day's k alerted cards, and returns how many cards it wrote."""
        from ccfraud.feedback import daily

        day = params["day"]
        day = daily.latest_day() if day is None else int(day)
        return daily.write_alerts(day)

    alerts()
