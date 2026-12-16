"""Computes the merchant risk for a day and materialises the batch views into Feast's online store.

`card_windows` is not materialised: the Flink job pushes it. The profiles come from the Iceberg tables
`cards` and `merchants`, and `merchant_risk` from the feedback known at the start of the day. The DAG
has no schedule, because the simulated days do not follow the real clock. A replay runs the same
functions for each simulated day n, counted from the start of the simulation, and a run with
`{"day": n}` does it for one day. Without `day` it uses the day after the last scored one.
"""

from airflow.sdk import DAG, task

with DAG(
    dag_id="ccfraud_features",
    schedule=None,
    catchup=False,
    tags=["ccfraud"],
    params={"day": None},
) as dag:

    @task
    def merchant_risk(params=None) -> int:
        """Writes each merchant's risk row for the start of the day, and returns the day."""
        from ccfraud.feedback import daily

        day = params["day"]
        day = daily.latest_day() + 1 if day is None else int(day)
        daily.update_merchant_risk(day)
        return day

    @task
    def materialize(day: int) -> list[str]:
        """Loads every row up to the start of the day into the online store, and returns the views."""
        from ccfraud.feedback import daily

        return daily.materialize(day)

    materialize(merchant_risk())
