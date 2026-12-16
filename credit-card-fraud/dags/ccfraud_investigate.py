"""Stands in for the investigators: checks a day's alerted cards, writes the outcomes and blocks the compromised.

The DAG reads desflow's `ground_truth` for the alerted cards' recent transactions as the call to the
cardholder, fails to reach a set share of cardholders, and writes one outcome for each recent
transaction of each reached card to `investigations`, and one row to `blocks` for each compromised card.
These outcomes and `disputes` are the feedback that training reads. A replay runs it with `{"day": n}`
after `ccfraud_alerts`. Without `day` it investigates the last scored day.
"""

from airflow.sdk import DAG, task

with DAG(
    dag_id="ccfraud_investigate",
    schedule=None,
    catchup=False,
    tags=["ccfraud"],
    params={"day": None},
) as dag:

    @task
    def investigate(params=None) -> list[int]:
        """Investigates the day's alerts, and returns the number of outcomes and of blocks."""
        from ccfraud.feedback import daily

        day = params["day"]
        day = daily.latest_day() if day is None else int(day)
        return list(daily.investigate_day(day))

    investigate()
