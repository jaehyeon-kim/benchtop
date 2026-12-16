"""Retrains the fraud model at the start of each simulated week on the weekly blocks before the delay block.

A replay runs it with `{"cutoff_day": n}`, the first day of the week the model will score. A run
without `cutoff_day` uses the day after the last scored day. The DAG has no schedule, because the
simulated days do not follow the real clock: the replay or a person triggers each run. First it settles the shadow test of the week before: a challenger that
ranked the cards no worse than the champion becomes the champion. Then it trains, evaluates and
registers a new version. A version that passes the gate becomes the champion when there is none, or
when `promote` is true. Otherwise it becomes the challenger, which the scoring client scores beside the
champion for the shadow test. A second run with the same cutoff and the same training set registers
nothing again.
"""

from airflow.sdk import DAG, Param, task

with DAG(
    dag_id="ccfraud_retrain",
    schedule=None,
    catchup=False,
    tags=["ccfraud"],
    params={
        "cutoff_day": Param(None, type=["null", "integer"]),
        "promote": Param(False, type="boolean"),
        "trials": Param(20, type="integer"),
    },
) as dag:

    def _cutoff(params) -> int:
        """Returns the run's cutoff day: the parameter, or the day after the last scored day."""
        from ccfraud.feedback import daily

        day = params["cutoff_day"]
        return daily.latest_day() + 1 if day is None else int(day)

    @task
    def settle(params=None) -> dict | None:
        """Ends the shadow test of the week before the cutoff, and returns its result."""
        from ccfraud.training import shadow

        return shadow.settle(_cutoff(params))

    @task
    def retrain(params=None) -> dict:
        """Trains and registers the model for the week, and returns what the run found."""
        from ccfraud.training import models, train

        result = train.train(
            models.Spec(
                _cutoff(params),
                trials=int(params["trials"]),
                promote=bool(params["promote"]),
            )
        )
        if isinstance(result, models.AlreadyTrained):
            return {"run_id": result.run_id, "skipped": True}
        return {
            "run_id": result.run_id,
            "version": result.version,
            "ap": result.ap,
            "cp_at_k": result.cp_at_k,
            "passed": result.passed,
            "skipped": False,
        }

    settle() >> retrain()
