"""Replays the simulated days through the system, one day at a time, in the order a real day runs.

    python -m ccfraud.replay --first-day 0 --last-day 27       # the weeks with no model
    python -m ccfraud.replay --first-day 28 --last-day 69
    python -m ccfraud.replay --first-day 0 --last-day 69 --reset   # from nothing

Every retrain after the first model is shadowed: its version is the challenger for the week, the
scoring client logs its score beside the champion's, and the next retrain's shadow test promotes it
or not. When the last day ends a week, the replay then runs the retrain of the next day, which
settles the last shadow week.

For each day, in order: on the first day of a week from day 28, the `ccfraud_retrain` DAG; then, in
this process, the functions the other DAGs call: the merchant risk from the feedback that has arrived
and the materialisation (`ccfraud_features`), the scoring of the day's transactions from several
threads at once, the alerts (`ccfraud_alerts`), the investigations (`ccfraud_investigate`) and the
drift report (`ccfraud_drift`). The DAGs and the replay call the same functions, so there is one
production path. Each DAG then runs once, for the last day, to show that it runs. The feature job must
have read the whole topic first, because the client reads the day's transactions from the table that
job fills, so the replay waits for it, up to 20 minutes. A second replay of the same days leaves the same rows, because each step replaces its
day's rows or skips the rows that exist.
"""

import argparse
import time

from ccfraud.core import config
from ccfraud.feedback import daily
from ccfraud.monitoring import drift
from ccfraud.serving import client
from ccfraud.stores import airflow, feature_store, iceberg, kafka
from ccfraud.training import registry

# The first model is trained on weeks 0 to 2 with the week 3 delay block left out, so the weeks before
# it run on the scoring rules alone and the investigators' outcomes build the feedback.
_FIRST_CUTOFF_DAY = 28
_WEEK_DAYS = 7
# The feature job reads the topic in about 8 minutes after it is submitted.
_TOPIC_WAIT_SECONDS = 1200
_TOPIC_POLL_SECONDS = 15


def _topic_is_read() -> bool:
    """Returns whether the `transactions` table holds every message of the topic."""
    return (
        len(iceberg.read("transactions", columns=("txn_id",))) == kafka.message_count()
    )


def _wait_for_the_topic(limit_seconds: int = _TOPIC_WAIT_SECONDS) -> None:
    """Waits until the feature job has read the whole topic.

    Raises:
        SystemExit: When the job has not read it within the limit.
    """
    if _topic_is_read():
        return
    print("waiting for the feature job to read the topic, which takes about 8 minutes")
    waited = 0
    while waited < limit_seconds:
        time.sleep(_TOPIC_POLL_SECONDS)
        waited += _TOPIC_POLL_SECONDS
        if _topic_is_read():
            print(f"the feature job read the topic after {waited} seconds")
            return
    raise SystemExit("the feature job has not read the whole topic yet")


def _run_dag(dag_id: str, conf: dict, wait_seconds: int = 900) -> None:
    """Runs a DAG and waits for it.

    Raises:
        RuntimeError: When the run ends in any state but `success`.
    """
    result = airflow.run(dag_id, conf, wait_seconds)
    if result != "success":
        raise RuntimeError(f"{dag_id} with {conf} ended as {result}")


def _retrain(day: int, trials: int) -> None:
    """Runs the weekly retrain for the week that starts on a day.

    The version stays the challenger for a week of shadow scoring unless there is no champion yet.

    Args:
        day: The first day of the week, counted from the start of the simulation.
        trials: The number of Optuna trials.
    """
    _run_dag(
        "ccfraud_retrain",
        {"cutoff_day": day, "promote": False, "trials": trials},
        wait_seconds=3600,
    )


def _replay_day(day: int, trials: int, score) -> None:
    """Runs one day, with the weekly retrain first when the day starts a week.

    Args:
        day: The day, counted from the start of the simulation.
        trials: The number of Optuna trials of a retrain.
        score: The function of `client.session` that scores a day.
    """
    if day >= _FIRST_CUTOFF_DAY and day % _WEEK_DAYS == 0:
        _retrain(day, trials)
    daily.update_merchant_risk(day)
    daily.materialize(day, feature_store.get_store())
    score(day)
    daily.write_alerts(day)
    daily.investigate_day(day)
    drift.report_day(day, drift.as_of_millis(None, day))


def _show_the_dags_run(day: int) -> None:
    """Runs each daily DAG once, for a day that the replay has done, to show that the DAGs run.

    A second run of a day replaces that day's rows, so the data does not change.
    """
    for dag_id in (
        "ccfraud_features",
        "ccfraud_alerts",
        "ccfraud_investigate",
        "ccfraud_drift",
    ):
        _run_dag(dag_id, {"day": day})


def main() -> None:
    """Parses the command line and replays the days.

    Raises:
        SystemExit: When the feature job has not read the whole topic within 20 minutes.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--first-day", type=int, default=0)
    parser.add_argument("--last-day", type=int, required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="how many batches of a day are scored at once",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="empty the serving tables and remove the model aliases first",
    )
    args = parser.parse_args()
    if args.reset:
        iceberg.reset_serving()
        registry.clear_aliases()
    _wait_for_the_topic()
    began = time.monotonic()
    with client.session(args.workers) as score:
        for day in range(args.first_day, args.last_day + 1):
            try:
                _replay_day(day, args.trials, score)
            except RuntimeError as error:
                if "needs a txn_id" in str(error):
                    raise SystemExit(
                        f"day {day}: the model server started before the first model existed and "
                        "does not know its signature. Run "
                        f"`MODEL_URI=models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS} odctl recreate mlflow`, then "
                        f"`python -m ccfraud.replay --first-day {day} --last-day {args.last_day}`."
                    ) from error
                raise
            print(f"day {day} of {config.NAMESPACE} replayed", flush=True)
    _show_the_dags_run(args.last_day)
    after = args.last_day + 1
    if after >= _FIRST_CUTOFF_DAY and after % _WEEK_DAYS == 0:
        _retrain(after, args.trials)
        print(f"retrain of day {after} settled the last shadow week", flush=True)
    print(f"replay took {(time.monotonic() - began) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
