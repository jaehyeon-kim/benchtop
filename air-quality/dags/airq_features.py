"""The feature pipeline: simulates the station's days and writes the four Iceberg tables.

A scheduled run loads the day before it ran, but no later than the end date stored with the data.
A triggered run takes `n_days`, `until`, `lag`, `seed` and `reset`, which is how the backfill
runs; with `reset`, `until` is the end date to store, empty for the most recent Tuesday. Each run
updates the `airq_daily_features` asset.
"""

from datetime import timedelta

from airflow.sdk import DAG, Asset, Param, get_current_context, task

from airq.core import config

with DAG(
    dag_id="airq_features",
    # Airflow creates a new DAG paused, and a paused DAG never runs on its schedule or its assets.
    is_paused_upon_creation=False,
    schedule="0 0 * * *",
    catchup=False,
    params={
        "n_days": Param(
            1, type="integer", minimum=1, description="How many days to simulate"
        ),
        "until": Param(
            "",
            type="string",
            description="The last day: YYYY-MM-DD or yesterday; empty means the stored end date, or with reset the most recent Tuesday",
        ),
        "lag": Param(
            0,
            type="integer",
            minimum=0,
            description="End this many days before the last day, to leave days for a later run",
        ),
        "seed": Param(
            config.DEFAULT_SEED,
            type="integer",
            description="The seed, used with reset only",
        ),
        "reset": Param(False, type="boolean", description="Create the tables again"),
    },
    tags=["airq"],
) as dag:

    @task(outlets=[Asset(config.ASSET_FEATURES)])
    def load() -> dict[str, int]:
        """Simulates the days asked for and returns the rows written to each table."""
        from airq.core.days import chosen_end, last_day, parse_until
        from airq.feature.load import load as run_load

        context = get_current_context()
        params = context["params"]
        end = None
        if context["dag_run"].run_type == "scheduled":
            # The day before the run, but never past the end date, so a clock that runs on
            # changes no figure. A rerun of a day changes nothing. Airflow 3's cron schedule
            # gives a run at 00:00 the logical date of that midnight.
            until = min(context["logical_date"].date() - timedelta(days=1), last_day())
        else:
            if params["reset"]:
                end = parse_until(params["until"]) if params["until"] else chosen_end()
            until = (end or parse_until(params["until"])) - timedelta(
                days=params["lag"]
            )
        return run_load(params["n_days"], until, params["seed"], params["reset"], end)

    load()
