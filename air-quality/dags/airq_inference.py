"""The inference pipeline: forecasts the next seven days with the champion and the challenger.

It runs when the `airq_daily_features` or the `airq_models` asset changes, not on a clock. After a
new day of data it forecasts as of that day. After a model change it also forecasts as of the day
before each date in the evaluation dataset, so the evaluation finds forecasts from the new
champion, and then announces `airq_forecasts`.
"""

from datetime import timedelta

from airflow.exceptions import AirflowSkipException
from airflow.sdk import DAG, Asset, get_current_context, task

from airq.core import config

with DAG(
    dag_id="airq_inference",
    # Airflow creates a new DAG paused, and a paused DAG never runs on its schedule or its assets.
    is_paused_upon_creation=False,
    schedule=(Asset(config.ASSET_FEATURES) | Asset(config.ASSET_MODELS)),
    catchup=False,
    tags=["airq"],
) as dag:

    def _after_model_change() -> bool:
        """Returns whether an `airq_models` event started this run."""
        events = get_current_context()["triggering_asset_events"]
        return any(asset.name == config.ASSET_MODELS for asset in events)

    @task
    def forecast() -> int:
        """Forecasts as of the latest measured day, and as of the evaluation dates after a model change."""
        from airq.app import questions, reports
        from airq.inference import infer
        from airq.stores import model_registry

        if not model_registry.versions():
            raise AirflowSkipException(
                "No model has a role yet: the backfill ran before the first training"
            )
        also = []
        if _after_model_change():
            also = [day - timedelta(days=1) for day in questions.dataset_dates()]
        return len(infer.run(reports.latest_as_of(), also=also))

    @task(outlets=[Asset(config.ASSET_FORECASTS)])
    def announce(stored: int) -> int:
        """Announces new forecasts, but only after a model change."""
        if not _after_model_change():
            raise AirflowSkipException("A new day of data announces nothing")
        return stored

    announce(forecast())
