"""The evaluation pipeline: evaluates the assistant again after each training run and each promote.

It runs when `airq_inference` announces new forecasts on the `airq_forecasts` asset, so every
question date already has forecasts from the current champion. It evaluates the prompt version
that `production` points at, on the model set by `AIRQ_MODEL`. The container reaches Ollama on
the host through `LLM_BASE_URL`, or the hosted model that `set-model` stored (`airq.core.model_env`).
"""

from datetime import timedelta

from airflow.exceptions import AirflowSkipException
from airflow.sdk import DAG, Asset, task

from airq.core import config

with DAG(
    dag_id="airq_assistant_eval",
    # Airflow creates a new DAG paused, and a paused DAG never runs on its schedule or its assets.
    is_paused_upon_creation=False,
    schedule=[Asset(config.ASSET_FORECASTS)],
    catchup=False,
    tags=["airq"],
) as dag:

    @task(execution_timeout=timedelta(hours=1))
    def evaluate() -> dict[str, str]:
        """Evaluates the production prompt and returns the evaluation run id and the prompt version.

        It skips, rather than fails, before the prompt and the dataset exist, as when the ML side
        runs in Airflow from an empty stack.
        """
        from airq.core import model_env

        model_env.apply_in_airflow()
        from airq.app import evaluation, prompts, questions

        try:
            version = int(prompts.load().version)
        except LookupError as error:
            raise AirflowSkipException(str(error)) from error
        if not questions.dataset_dates():
            raise AirflowSkipException(
                "No evaluation dataset: run python -m airq.app.evaluation build first"
            )
        run_id = evaluation.run(version)
        return {"run_id": run_id, "prompt_version": str(version)}

    evaluate()
