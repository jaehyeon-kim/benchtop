"""The training pipeline: trains one version of the model. It has no schedule, so you start it.

Each run updates the `airq_models` asset, which starts the inference pipeline.
"""

from airflow.sdk import DAG, Asset, Param, get_current_context, task

from airq.core import config

with DAG(
    dag_id="airq_training",
    # Airflow creates a new DAG paused, and a paused DAG never runs on its schedule or its assets.
    is_paused_upon_creation=False,
    schedule=None,
    params={
        "version": Param(
            "v1",
            type="string",
            enum=["v1", "v2"],
            description="v1 is weather, v2 adds the weekend flag",
        )
    },
    tags=["airq"],
) as dag:

    @task(outlets=[Asset(config.ASSET_MODELS)])
    def train() -> dict[str, float | int | str]:
        """Trains the version asked for and returns its model version, role and test MAE."""
        from airq.training.train import train as run_train

        trained = run_train(get_current_context()["params"]["version"])
        return {
            "model_version": trained.model_version,
            "role": trained.role,
            "mae": trained.scores["mae"],
        }

    train()
