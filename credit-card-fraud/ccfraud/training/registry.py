"""The model registry: the champion, registration with its status, and the aliases."""

import argparse

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from ccfraud.core import config


def client() -> MlflowClient:
    """Returns an MLflow client for the project's tracking server."""
    return MlflowClient(tracking_uri=config.MLFLOW_URI)


def alias_version(alias: str) -> ModelVersion | None:
    """Returns the model version an alias points to, or None when the alias is not set.

    Raises:
        MlflowException: For any error other than a missing model or alias.
    """
    try:
        return client().get_model_version_by_alias(config.MODEL_NAME, alias)
    except MlflowException as error:
        # The server answers INVALID_PARAMETER_VALUE when the model exists and the alias does not.
        if error.error_code == "RESOURCE_DOES_NOT_EXIST" or (
            error.error_code == "INVALID_PARAMETER_VALUE" and "alias" in str(error)
        ):
            return None
        raise


def finish_registration(
    version: ModelVersion, passed: bool, reason: str, card: str, promote: bool = False
):
    """Tags a registered version with its validation status and card, and sets its aliases.

    A version that passed the gate becomes the `challenger`, and also the `champion` when there is no
    champion yet or `promote` is true. Otherwise it stays the challenger until `promote_challenger`
    runs. A version that failed the gate gets no alias, so no request is scored with it.

    Args:
        version: The registered model version.
        passed: Whether it passed the gate.
        reason: Why it failed, or empty.
        card: The model card.
        promote: Whether a version that passes becomes the champion although there is one.
    """
    mlflow_client = client()
    no_champion = alias_version(config.CHAMPION_ALIAS) is None
    name = config.MODEL_NAME
    status = "passed" if passed else "failed"
    mlflow_client.set_model_version_tag(
        name, version.version, "validation_status", status
    )
    if reason:
        mlflow_client.set_model_version_tag(
            name, version.version, "validation_reason", reason[:5000]
        )
    mlflow_client.update_model_version(name, version.version, description=card)
    if not passed:
        return
    mlflow_client.set_registered_model_alias(
        name, config.CHALLENGER_ALIAS, version.version
    )
    if promote or no_champion:
        mlflow_client.set_registered_model_alias(
            name, config.CHAMPION_ALIAS, version.version
        )


def restore_aliases(run_id: str) -> None:
    """Gives a passing version the aliases it would have got from a new run, after a replay reset.

    A second run of a retrain that finds the same training set registers nothing. After a replay reset
    has removed the aliases, that run's version would otherwise leave the replay with no champion, or
    with no challenger for the week of shadow scoring. The version becomes the champion when there is
    none, and the challenger when there is none or the challenger is an older version. A rerun of an
    earlier cutoff, when later versions exist, changes nothing.

    Args:
        run_id: The earlier run.
    """
    for version in client().search_model_versions(
        f"name='{config.MODEL_NAME}' and run_id='{run_id}'"
    ):
        if version.tags.get("validation_status") != "passed":
            continue
        challenger = alias_version(config.CHALLENGER_ALIAS)
        if challenger is None or int(challenger.version) < int(version.version):
            client().set_registered_model_alias(
                config.MODEL_NAME, config.CHALLENGER_ALIAS, version.version
            )
        if alias_version(config.CHAMPION_ALIAS) is None:
            client().set_registered_model_alias(
                config.MODEL_NAME, config.CHAMPION_ALIAS, version.version
            )


def clear_aliases() -> None:
    """Removes the champion and challenger aliases, so a replay starts again without a model.

    The registered versions stay, and the next version gets the next number.
    """
    for alias in (config.CHAMPION_ALIAS, config.CHALLENGER_ALIAS):
        if alias_version(alias) is not None:
            client().delete_registered_model_alias(config.MODEL_NAME, alias)


def promote_challenger() -> ModelVersion:
    """Makes the challenger the champion and returns it.

    Raises:
        RuntimeError: When there is no challenger.
    """
    challenger = alias_version(config.CHALLENGER_ALIAS)
    if challenger is None:
        raise RuntimeError("there is no challenger")
    client().set_registered_model_alias(
        config.MODEL_NAME, config.CHAMPION_ALIAS, challenger.version
    )
    return challenger


def main() -> None:
    """Runs `promote`: makes the challenger the champion. The servers load it when they next start."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("command", choices=["promote"])
    parser.parse_args()
    version = promote_challenger()
    print(f"version {version.version} is the champion")


if __name__ == "__main__":
    main()
