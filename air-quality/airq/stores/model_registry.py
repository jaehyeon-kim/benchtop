"""The registered model's aliases: which version is the champion and which is the challenger.

python -m airq.stores.model_registry show      # print the champion and the challenger
python -m airq.stores.model_registry promote   # swap them and start the inference and evaluation
"""

import argparse
import warnings
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient

from airq.core import config
from airq.stores import airflow

_ROLES = ("champion", "challenger")


@dataclass(frozen=True)
class Served:
    """A model version that inference serves, with the role it has now and the features it reads."""

    role: str
    version: int
    features: tuple[str, ...]


def client() -> MlflowClient:
    """Returns an MLflow client for the stack's tracking server and registry.

    Returns:
        The client.
    """
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    return MlflowClient(config.MLFLOW_URI, config.MLFLOW_URI)


def versions() -> dict[str, int]:
    """Returns the version number of each role that has one.

    Returns:
        The version number by role, `champion` and `challenger`.
    """
    found: dict[str, int] = {}
    registry = client()
    for role in _ROLES:
        try:
            found[role] = int(
                registry.get_model_version_by_alias(config.MODEL_NAME, role).version
            )
        except mlflow.exceptions.MlflowException:
            continue
    return found


def served() -> list[Served]:
    """Returns every version that has a role, with the features it was trained on.

    Returns:
        One entry for each version that holds a role.

    Raises:
        KeyError: When a version has no `feature_set` tag.
    """
    registry = client()
    result = []
    for role, version in versions().items():
        tags = registry.get_model_version(config.MODEL_NAME, str(version)).tags
        features = tuple(tags[config.FEATURE_SET_TAG].split(","))
        result.append(Served(role, version, features))
    return result


def set_alias(role: str, version: int) -> None:
    """Points a role at a model version.

    Args:
        role: `champion` or `challenger`.
        version: The model version number.
    """
    client().set_registered_model_alias(config.MODEL_NAME, role, str(version))


def promote(announce: bool = True) -> dict[str, int]:
    """Swaps the champion and the challenger, and posts an `airq_models` asset event.

    The event starts the inference for the new champion. An alias moved any other way, such as in
    MLflow's UI, starts nothing.

    Args:
        announce: Whether to post the asset event.

    Returns:
        The version number of each role after the swap.

    Raises:
        LookupError: When there is no challenger to promote.

    Warns:
        UserWarning: When the event was not posted, because Airflow did not answer or no uploaded
            DAG declares the asset. The aliases are swapped and no inference runs.
    """
    now = versions()
    if "challenger" not in now or "champion" not in now:
        raise LookupError(
            "promote needs both a champion and a challenger: train v1 and v2 first"
        )
    set_alias("champion", now["challenger"])
    set_alias("challenger", now["champion"])
    if announce and not airflow.update_asset(
        config.ASSET_MODELS,
        f"promote: champion is now version {now['challenger']}",
    ):
        warnings.warn(
            "The aliases are swapped, but no inference will run: Airflow did not answer, or no "
            f"uploaded DAG declares the asset {config.ASSET_MODELS}",
            stacklevel=2,
        )
    return versions()


def main() -> None:
    """Parses the command line and runs `show` or `promote`."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["show", "promote"])
    args = parser.parse_args()
    print(promote() if args.command == "promote" else versions())


if __name__ == "__main__":
    main()
