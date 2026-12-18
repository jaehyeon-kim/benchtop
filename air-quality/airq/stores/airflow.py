"""Airflow's REST API as your machine reaches it: a login token, posting an asset event, and the model settings.

python -m airq.stores.airflow set-model    # store this shell's hosted model and key for the DAGs
"""

import argparse
import json

import requests

from airq.core import config, model_env


def token() -> str:
    """Returns a short-lived API token for the stack's Airflow login.

    Returns:
        The access token.

    Raises:
        requests.ConnectionError: When Airflow does not answer.
        requests.HTTPError: When Airflow refuses the login.
    """
    reply = requests.post(
        f"{config.AIRFLOW_URL}/auth/token",
        json={"username": config.AIRFLOW_USER, "password": config.AIRFLOW_PASSWORD},
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()
    return reply.json()["access_token"]


def headers() -> dict[str, str]:
    """Returns the request headers that carry a fresh API token.

    Returns:
        The `Authorization` header.

    Raises:
        requests.ConnectionError: When Airflow does not answer.
        requests.HTTPError: When Airflow refuses the login.
    """
    return {"Authorization": f"Bearer {token()}"}


def _asset_id(name: str) -> int | None:
    """Returns the id of the asset with this name, or None when no uploaded DAG declares it."""
    reply = requests.get(
        f"{config.AIRFLOW_URL}/api/v2/assets",
        params={"name_pattern": name},
        headers=headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()
    for asset in reply.json()["assets"]:
        if asset["name"] == name:
            return asset["id"]
    return None


def update_asset(name: str, reason: str) -> bool:
    """Posts an event for an asset, which starts every DAG scheduled on it.

    Args:
        name: The asset's name, such as `airq_models`.
        reason: Why the asset changed, kept on the event.

    Returns:
        Whether the event was posted. It is not when Airflow has no DAG that declares the asset,
        which is the case until the DAGs are uploaded.

    Raises:
        requests.HTTPError: When Airflow answers a call with an error status.
    """
    try:
        found = _asset_id(name)
    except requests.ConnectionError:
        return False
    if found is None:
        return False
    reply = requests.post(
        f"{config.AIRFLOW_URL}/api/v2/assets/events",
        json={"asset_id": found, "extra": {"reason": reason}},
        headers=headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()
    return True


def set_model() -> list[str]:
    """Stores this shell's model settings and provider keys in Airflow, and returns their names.

    It replaces what an earlier run stored, so a shell with none set goes back to the local models.

    Returns:
        The names of the settings stored, sorted.

    Raises:
        requests.HTTPError: When Airflow answers with an error status.
    """
    names = model_env.from_shell()
    body = {"key": model_env.VARIABLE, "value": json.dumps(names)}
    url = f"{config.AIRFLOW_URL}/api/v2/variables"
    reply = requests.patch(
        f"{url}/{model_env.VARIABLE}",
        json=body,
        headers=headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    if reply.status_code == 404:
        reply = requests.post(
            url, json=body, headers=headers(), timeout=config.AIRFLOW_TIMEOUT
        )
    reply.raise_for_status()
    return sorted(names)


def main() -> None:
    """Parses the command line and stores the model settings."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["set-model"])
    parser.parse_args()
    names = set_model()
    print(
        f"stored {', '.join(names)} for the DAGs"
        if names
        else "stored no model settings: the DAGs use the local Ollama models"
    )


if __name__ == "__main__":
    main()
