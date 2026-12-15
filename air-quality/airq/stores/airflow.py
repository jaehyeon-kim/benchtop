"""Airflow's REST API as your machine reaches it: a login token, and posting an asset event."""

import requests

from airq.core import config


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
