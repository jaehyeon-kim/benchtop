"""Starts the stack, deploys the pipelines and checks the models, so each is one command.

python -m airq.stack up              # odctl's services, with the packages Airflow will need
python -m airq.stack deploy-dags     # upload the DAGs, check Airflow imports them, unpause them
python -m airq.stack check-models    # Ollama, the two models and the context length
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import requests

from airq.core import config
from airq.stores import airflow, ollama, s3

_PROFILES = ["catalog", "feast", "mlflow", "airflow", "trino", "telemetry"]
_ENV_FILE = config.PROJECT_ROOT / ".odctl" / ".env"
# The packages the DAGs import that odctl's Airflow image does not install. Airflow's container
# installs them when it is created, from `_AIRFLOW_PIP_DEPS` in `.odctl/.env`.
_AIRFLOW_PACKAGES = [
    "desflow[iceberg]>=1.3.0,<2",
    "dateparser==1.5.1",
    "pydantic-ai-slim[openai]==2.79.0",
]
_PAGES = {
    "Airflow": config.AIRFLOW_URL,
    "MLflow": config.MLFLOW_URI,
    "Feast UI": "http://127.0.0.1:8890/p/airq",
    "Grafana": "http://127.0.0.1:3004",
}
_CONTEXT_LENGTH = 8192
# The odctl beside this Python, so the script works without activating the environment.
_BESIDE = Path(sys.executable).parent / "odctl"
_ODCTL = str(_BESIDE) if _BESIDE.exists() else "odctl"


def _fail(message: str) -> None:
    """Prints the message and stops with an error."""
    print(message, file=sys.stderr)
    sys.exit(1)


def set_pip_deps(text: str, packages: list[str]) -> str:
    """Returns the `.env` text with its active `_AIRFLOW_PIP_DEPS=` line set to the packages.

    The commented example above that line stays as it is.

    Args:
        text: The text of `.odctl/.env`.
        packages: The pip requirements for Airflow's container.

    Returns:
        The text with the last active `_AIRFLOW_PIP_DEPS=` line replaced.

    Raises:
        ValueError: When the text has no active `_AIRFLOW_PIP_DEPS=` line.
    """
    lines = text.splitlines()
    found = []
    for index, line in enumerate(lines):
        if line.startswith("_AIRFLOW_PIP_DEPS="):
            found.append(index)
    if not found:
        raise ValueError("no active _AIRFLOW_PIP_DEPS= line")
    lines[found[-1]] = f'_AIRFLOW_PIP_DEPS="{" ".join(packages)}"'
    return "\n".join(lines) + "\n"


def _wait_for(what: str, check, seconds: int, hint: str):
    """Calls `check` until it returns a value that is not None, or stops after `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = check()
        except requests.RequestException:
            value = None
        if value is not None:
            return value
        time.sleep(5)
    _fail(f"{what} did not happen within {seconds} seconds. {hint}")


def _airflow_get(path: str, **params) -> dict:
    """Returns the JSON of a GET on Airflow's API."""
    reply = requests.get(
        f"{config.AIRFLOW_URL}/api/v2/{path}",
        params=params,
        headers=airflow.headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()
    return reply.json()


def _listed_dags() -> list[str] | None:
    """Returns the airq DAGs Airflow lists once all four are there, or None before."""
    errors = _airflow_get("importErrors")["import_errors"]
    if errors:
        _fail(
            "Airflow could not import a DAG:\n"
            + "\n".join(e["stack_trace"] for e in errors)
        )
    dags = [d["dag_id"] for d in _airflow_get("dags", dag_id_pattern="airq_")["dags"]]
    return sorted(dags) if set(config.DAG_IDS) <= set(dags) else None


def _unpause(dag_id: str) -> None:
    """Unpauses one DAG."""
    reply = requests.patch(
        f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}",
        json={"is_paused": False},
        headers=airflow.headers(),
        timeout=config.AIRFLOW_TIMEOUT,
    )
    reply.raise_for_status()


def _up() -> None:
    """Starts the services, with the packages Airflow's container needs for the DAGs later."""
    if not _ENV_FILE.exists():
        subprocess.run([_ODCTL, "init"], check=True)
    _ENV_FILE.write_text(set_pip_deps(_ENV_FILE.read_text(), _AIRFLOW_PACKAGES))
    subprocess.run([_ODCTL, "up", *_PROFILES], check=True)
    print("\nReady. Log in with user / password:")
    for name, url in _PAGES.items():
        print(f"  {name:<9} {url}")


def _deploy_dags() -> None:
    """Uploads the DAGs, checks that Airflow imports all four, and unpauses them."""
    _wait_for(
        "Airflow's API answering",
        lambda: airflow.token() or None,
        600,
        "Run `odctl logs airflow` to see why.",
    )
    print(f"DAG files uploaded: {s3.upload_dags().uploaded}")
    dags = _wait_for(
        "Airflow listing the four airq DAGs",
        _listed_dags,
        300,
        "Run `docker exec airflow airflow dags list-import-errors`.",
    )
    print(f"DAGs listed, with no import errors: {', '.join(dags)}")
    for dag_id in config.DAG_IDS:
        _unpause(dag_id)
    print(f"Unpaused: {', '.join(config.DAG_IDS)}")


def _check_models() -> None:
    """Checks that Ollama answers, that both models are pulled and that the context is long enough."""
    try:
        pulled = {m["name"] for m in ollama.api("tags")["models"]}
    except requests.RequestException:
        _fail(
            f"Ollama does not answer. Start it with: OLLAMA_CONTEXT_LENGTH={_CONTEXT_LENGTH} ollama serve"
        )
    needed = [
        ollama.model_name(m) for m in (config.ASSISTANT_MODEL, config.JUDGE_MODEL)
    ]
    missing = []
    for name in needed:
        if name not in pulled and f"{name}:latest" not in pulled:
            missing.append(name)
    if missing:
        _fail(
            "Pull the missing models:\n"
            + "\n".join(f"  ollama pull {m}" for m in missing)
        )
    ollama.api("generate", model=needed[0], prompt="", keep_alive="1m")
    loaded = {m["name"]: m for m in ollama.api("ps")["models"]}
    context = loaded[needed[0]]["context_length"]
    if context < _CONTEXT_LENGTH:
        _fail(
            f"Ollama serves a context of {context} tokens and the assistant needs {_CONTEXT_LENGTH}. "
            f"Stop Ollama and start it with: OLLAMA_CONTEXT_LENGTH={_CONTEXT_LENGTH} ollama serve"
        )
    print(
        f"Ollama answers, with a context of {context} tokens. Pulled: {', '.join(needed)}"
    )


def main() -> None:
    """Parses the command line and runs the command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["up", "deploy-dags", "check-models"])
    args = parser.parse_args()
    commands = {"up": _up, "deploy-dags": _deploy_dags, "check-models": _check_models}
    commands[args.command]()


if __name__ == "__main__":
    main()
