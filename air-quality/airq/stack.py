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
from airq.stores import airflow, s3

PROFILES = ["catalog", "feast", "mlflow", "airflow", "trino", "telemetry"]
DAGS = ["airq_features", "airq_training", "airq_inference", "airq_assistant_eval"]
ENV_FILE = config.PROJECT_ROOT / ".odctl" / ".env"
# The packages the DAGs import that odctl's Airflow image does not install. Airflow's container
# installs them when it is created, from `_AIRFLOW_PIP_DEPS` in `.odctl/.env`.
AIRFLOW_PACKAGES = [
    "desflow[iceberg]>=1.3.0,<2",
    "dateparser==1.5.1",
    "pydantic-ai-slim[openai]==2.79.0",
]
PAGES = {
    "Airflow": "http://127.0.0.1:8085",
    "MLflow": "http://127.0.0.1:5004",
    "Feast UI": "http://127.0.0.1:8890/p/airq",
    "Grafana": "http://127.0.0.1:3004",
}
CONTEXT_LENGTH = 8192
# The odctl beside this Python, so the script works without activating the environment.
_BESIDE = Path(sys.executable).parent / "odctl"
ODCTL = str(_BESIDE) if _BESIDE.exists() else "odctl"


def fail(message: str) -> None:
    """Prints the message and stops with an error."""
    print(message, file=sys.stderr)
    sys.exit(1)


def set_pip_deps(text: str, packages: list[str]) -> str:
    """Returns the `.env` text with its active `_AIRFLOW_PIP_DEPS=` line set to the packages.

    The commented example above that line stays as it is.
    """
    lines = text.splitlines()
    found = [i for i, line in enumerate(lines) if line.startswith("_AIRFLOW_PIP_DEPS=")]
    if not found:
        raise ValueError("no active _AIRFLOW_PIP_DEPS= line")
    lines[found[-1]] = f'_AIRFLOW_PIP_DEPS="{" ".join(packages)}"'
    return "\n".join(lines) + "\n"


def wait_for(what: str, check, seconds: int, hint: str):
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
    fail(f"{what} did not happen within {seconds} seconds. {hint}")


def airflow_get(path: str, **params) -> dict:
    reply = requests.get(
        f"{config.AIRFLOW_URL}/api/v2/{path}",
        params=params,
        headers=airflow.headers(),
        timeout=airflow.TIMEOUT,
    )
    reply.raise_for_status()
    return reply.json()


def listed_dags() -> list[str] | None:
    """Returns the airq DAGs Airflow lists once all four are there, or None before."""
    errors = airflow_get("importErrors")["import_errors"]
    if errors:
        fail(
            "Airflow could not import a DAG:\n"
            + "\n".join(e["stack_trace"] for e in errors)
        )
    dags = [d["dag_id"] for d in airflow_get("dags", dag_id_pattern="airq_")["dags"]]
    return sorted(dags) if set(DAGS) <= set(dags) else None


def unpause(dag_id: str) -> None:
    reply = requests.patch(
        f"{config.AIRFLOW_URL}/api/v2/dags/{dag_id}",
        json={"is_paused": False},
        headers=airflow.headers(),
        timeout=airflow.TIMEOUT,
    )
    reply.raise_for_status()


def up() -> None:
    """Starts the services, with the packages Airflow's container needs for the DAGs later."""
    if not ENV_FILE.exists():
        subprocess.run([ODCTL, "init"], check=True)
    ENV_FILE.write_text(set_pip_deps(ENV_FILE.read_text(), AIRFLOW_PACKAGES))
    subprocess.run([ODCTL, "up", *PROFILES], check=True)
    print("\nReady. Log in with user / password:")
    for name, url in PAGES.items():
        print(f"  {name:<9} {url}")


def deploy_dags() -> None:
    """Uploads the DAGs, checks that Airflow imports all four, and unpauses them."""
    wait_for(
        "Airflow's API answering",
        lambda: airflow.token() or None,
        600,
        "Run `odctl logs airflow` to see why.",
    )
    uploaded, _ = s3.upload_dags()
    print(f"DAG files uploaded: {uploaded}")
    dags = wait_for(
        "Airflow listing the four airq DAGs",
        listed_dags,
        300,
        "Run `docker exec airflow airflow dags list-import-errors`.",
    )
    print(f"DAGs listed, with no import errors: {', '.join(dags)}")
    for dag_id in DAGS:
        unpause(dag_id)
    print(f"Unpaused: {', '.join(DAGS)}")


def ollama(path: str, **body) -> dict:
    base = config.OLLAMA_URL.removesuffix("/v1")
    if body:
        reply = requests.post(f"{base}/api/{path}", json=body, timeout=600)
    else:
        reply = requests.get(f"{base}/api/{path}", timeout=10)
    reply.raise_for_status()
    return reply.json()


def check_models() -> None:
    """Checks that Ollama answers, that both models are pulled and that the context is long enough."""
    try:
        pulled = {m["name"] for m in ollama("tags")["models"]}
    except requests.RequestException:
        fail(
            f"Ollama does not answer. Start it with: OLLAMA_CONTEXT_LENGTH={CONTEXT_LENGTH} ollama serve"
        )
    needed = [
        m.removeprefix("ollama:").lstrip("/")
        for m in (config.ASSISTANT_MODEL, config.JUDGE_MODEL)
    ]
    missing = [m for m in needed if m not in pulled and f"{m}:latest" not in pulled]
    if missing:
        fail(
            "Pull the missing models:\n"
            + "\n".join(f"  ollama pull {m}" for m in missing)
        )
    ollama("generate", model=needed[0], prompt="", keep_alive="1m")
    loaded = {m["name"]: m for m in ollama("ps")["models"]}
    context = loaded[needed[0]]["context_length"]
    if context < CONTEXT_LENGTH:
        fail(
            f"Ollama serves a context of {context} tokens and the assistant needs {CONTEXT_LENGTH}. "
            f"Stop Ollama and start it with: OLLAMA_CONTEXT_LENGTH={CONTEXT_LENGTH} ollama serve"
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
    {"up": up, "deploy-dags": deploy_dags, "check-models": check_models}[args.command]()


if __name__ == "__main__":
    main()
