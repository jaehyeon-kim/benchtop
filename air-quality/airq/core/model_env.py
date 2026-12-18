"""The model settings and provider keys that the Airflow container needs for a hosted model.

odctl passes only `LLM_BASE_URL` and `LLM_MODEL` into Airflow, so the name of a hosted model and its
key cannot reach a DAG through the environment. `python -m airq.stores.airflow set-model` copies
them from your shell into the Airflow Variable `VARIABLE`, whose name makes Airflow hide its value in
the UI and the logs. The evaluation DAG puts them into its own environment before it calls a model.
With none set, it uses the local Ollama models.

This module imports nothing from `airq`, because `airq.core.config` reads the environment when it
is first imported.
"""

import importlib
import json
import os
import sys

VARIABLE = "airq_model_secret"
# The settings that choose the models, and the key variables of the providers that Pydantic AI and
# MLflow call.
NAMES = (
    "AIRQ_MODEL",
    "AIRQ_JUDGE_MODEL",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
)


def from_shell() -> dict[str, str]:
    """Returns the settings in `NAMES` that this shell sets."""
    return {name: os.environ[name] for name in NAMES if os.environ.get(name)}


def apply_in_airflow() -> None:
    """Puts the settings that `set-model` stored into this task's environment.

    The DAG file imports `airq.core.config` when Airflow parses it, before the task runs, so the
    module is read again after the settings are in place. Call it in a task before anything else
    from `airq` is imported.
    """
    from airflow.sdk import Variable

    stored = Variable.get(VARIABLE, default=None)
    for name, value in json.loads(stored or "{}").items():
        os.environ[name] = value
    if "airq.core.config" in sys.modules:
        importlib.reload(sys.modules["airq.core.config"])
