"""Ollama as the process reaches it: the model names, its native API and the memory a model holds."""

import requests

from airq.core import config


def is_ollama(model: str) -> bool:
    """Returns whether a Pydantic AI or MLflow model name is a model on the host's Ollama.

    Args:
        model: The model name, such as `ollama:qwen3:4b-instruct` or `ollama:/qwen3.5:9b`.

    Returns:
        True when the name starts with the Ollama prefix.
    """
    return model.startswith(config.OLLAMA_PREFIX)


def model_name(model: str) -> str:
    """Returns the name Ollama knows a model by, without the prefix and the MLflow slash.

    Args:
        model: The model name, such as `ollama:qwen3:4b-instruct` or `ollama:/qwen3.5:9b`.

    Returns:
        The name, such as `qwen3:4b-instruct`.
    """
    return model.removeprefix(config.OLLAMA_PREFIX).lstrip("/")


def _api_url(path: str) -> str:
    return f"{config.OLLAMA_URL.removesuffix('/v1')}/api/{path}"


def api(path: str, **body) -> dict:
    """Calls Ollama's native API: a POST with the body when there is one, else a GET.

    Args:
        path: The path after `/api/`, such as `tags` or `generate`.
        **body: The JSON body of a POST.

    Returns:
        The reply's JSON.

    Raises:
        requests.RequestException: When Ollama does not answer or answers with an error status.
    """
    if body:
        reply = requests.post(_api_url(path), json=body, timeout=600)
    else:
        reply = requests.get(_api_url(path), timeout=10)
    reply.raise_for_status()
    return reply.json()


def check_server(model: str) -> None:
    """Stops at once when Ollama does not answer, for a local model.

    Without it every question waits for its retries and timeouts, and a run of 56 questions takes
    more than an hour to fail.

    Args:
        model: The model name. A hosted model needs no local server, so it is not checked.

    Raises:
        RuntimeError: When the model server at `LLM_BASE_URL` does not answer.
    """
    if not is_ollama(model):
        return
    try:
        requests.get(f"{config.OLLAMA_URL}/models", timeout=5).raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"The model server does not answer at {config.OLLAMA_URL}: {error}"
        ) from error


def memory_gb(model: str) -> float | None:
    """Returns the memory Ollama holds for a loaded model, in GB, or None when it is not loaded.

    Args:
        model: The model name.

    Returns:
        The size in GB, rounded to one decimal.
    """
    name = model_name(model)
    loaded = requests.get(_api_url("ps"), timeout=10).json()["models"]
    sizes = []
    for item in loaded:
        if item["name"] in (name, f"{name}:latest"):
            sizes.append(item["size"])
    return round(sizes[0] / 1e9, 1) if sizes else None


def unload(model: str) -> None:
    """Asks Ollama to free a model's memory, so the next model is measured on its own.

    Args:
        model: The model name.
    """
    requests.post(
        _api_url("generate"),
        json={"model": model_name(model), "keep_alive": 0},
        timeout=60,
    )
