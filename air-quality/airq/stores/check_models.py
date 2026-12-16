"""Checks that Ollama answers, that both models are pulled and that the context is long enough.

python -m airq.stores.check_models
"""

import sys

import requests

from airq.core import config
from airq.stores import ollama

_CONTEXT_LENGTH = 8192


def _fail(message: str) -> None:
    """Prints the message and stops with an error."""
    print(message, file=sys.stderr)
    sys.exit(1)


def main() -> None:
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


if __name__ == "__main__":
    main()
