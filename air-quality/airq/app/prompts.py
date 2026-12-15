"""The registered system prompt of the assistant, and its `production` alias.

python -m airq.app.prompts register      # version 1; production points at it
python -m airq.app.prompts register-v2   # version 2: rules for the questions version 1 got wrong
python -m airq.app.prompts production 2  # move the alias by hand
python -m airq.app.prompts show
"""

import argparse

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import PromptVersion
from mlflow.exceptions import MlflowException

from airq.core import config

_V1_TEMPLATE = """You are the air quality assistant for station syd-01. Today is {{weekday}} {{today}}.
Answer questions about PM2.5 in micrograms per cubic metre, using only your tools:
get_forecast and compare_forecast for the days ahead, get_observed for measured days, and get_model_error for the models.
Pass days as the user wrote them, such as "tomorrow" or "next Saturday".
Answer in one or two sentences that name each day and its value. If a tool says it has no data, say so."""

# Written from the questions version 1 got wrong in the evaluation: a range asked for with one
# day missing, a "which day" question answered from some of the days, and a question about the
# models answered with "I cannot determine".
_V2_TEMPLATE = (
    _V1_TEMPLATE
    + """
Rules:
1. A tool takes one entry for each day. For "tomorrow and the next two days", call get_forecast once with the days ["tomorrow", "in 2 days", "in 3 days"]. For "the next four days", pass four days.
2. For "which day" questions (the worst, the cleanest, the highest), get every day in the range in one get_forecast call, then name the day with the highest value for the worst and the lowest value for the cleanest, with its value.
3. For questions about how accurate or how far off the forecasts or the models are, always call get_model_error, and report the error of every model it returns.
4. Always call a tool before you answer, and quote the numbers a tool returns without changing them."""
)


def _uri(alias: str) -> str:
    return f"prompts:/{config.PROMPT_NAME}@{alias}"


def _versions() -> list[PromptVersion]:
    """Returns every registered version of the prompt, oldest first, or none when it is not registered."""
    try:
        found = list(MlflowClient().search_prompt_versions(config.PROMPT_NAME))
    except MlflowException:
        return []
    return sorted(found, key=lambda item: int(item.version))


def load(alias: str = config.PROMPT_ALIAS) -> PromptVersion:
    """Loads the prompt version an alias points at.

    Args:
        alias: The alias, `production` by default.

    Returns:
        The prompt version.

    Raises:
        LookupError: When the prompt is not registered, so `register` has to run first.
    """
    try:
        return mlflow.genai.load_prompt(_uri(alias))
    except MlflowException as error:
        raise LookupError(
            "The prompt is not registered: run python -m airq.app.prompts register first"
        ) from error


def _register() -> PromptVersion:
    """Registers version 1 and points `production` at it. Does nothing when a version exists."""
    existing = _versions()
    if existing:
        return existing[0]
    created = mlflow.genai.register_prompt(
        config.PROMPT_NAME, _V1_TEMPLATE, commit_message="First version"
    )
    mlflow.genai.set_prompt_alias(
        config.PROMPT_NAME, config.PROMPT_ALIAS, created.version
    )
    return created


def _register_v2() -> PromptVersion:
    """Registers version 2, which adds the rules. Does nothing when the newest version is this text.

    Raises:
        LookupError: When version 1 is not registered.
    """
    existing = _versions()
    if not existing:
        raise LookupError(
            "The prompt is not registered: run python -m airq.app.prompts register first"
        )
    if existing[-1].template == _V2_TEMPLATE:
        return existing[-1]
    return mlflow.genai.register_prompt(
        config.PROMPT_NAME,
        _V2_TEMPLATE,
        commit_message="Rules for ranges, which-day questions and model errors",
    )


def set_production(version: int) -> None:
    """Points the `production` alias at a prompt version.

    Args:
        version: The prompt version number.
    """
    mlflow.genai.set_prompt_alias(config.PROMPT_NAME, config.PROMPT_ALIAS, version)


def main() -> None:
    """Parses the command line and runs one prompt command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command", choices=["register", "register-v2", "production", "show"]
    )
    parser.add_argument("version", nargs="?", type=int)
    args = parser.parse_args()
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    if args.command == "register":
        print(
            f"prompt version {_register().version} registered, production points at it"
        )
    elif args.command == "register-v2":
        print(f"prompt version {_register_v2().version} holds the rules")
    elif args.command == "production":
        set_production(args.version)
        print(f"production points at prompt version {args.version}")
    else:
        live = load().version
        for item in _versions():
            marker = f" ({config.PROMPT_ALIAS})" if item.version == live else ""
            print(f"version {item.version}{marker}")


if __name__ == "__main__":
    main()
