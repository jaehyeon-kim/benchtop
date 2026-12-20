"""The forecast assistant: a Pydantic AI agent with four tools over the forecast tables.

    python -m airq.app.assistant "What is the forecast for tomorrow?"
    python -m airq.app.assistant --tags last    # the versions the newest answer recorded

The system prompt is the registered prompt `airq-assistant`, loaded from the alias `production`.
Each answer is traced in MLflow, and each trace records the champion and challenger forecast
model versions that the answer explains.
"""

import argparse
import logging
import warnings
from dataclasses import dataclass
from datetime import date, datetime

import dateparser
import mlflow
import mlflow.pydantic_ai
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.ollama import OllamaProvider

from airq.app import prompts, reports
from airq.core import config, days
from airq.stores import model_registry, ollama


class AssistantFailed(Exception):
    """The agent did not answer, for example because the model server did not respond."""


@dataclass(frozen=True)
class _Reply:
    """What `Assistant.ask` returns: the answer, the id of its trace, and the failure if any.

    When the agent fails, `text` is empty and `error` says why, so the trace records the failure
    and a caller decides how to show it.
    """

    text: str
    trace_id: str | None
    error: str | None = None


@dataclass(frozen=True)
class _ParsedDays:
    """What the user wrote as days: the days that parse, and the texts that do not."""

    read: list[date]
    unread: list[str]


def parse_day(text: str, today: date) -> date | None:
    """Reads a day the way a user writes it, such as `tomorrow`, `next Saturday` or `1 December`.

    A weekday name means the next one, and `last` or `ago` means the past.

    Args:
        text: The day as the user wrote it.
        today: The date the words are relative to.

    Returns:
        The day, or None when the text is not a day.
    """
    settings = {
        # dateparser reads a day as local time, so the base has no time zone.
        "RELATIVE_BASE": datetime(today.year, today.month, today.day),  # noqa: DTZ001
        "PREFER_DATES_FROM": "future",
    }
    parsed = dateparser.parse(text, settings=settings)
    return parsed.date() if parsed else None


def _label(day: date) -> str:
    return f"{day:%A} {day.isoformat()}"


def _version_uri(version: int) -> str:
    return f"prompts:/{config.PROMPT_NAME}/{version}"


def _parse_days(texts: list[str], today: date) -> _ParsedDays:
    """Splits what the user wrote into days that parse and texts that do not."""
    found, unread = [], []
    for text in texts:
        day = parse_day(text, today)
        if day is None:
            unread.append(text)
        else:
            found.append(day)
    return _ParsedDays(found, unread)


def get_forecast(ctx: RunContext[date], days: list[str]) -> str:
    """Returns the champion model's forecast PM2.5 in micrograms per cubic metre for each day.

    Args:
        ctx: The run, whose dependency is today's date.
        days: The days as the user wrote them, such as "tomorrow" or "next Saturday".

    Returns:
        One line for each day, and for several days a last line with every day's value, the lowest
        and the highest.
    """
    parsed = _parse_days(days, ctx.deps)
    lines = [f"Could not read the day {text!r}." for text in parsed.unread]
    made = []
    for day in parsed.read:
        forecast = reports.champion_forecast(day, ctx.deps)
        if forecast is None:
            lines.append(f"{_label(day)}: no forecast has been made for this day.")
        else:
            made.append(forecast)
            lines.append(
                f"{_label(day)}: forecast {forecast.value:.1f} (champion, model version {forecast.model_version}, {forecast.lead_days} days ahead)."
            )
    if len(made) > 1:
        # A small model picks the lowest or the highest of several values unreliably, so the tool says
        # it. The model copies this last line alone, and with only the two extremes in it, it left out
        # the day between them, so the line carries every day's value too.
        lowest = min(made, key=lambda item: item.value)
        highest = max(made, key=lambda item: item.value)
        every = ", ".join(f"{_label(item.day)} {item.value:.1f}" for item in made)
        lines.append(
            f"All {len(made)} days: {every}. Lowest: {_label(lowest.day)} at {lowest.value:.1f}. "
            f"Highest: {_label(highest.day)} at {highest.value:.1f}."
        )
    return "\n".join(lines)


def compare_forecast(ctx: RunContext[date], first_day: str, second_day: str) -> str:
    """Compares the champion's forecast for two days: which is higher, by how much, and which has cleaner air.

    Args:
        ctx: The run, whose dependency is today's date.
        first_day: The first day as the user wrote it.
        second_day: The second day as the user wrote it.

    Returns:
        The two values, the higher day and the cleaner day, or a sentence saying why it cannot compare.
    """
    parsed = _parse_days([first_day, second_day], ctx.deps)
    if parsed.unread or len(parsed.read) != 2:
        return f"Could not read the days {parsed.unread or [first_day, second_day]!r}."
    first, second = (reports.champion_forecast(day, ctx.deps) for day in parsed.read)
    if first is None or second is None:
        return "No forecast has been made for one of the days."
    higher, lower = (first, second) if first.value >= second.value else (second, first)
    if higher.value == lower.value:
        cleaner = "Both days have the same forecast, so neither has cleaner air."
    else:
        # The small model read "higher" as better and named the dirtier day as cleaner, so the tool says
        # it. The model copies this last sentence alone, so it carries both values.
        cleaner = (
            f"Lower PM2.5 is cleaner air, so {_label(lower.day)} at {lower.value:.1f} has cleaner air "
            f"than {_label(higher.day)} at {higher.value:.1f}."
        )
    return (
        f"{_label(first.day)}: {first.value:.1f}. {_label(second.day)}: {second.value:.1f}. "
        f"{_label(higher.day)} is higher by {higher.value - lower.value:.1f}. {cleaner}"
    )


def get_observed(ctx: RunContext[date], days: list[str]) -> str:
    """Returns the measured mean PM2.5 in micrograms per cubic metre for days that have ended.

    Args:
        ctx: The run, whose dependency is today's date.
        days: The days as the user wrote them, such as "yesterday" or "1 December".

    Returns:
        One line for each day, with the measured value and whether it is above the WHO's 24-hour
        guideline, or a note that there is none.
    """
    parsed = _parse_days(days, ctx.deps)
    lines = [f"Could not read the day {text!r}." for text in parsed.unread]
    for day in parsed.read:
        value = reports.observed(day, ctx.deps)
        if value is None:
            lines.append(f"{_label(day)}: no measurement for this day.")
        else:
            # The model called 15.9 "good" with nothing to go on, so the tool says where the level
            # stands. The sentence has no number, so the guideline is not read as a day's value.
            place = "above" if value > config.WHO_PM25_24H_GUIDELINE else "within"
            lines.append(
                f"{_label(day)}: measured {value:.1f}, {place} the WHO's 24-hour guideline for PM2.5."
            )
    return "\n".join(lines)


def get_model_error(ctx: RunContext[date], last_days: int = 30) -> str:
    """Returns the mean absolute error of the champion and the challenger over the last days.

    Args:
        ctx: The run, whose dependency is today's date.
        last_days: How many days before today to score.

    Returns:
        One line for each role, and a last line that compares the two with both errors, or says
        that only one has been scored.
    """
    errors = reports.model_error(ctx.deps, last_days)
    if not errors:
        return "No forecast has been scored yet."
    lines = [
        f"{role} (model version {scored.version}): mean absolute error {scored.error:.2f} over the last {last_days} days."
        for role, scored in errors.items()
    ]
    # The small model copies the last line alone, so it carries both errors, and with one model
    # scored it says so: from a single line the model claimed that model was the more accurate.
    if len(errors) == 2:
        better, worse = sorted(errors, key=lambda role: errors[role].error)
        lines.append(
            f"The {better} (model version {errors[better].version}) has been more accurate, with a mean "
            f"absolute error of {errors[better].error:.2f} against the {worse}'s {errors[worse].error:.2f}."
        )
    else:
        # With a line that only said the two could not be compared, the model still answered with
        # the question's words, "the challenger has been more accurate", so the line answers it.
        (only,) = errors
        other = "challenger" if only == "champion" else "champion"
        lines.append(
            f"Neither model can be called more accurate: only the {only} (model version {errors[only].version}) "
            f"has scored forecasts over the last {last_days} days, with a mean absolute error of "
            f"{errors[only].error:.2f}, and the {other} has none to compare with."
        )
    return "\n".join(lines)


def _build_model(name: str) -> OpenAIChatModel | str:
    """Returns the Pydantic AI model for a name: an Ollama model on the host, or a hosted one by its name."""
    if ollama.is_ollama(name):
        return OpenAIChatModel(
            name.removeprefix(config.OLLAMA_PREFIX),
            provider=OllamaProvider(base_url=config.OLLAMA_URL),
        )
    return name


def build_agent(model_name: str, instructions: str) -> Agent:
    """Builds the agent: four tools and the registered prompt as instructions.

    Args:
        model_name: A Pydantic AI model name: `ollama:<model>` or a hosted one.
        instructions: The system prompt, with today's date filled in.

    Returns:
        The agent, with a bounded output and time, and `today` as its dependency type.
    """
    # Bounded output and time: a model that loops must fail the question, not stop the evaluation.
    settings = OpenAIChatModelSettings(temperature=0, max_tokens=600, timeout=120)
    if ollama.is_ollama(model_name):
        # Ollama models that think are told not to: the answers are short lookups.
        settings["openai_reasoning_effort"] = "none"
    return Agent(
        _build_model(model_name),
        deps_type=date,
        instructions=instructions,
        tools=[get_forecast, compare_forecast, get_observed, get_model_error],
        model_settings=settings,
    )


def setup() -> None:
    """Points MLflow at the stack, traces every agent run, and sends traces to `telemetry` as well.

    The dual export sends one trace to MLflow and to Tempo, over OTLP/HTTP. Inside Airflow's
    container the traces go to MLflow only. It returns nothing.
    """
    # MLflow 3.18's Pydantic AI autolog still calls `usage()`, which Pydantic AI 2 made a property.
    warnings.filterwarnings("ignore", message=".*`usage` is a property.*")
    # Its autolog warns on every run that MCP tools are not traced; the assistant has no MCP tools.
    logging.getLogger("mlflow.pydantic_ai.autolog_v2").setLevel(logging.ERROR)
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.ASSISTANT_EXPERIMENT)
    mlflow.pydantic_ai.autolog()


class Assistant:
    """One app version: a prompt version on one model."""

    def __init__(
        self,
        model_name: str = config.ASSISTANT_MODEL,
        alias: str | None = None,
        prompt_version: int | None = None,
    ):
        """Loads the prompt, either the version given or the one an alias points at (`production` by default).

        Args:
            model_name: A Pydantic AI model name: `ollama:<model>` or a hosted one.
            alias: The prompt alias to load, `production` by default. Ignored with `prompt_version`.
            prompt_version: The prompt version to load.

        Raises:
            LookupError: When the prompt is not registered and an alias is loaded.
        """
        if prompt_version:
            self.prompt = mlflow.genai.load_prompt(_version_uri(prompt_version))
        else:
            self.prompt = prompts.load(alias or config.PROMPT_ALIAS)
        self.model_name = model_name
        self.session_id: str | None = None
        self.trace_tags: dict[str, str] = {}
        self.app_name = f"airq-assistant-v{self.prompt.version}"

    def _record_versions(self) -> None:
        """Records the forecast versions and the prompt version on the app version and on the current trace."""
        roles = model_registry.versions()
        tags = {
            "airq.champion_version": str(roles.get("champion", "")),
            "airq.challenger_version": str(roles.get("challenger", "")),
            "airq.prompt_version": str(self.prompt.version),
            "airq.model": self.model_name,
        }
        active = mlflow.set_active_model(name=self.app_name)
        mlflow.set_logged_model_tags(active.model_id, tags)
        self.trace_tags = tags

    def ask(self, question: str, today: date | None = None) -> _Reply:
        """Answers one question as of `today`, which is the date in the prompt and the agent's dependency.

        The trace gets its tags after it ends, through the client, because with the OTLP dual export
        `mlflow.update_current_trace` finds no active trace.

        Args:
            question: What the user asked.
            today: The date to answer as of, the project's today by default (the day after its last
                measured day). An evaluation record fixes it.

        Returns:
            The answer text and the trace id, or an empty text and the error when the agent fails.
        """
        text, error = "", None
        # The session id is trace metadata, which MLflow's session search reads. It is set for the
        # trace that the call creates, because metadata cannot change after a trace ends.
        with mlflow.tracing.context(session_id=self.session_id):
            try:
                text = self._answer(question, today or days.today())
            except AssistantFailed as failure:
                error = str(failure)
        trace_id = mlflow.get_last_active_trace_id(thread_local=True)
        if trace_id:
            client = MlflowClient()
            for key, value in self.trace_tags.items():
                client.set_trace_tag(trace_id, key, value)
        return _Reply(text, trace_id, error)

    @mlflow.trace(name="airq_assistant")
    def _answer(self, question: str, today: date) -> str:
        """Runs the agent inside the trace and returns its answer.

        Raises:
            AssistantFailed: When the agent run fails; the trace records it as an error.
        """
        self._record_versions()
        # Loading the prompt inside the trace links this version to the trace.
        prompt = mlflow.genai.load_prompt(_version_uri(self.prompt.version))
        instructions = prompt.format(today=today.isoformat(), weekday=f"{today:%A}")
        agent = build_agent(self.model_name, instructions)
        try:
            return str(agent.run_sync(question, deps=today).output)
        except Exception as error:
            raise AssistantFailed(str(error)) from error


def _last_trace_id() -> str:
    """Returns the id of the newest answer asked outside an evaluation.

    Raises:
        LookupError: When no question has been asked.
    """
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    if experiment is not None:
        for trace in mlflow.search_traces(
            locations=[experiment.experiment_id],
            order_by=["timestamp DESC"],
            max_results=50,
            return_type="list",
        ):
            # An evaluation's traces carry the run they belong to.
            if "mlflow.sourceRun" not in trace.info.request_metadata:
                return trace.info.trace_id
    raise LookupError("no question has been asked yet")


def resolve(trace_id: str) -> str:
    """Returns the trace id, or the newest answer's id when it is `last`.

    Args:
        trace_id: A trace id, or `last`.

    Returns:
        The trace id.

    Raises:
        LookupError: When it is `last` and no question has been asked.
    """
    return _last_trace_id() if trace_id == "last" else trace_id


def main() -> None:
    """Asks one question from the command line, or prints a trace's tags.

    Raises:
        SystemExit: When MLflow refuses the question, with MLflow's message.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument(
        "--today", type=date.fromisoformat, help="answer as of this date, YYYY-MM-DD"
    )
    parser.add_argument(
        "--tags",
        metavar="TRACE_ID",
        help="print a trace's airq tags; `last` is the newest answer",
    )
    args = parser.parse_args()
    setup()
    if args.tags:
        tags = mlflow.get_trace(resolve(args.tags)).info.tags
        airq_tags = {}
        for key, value in sorted(tags.items()):
            if key.startswith("airq."):
                airq_tags[key] = value
        print(airq_tags)
        return
    if not args.question:
        parser.error("give a question, or --tags")
    try:
        reply = Assistant().ask(args.question, args.today)
    except MlflowException as error:
        raise SystemExit(str(error)) from error
    print(reply.text or f"The assistant failed: {reply.error}")
    print(f"trace {reply.trace_id}")


if __name__ == "__main__":
    main()
