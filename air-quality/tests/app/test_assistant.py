from datetime import date

import mlflow
import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from airq.app import assistant, reports
from airq.core import config
from airq.stores import model_registry

TODAY = date(2026, 11, 28)  # a Saturday


def context() -> RunContext[date]:
    return RunContext(deps=TODAY, model=TestModel(), usage=RunUsage())


@pytest.fixture
def forecasts(monkeypatch):
    """The champion has a forecast for the next three days and none after."""
    values = {
        date(2026, 11, 29): 10.3,
        date(2026, 11, 30): 11.6,
        date(2026, 12, 1): 14.1,
    }

    def champion_forecast(day, today):
        if day not in values:
            return None
        return reports.Forecast(day, values[day], today, 2, 1)

    monkeypatch.setattr(reports, "champion_forecast", champion_forecast)
    monkeypatch.setattr(
        reports, "observed", lambda day, today: 20.97 if day < today else None
    )

    def model_error(today, last_days=30):
        return {
            "champion": reports.ModelError(1, 2.8),
            "challenger": reports.ModelError(3, 1.6),
        }

    monkeypatch.setattr(reports, "model_error", model_error)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("tomorrow", date(2026, 11, 29)),
        ("in 2 days", date(2026, 11, 30)),
        ("yesterday", date(2026, 11, 27)),
        ("Monday", date(2026, 11, 30)),
    ],
)
def test_days_are_read_the_way_users_write_them(text, expected):
    assert assistant.parse_day(text, TODAY) == expected


def test_an_unreadable_day_is_none():
    assert assistant.parse_day("blorp", TODAY) is None


def test_get_forecast_names_each_day_and_value(forecasts):
    answer = assistant.get_forecast(context(), ["tomorrow", "in 3 days"])
    assert "10.3" in answer and "14.1" in answer
    assert "Sunday 2026-11-29" in answer


def test_get_forecast_of_several_days_names_the_lowest_and_the_highest(forecasts):
    answer = assistant.get_forecast(context(), ["tomorrow", "in 2 days", "in 3 days"])
    # The last line carries every day as well, because the model copies it alone.
    assert answer.splitlines()[-1] == (
        "All 3 days: Sunday 2026-11-29 10.3, Monday 2026-11-30 11.6, Tuesday 2026-12-01 14.1. "
        "Lowest: Sunday 2026-11-29 at 10.3. Highest: Tuesday 2026-12-01 at 14.1."
    )


def test_get_forecast_of_one_day_names_no_extremes(forecasts):
    assert "Lowest" not in assistant.get_forecast(context(), ["tomorrow"])


def test_get_forecast_says_when_there_is_none(forecasts):
    assert "no forecast" in assistant.get_forecast(context(), ["in 6 days"])


def test_compare_names_the_higher_day_and_the_gap(forecasts):
    answer = assistant.compare_forecast(context(), "tomorrow", "in 3 days")
    assert "Tuesday 2026-12-01 is higher by 3.8" in answer
    # The lower day is named as the cleaner one, which the small model got backwards on its own.
    assert (
        "so Sunday 2026-11-29 at 10.3 has cleaner air than Tuesday 2026-12-01 at 14.1."
        in answer
    )


def test_get_observed_reads_only_days_that_have_ended(forecasts):
    assert "measured 20.97" not in assistant.get_observed(context(), ["tomorrow"])
    assert "measured 21.0" in assistant.get_observed(context(), ["yesterday"])


def test_get_observed_places_the_level_against_the_who_guideline(
    forecasts, monkeypatch
):
    # The model called a level "good" with nothing to go on, so the tool says where it stands.
    assert (
        "measured 21.0, above the WHO's 24-hour guideline for PM2.5."
        in assistant.get_observed(context(), ["yesterday"])
    )
    monkeypatch.setattr(reports, "observed", lambda day, today: 15.0)
    assert (
        "measured 15.0, within the WHO's 24-hour guideline"
        in assistant.get_observed(context(), ["yesterday"])
    )


def test_model_error_names_the_more_accurate_model(forecasts):
    answer = assistant.get_model_error(context())
    assert "champion" in answer and "challenger" in answer
    # The last line carries both errors, because the model copies it alone.
    assert answer.splitlines()[-1] == (
        "The challenger (model version 3) has been more accurate, with a mean absolute error of 1.60"
        " against the champion's 2.80."
    )


def test_model_error_with_one_model_scored_makes_no_comparison(forecasts, monkeypatch):
    monkeypatch.setattr(
        reports,
        "model_error",
        lambda today, last_days=30: {"challenger": reports.ModelError(1, 6.55)},
    )
    answer = assistant.get_model_error(context())
    assert answer.splitlines()[-1] == (
        "Neither model can be called more accurate: only the challenger (model version 1) has scored "
        "forecasts over the last 30 days, with a mean absolute error of 6.55, and the champion has none to compare with."
    )


def test_the_agent_calls_a_tool_and_answers(forecasts):
    agent = assistant.build_agent("ollama:unused", "You answer questions.")
    model = TestModel(call_tools=["get_forecast"], custom_output_text="done")
    with agent.override(model=model):
        result = agent.run_sync("forecast for tomorrow", deps=TODAY)
    assert result.output == "done"
    tool_returns = []
    for message in result.all_messages():
        for part in message.parts:
            if part.part_kind == "tool-return":
                tool_returns.append(part.content)
    assert tool_returns and all(isinstance(item, str) for item in tool_returns)


def test_a_failed_agent_run_gives_an_empty_answer_the_error_and_an_error_trace(
    tmp_path, monkeypatch
):
    def fail(messages, info):
        raise RuntimeError("the model server did not answer")

    def failing_agent(model_name, instructions):
        return Agent(FunctionModel(fail))

    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    # Without an artifact location MLflow writes artifacts to ./mlruns in the working folder.
    experiment = mlflow.create_experiment(
        "failed-run", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    mlflow.set_experiment(experiment_id=experiment)
    mlflow.genai.register_prompt(
        name=config.PROMPT_NAME, template="Today is {{weekday}} {{today}}."
    )
    monkeypatch.setattr(model_registry, "versions", dict)
    monkeypatch.setattr(assistant, "build_agent", failing_agent)
    try:
        app = assistant.Assistant(model_name="test", prompt_version=1)
        reply = app.ask("forecast?", TODAY)
        state = mlflow.get_trace(reply.trace_id).info.state
    finally:
        # `ask` sets an active model, which later tests would otherwise log metrics against.
        mlflow.clear_active_model()
        mlflow.set_tracking_uri(before)
    assert reply.text == ""
    assert reply.error is not None
    assert "did not answer" in reply.error
    assert state == "ERROR"
