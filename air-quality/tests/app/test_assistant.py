from datetime import date

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from airq.app import assistant, reports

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
    monkeypatch.setattr(
        reports,
        "model_error",
        lambda today, last_days=30: {"champion": (1, 2.8), "challenger": (3, 1.6)},
    )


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
    assert (
        "Lowest: Sunday 2026-11-29 at 10.3. Highest: Tuesday 2026-12-01 at 14.1."
        in answer
    )


def test_get_forecast_of_one_day_names_no_extremes(forecasts):
    assert "Lowest" not in assistant.get_forecast(context(), ["tomorrow"])


def test_get_forecast_says_when_there_is_none(forecasts):
    assert "no forecast" in assistant.get_forecast(context(), ["in 6 days"])


def test_compare_names_the_higher_day_and_the_gap(forecasts):
    answer = assistant.compare_forecast(context(), "tomorrow", "in 3 days")
    assert "Tuesday 2026-12-01 is higher by 3.8" in answer


def test_get_observed_reads_only_days_that_have_ended(forecasts):
    assert "measured 20.97" not in assistant.get_observed(context(), ["tomorrow"])
    assert "measured 21.0" in assistant.get_observed(context(), ["yesterday"])


def test_model_error_names_the_more_accurate_model(forecasts):
    answer = assistant.get_model_error(context())
    assert "champion" in answer and "challenger" in answer
    assert "The challenger has been more accurate" in answer


def test_the_agent_calls_a_tool_and_answers(forecasts):
    agent = assistant.build_agent("ollama:unused", "You answer questions.")
    model = TestModel(call_tools=["get_forecast"], custom_output_text="done")
    with agent.override(model=model):
        result = agent.run_sync("forecast for tomorrow", deps=TODAY)
    assert result.output == "done"
    tool_returns = [
        part.content
        for message in result.all_messages()
        for part in message.parts
        if part.part_kind == "tool-return"
    ]
    assert tool_returns and all(isinstance(item, str) for item in tool_returns)
