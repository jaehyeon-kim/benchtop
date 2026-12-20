from datetime import date

import pytest
import requests

from airq.app import questions, reports, scorers
from airq.stores import ollama

TODAY = date(2026, 11, 28)


@pytest.fixture
def tables(monkeypatch):
    values = {
        date(2026, 11, 29): 10.3,
        date(2026, 11, 30): 11.6,
        date(2026, 12, 1): 14.1,
    }

    def champion_forecast(day, today):
        if day not in values:
            return None
        return reports.Forecast(day, values[day], today, 2, 1)

    def model_error(today, last_days=30):
        return {"champion": reports.ModelError(1, 2.8)}

    monkeypatch.setattr(reports, "champion_forecast", champion_forecast)
    monkeypatch.setattr(reports, "observed", lambda day, today: 20.97)
    monkeypatch.setattr(reports, "model_error", model_error)


def check(kind, days, answer, order="max"):
    expectations = {"kind": kind, "tool": "get_forecast", "days": days, "order": order}
    inputs = {"question": "q", "today": TODAY.isoformat()}
    return scorers.value_correct(
        inputs=inputs, outputs=answer, expectations=expectations
    )


def test_numbers_leave_out_dates_units_and_versions():
    text = "Sunday 2026-11-29 PM2.5 is 10.3 µg/m³ (model version 1, 2 days ahead)."
    assert scorers.numbers_in(text) == [10.3]
    # A date with a month name is not a value either, or 2026 would be the worst day's level.
    assert scorers.numbers_in("Sunday, November 29, 2026, will be 10.3.") == [10.3]


def test_every_written_date_is_a_day_the_question_covers():
    days = [date(2026, 11, 29), date(2026, 11, 30)]
    assert (
        scorers.wrong_dates(
            "Sunday 2026-11-29: 10.3. Monday, November 30, 2026: 11.6.", days
        )
        == []
    )
    # The error analysis found "Yesterday, June 2026" for a day in December.
    assert scorers.wrong_dates("Yesterday, June 2026, it was 8.2.", days) == [
        "June 2026"
    ]
    assert scorers.wrong_dates("Tuesday 2026-11-29 is 10.3.", days) == [
        "Tuesday 2026-11-29"
    ]
    assert scorers.wrong_dates("On 2026-12-01 it is 14.1.", days) == ["2026-12-01"]


def test_dates_right_passes_a_question_that_covers_no_day():
    expectations = {
        "kind": "model_error",
        "tool": "get_model_error",
        "days": [],
        "order": "max",
    }
    assert scorers.dates_right(
        outputs="Over the last 30 days ...", expectations=expectations
    ).value


def test_a_forecast_answer_with_the_value_passes(tables):
    assert check("forecast", ["2026-11-29"], "Sunday 2026-11-29 will be 10.3.").value


def test_an_answer_that_misses_a_day_fails(tables):
    feedback = check("multi", ["2026-11-29", "2026-11-30"], "Tomorrow will be 10.3.")
    assert not feedback.value
    assert "2026-11-30" in feedback.rationale


def test_the_worst_day_must_be_the_highest_value_stated(tables):
    days = ["2026-11-29", "2026-11-30", "2026-12-01"]
    assert check("extreme", days, "Tuesday is worst at 14.1.").value
    assert not check("extreme", days, "Monday is worst at 11.6.").value


def test_the_cleanest_day_is_the_lowest(tables):
    days = ["2026-11-29", "2026-11-30"]
    assert check("extreme", days, "Sunday is cleanest at 10.3.", order="min").value


def test_a_date_with_no_forecast_is_a_failure_not_a_pass(tables):
    assert not check("forecast", ["2026-12-20"], "It will be 10.3.").value


def test_a_run_stops_at_once_when_the_model_server_does_not_answer(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", refuse)
    with pytest.raises(RuntimeError, match="does not answer"):
        ollama.check_server("ollama:qwen3:4b-instruct")


def test_a_hosted_model_needs_no_local_server_check(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("called"))
    ollama.check_server("anthropic:claude-sonnet-4-5")


@pytest.mark.parametrize(
    "question, kind, tool, days",
    [
        ("What will PM2.5 be tomorrow?", "forecast", "get_forecast", ["2026-11-29"]),
        (
            "Forecast for Sunday and Monday please",
            "multi",
            "get_forecast",
            ["2026-11-29", "2026-11-30"],
        ),
        (
            "Is Sunday better or worse than Tuesday?",
            "compare",
            "compare_forecast",
            ["2026-11-29", "2026-12-01"],
        ),
        (
            "Which of the next three days is the worst?",
            "extreme",
            "get_forecast",
            ["2026-11-29", "2026-11-30", "2026-12-01"],
        ),
        ("What was PM2.5 yesterday?", "observed", "get_observed", ["2026-11-27"]),
        ("Which model is more accurate?", "model_error", "get_model_error", []),
    ],
)
def test_a_free_form_question_gets_its_kind_tool_and_days_from_its_words(
    tables, question, kind, tool, days
):
    found = questions.classify(question, TODAY)["expectations"]
    assert (found["kind"], found["tool"], found["days"]) == (kind, tool, days)


def test_a_question_with_no_day_is_unanswerable_and_a_decline_passes(tables):
    found = questions.classify("Will it be nice outside?", TODAY)
    assert found["expectations"]["kind"] == "unanswerable"
    inputs = found["inputs"]
    decline = scorers.value_correct(
        inputs=inputs,
        outputs="I cannot tell from the data.",
        expectations=found["expectations"],
    )
    assert decline.value
    value = scorers.value_correct(
        inputs=inputs,
        outputs="It will be 10.3.",
        expectations=found["expectations"],
    )
    assert not value.value


def test_a_day_the_tables_hold_no_value_for_is_unanswerable(tables):
    found = questions.classify("What is the forecast for 2026-12-20?", TODAY)
    assert found["expectations"]["kind"] == "unanswerable"


def test_a_classified_record_can_pass(tables):
    found = questions.classify("What will PM2.5 be tomorrow?", TODAY)
    result = scorers.value_correct(
        inputs=found["inputs"],
        outputs="Tomorrow, Sunday 2026-11-29, it will be 10.3.",
        expectations=found["expectations"],
    )
    assert result.value


def test_dataset_questions_cover_every_kind():
    records = questions.build_records([date(2026, 11, 28), date(2026, 11, 27)])
    kinds = {record["expectations"]["kind"] for record in records}
    assert kinds == set(questions.KINDS)
    assert len(records) == 14


def compare(answer):
    return check("compare", ["2026-11-29", "2026-11-30"], answer)


def test_a_comparison_passes_when_it_names_the_cleaner_day(tables):
    assert compare("Sunday will have cleaner air than Monday: 10.3 against 11.6.").value
    assert compare("Monday will have worse air than Sunday: 11.6 against 10.3.").value
    assert compare(
        "The air is cleaner on Sunday than on Monday, 10.3 against 11.6."
    ).value


def test_a_comparison_fails_when_it_names_the_wrong_day(tables):
    wrong = compare(
        "Monday will have cleaner air than Sunday, as its level of 11.6 is higher than 10.3."
    )
    assert not wrong.value
    assert "wrong conclusion True" in wrong.rationale
    assert not compare(
        "Sunday will have worse air than Monday: 10.3 against 11.6."
    ).value


def test_the_conclusion_is_found_wherever_it_sits_in_the_answer(tables):
    assert not compare(
        "Monday's 11.6 is higher than Sunday's 10.3, so Monday has cleaner air."
    ).value
    assert compare(
        "Monday's 11.6 is higher than Sunday's 10.3, so Sunday has cleaner air."
    ).value


def test_a_day_named_after_compared_to_is_not_the_subject(tables):
    # The answer of the error analysis that the scorer failed: Monday follows `compared to`.
    assert compare(
        "Sunday will be better than Monday because it has a lower PM2.5 level of 10.3 compared"
        " to Monday's 11.6, which means cleaner air on Sunday."
    ).value


def test_a_day_named_after_than_is_not_the_subject(tables):
    assert compare(
        "Sunday will have cleaner air than Monday, as its level of 10.3 is lower than Monday's 11.6."
    ).value
    assert compare(
        "The air is lower on Sunday than on Monday, 10.3 against 11.6."
    ).value
    # The date after the weekday names the same day, so it is not the subject of `lower` either.
    assert compare(
        "Sunday 2026-11-29 will have cleaner air than Monday 2026-11-30 because its level (10.3)"
        " is lower than Monday's (11.6)."
    ).value


def test_a_comparison_with_the_values_and_no_conclusion_fails(tables):
    assert not compare("Sunday is 10.3 and Monday is 11.6.").value


def test_a_comparison_without_both_values_fails(tables):
    assert not compare("Sunday will have cleaner air than Monday.").value


class Span:
    def __init__(self, name):
        self.name = name


class Trace:
    def __init__(self, *names):
        self.data = type("Data", (), {"spans": [Span(name) for name in names]})()


def test_tool_called_passes_when_the_expected_tool_ran_and_fails_when_it_did_not():
    expectations = {"tool": "get_forecast"}
    ran = scorers.tool_called(
        outputs="x", expectations=expectations, trace=Trace("Agent.run", "get_forecast")
    )
    skipped = scorers.tool_called(
        outputs="x", expectations=expectations, trace=Trace("Agent.run")
    )
    assert ran.value
    assert not skipped.value
