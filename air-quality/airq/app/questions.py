"""The questions of the evaluation: the dataset in MLflow, and the expected values read from the tables.

`evaluation.py` describes a record. The expected value is read when scoring, by `expected`.
"""

import re
from datetime import date, timedelta
from typing import Any, NamedTuple

import mlflow
from mlflow.genai.datasets import EvaluationDataset

from airq.app import assistant, reports
from airq.core import config

KINDS = ("forecast", "compare", "observed", "model_error", "multi", "extreme")
# Words that classify a free-form question (see `classify`).
_WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_DAY_WORDS = re.compile(
    rf"\b(?:(?:next |last )?(?:{_WEEKDAYS})|today|tomorrow|yesterday|day after tomorrow"
    r"|in \d+ days?|\d+ days? ago|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_NEXT_DAYS = re.compile(
    rf"\bnext (\d+|{'|'.join(_NUMBER_WORDS)}) days\b", re.IGNORECASE
)
_MODEL_QUESTION = re.compile(
    r"\b(?:accurate|accuracy|far off|error|champion|challenger|model)\b", re.IGNORECASE
)
_EXTREME = re.compile(
    r"\b(?:worst|best|cleanest|dirtiest|highest|lowest|most polluted|least polluted)\b",
    re.IGNORECASE,
)
_LOWEST = re.compile(r"\b(?:cleanest|best|lowest|least polluted)\b", re.IGNORECASE)
_COMPARE = re.compile(
    r"\b(?:better or worse|cleaner|higher|lower|compare|than)\b", re.IGNORECASE
)
# The tool that answers each kind of question.
_TOOL_OF_KIND = {
    "observed": "get_observed",
    "extreme": "get_forecast",
    "compare": "compare_forecast",
    "multi": "get_forecast",
    "forecast": "get_forecast",
}


class _Question(NamedTuple):
    """One question of a date: its kind, its wording, its tool and the days it asks for."""

    kind: str
    text: str
    tool: str
    offsets: list[int]  # days from the question's date


class ExpectedValue(NamedTuple):
    """A value a correct answer holds, with the label that says what it is for."""

    label: str
    value: float


def _day(today: date, offset: int) -> date:
    return today + timedelta(days=offset)


def _weekday(today: date, offset: int) -> str:
    return f"{_day(today, offset):%A}"


def _first_phrasing(today: date) -> list[_Question]:
    """Returns the questions of the first phrasing, asked on one date."""
    return [
        _Question(
            "forecast", "What is the forecast for tomorrow?", "get_forecast", [1]
        ),
        _Question(
            "forecast",
            f"What is the PM2.5 forecast for {_weekday(today, 3)}?",
            "get_forecast",
            [3],
        ),
        _Question("observed", "What was PM2.5 yesterday?", "get_observed", [-1]),
        _Question(
            "compare",
            f"Will {_weekday(today, 1)} or {_weekday(today, 3)} have cleaner air?",
            "compare_forecast",
            [1, 3],
        ),
        _Question(
            "model_error",
            "Which model has been more accurate over the last 30 days?",
            "get_model_error",
            [],
        ),
        _Question(
            "multi",
            "Give me the forecast for tomorrow and the next two days.",
            "get_forecast",
            [1, 2, 3],
        ),
        _Question(
            "extreme",
            "Which of the next three days will have the worst air quality?",
            "get_forecast",
            [1, 2, 3],
        ),
    ]


def _second_phrasing(today: date) -> list[_Question]:
    """Returns the questions of the second phrasing, asked on one date."""
    return [
        _Question(
            "forecast", "How polluted will the air be in 2 days?", "get_forecast", [2]
        ),
        _Question(
            "forecast",
            f"Tell me the forecast for {_weekday(today, 4)}.",
            "get_forecast",
            [4],
        ),
        _Question("observed", "How bad was the air 3 days ago?", "get_observed", [-3]),
        _Question(
            "compare",
            f"Is {_weekday(today, 2)} going to be better or worse than {_weekday(today, 4)}?",
            "compare_forecast",
            [2, 4],
        ),
        _Question(
            "model_error",
            "How far off have the forecasts been over the last 30 days, for each model?",
            "get_model_error",
            [],
        ),
        _Question(
            "multi",
            f"What are the forecasts for {_weekday(today, 1)}, {_weekday(today, 2)} and {_weekday(today, 4)}?",
            "get_forecast",
            [1, 2, 4],
        ),
        _Question(
            "extreme",
            "Which day of the next four will be the cleanest?",
            "get_forecast",
            [1, 2, 3, 4],
        ),
    ]


def _questions_for(today: date, variant: int) -> list[_Question]:
    """Returns the questions asked on one date.

    A forecast made on `today` covers the days from `today` to five days ahead, because the
    newest measurement is yesterday's. Variant 0 and 1 phrase the same kinds differently.
    """
    if variant == 0:
        return _first_phrasing(today)
    return _second_phrasing(today)


def _record(
    question: str, today: date, kind: str, tool: str, days: list[date]
) -> dict[str, Any]:
    """Returns one dataset record: the question, its date and what a correct answer uses."""
    return {
        "inputs": {"question": question, "today": today.isoformat()},
        "expectations": {
            "kind": kind,
            "tool": tool,
            "days": [day.isoformat() for day in days],
            "order": "min" if _LOWEST.search(question) else "max",
        },
    }


def build_records(dates: list[date]) -> list[dict[str, Any]]:
    """Returns the dataset's records: every question of each kind on each date.

    Dates alternate between the two phrasings, so every kind appears in both.

    Args:
        dates: The dates the questions are asked on.

    Returns:
        One record for each question on each date.
    """
    records = []
    for index, today in enumerate(dates):
        for item in _questions_for(today, index % 2):
            days = [_day(today, offset) for offset in item.offsets]
            records.append(_record(item.text, today, item.kind, item.tool, days))
    return records


def _asks_about_models(question: str) -> bool:
    """Returns whether a question is about the models and names no day."""
    return bool(_MODEL_QUESTION.search(question)) and not _DAY_WORDS.search(question)


def _kind_of(question: str, days: list[date], today: date) -> str:
    """Returns the kind of a question that names days, from its words and how many days it names."""
    if all(day < today for day in days):
        return "observed"
    if _EXTREME.search(question) and len(days) > 1:
        return "extreme"
    if _COMPARE.search(question) and len(days) == 2:
        return "compare"
    return "multi" if len(days) > 1 else "forecast"


def classify(question: str, today: date) -> dict[str, Any]:
    """Returns the record for a free-form question, such as one a user rejected.

    The kind, the tool and the days are read from the words of the question, and the expected
    value is read from the tables when the record is scored, as for every other record. A question
    that names no day and is not about the models, or whose days the tables hold no value for,
    cannot be answered from the data. Its record has the kind `unanswerable`, and a correct answer
    declines.

    Args:
        question: The question as the user wrote it.
        today: The date the question was asked on.

    Returns:
        The dataset record.
    """
    if _asks_about_models(question):
        return _record(question, today, "model_error", "get_model_error", [])
    days = _days_in(question, today)
    if not days:
        return _record(question, today, "unanswerable", "", [])
    kind = _kind_of(question, days, today)
    found = _record(question, today, kind, _TOOL_OF_KIND[kind], days)
    if not expected(found["expectations"], today):
        return _record(question, today, "unanswerable", "", [])
    return found


def _number(word: str) -> int:
    """Returns a count written as digits or as a word from two to seven."""
    if word.isdigit():
        return int(word)
    return _NUMBER_WORDS[word]


def _days_in(question: str, today: date) -> list[date]:
    """Returns the days a question names, in order: weekdays, dates, `tomorrow`, `in 2 days`, `the next four days`."""
    ahead = _NEXT_DAYS.search(question)
    if ahead:
        count = _number(ahead.group(1))
        return [_day(today, offset) for offset in range(1, count + 1)]
    found = []
    for match in _DAY_WORDS.finditer(question):
        day = assistant.parse_day(match.group(0), today)
        if day is not None and day not in found:
            found.append(day)
    return found


def _question_dates(count: int) -> list[date]:
    """Returns `count` dates spread over the last 40 days that have forecasts, newest first."""
    latest = reports.latest_as_of() + timedelta(days=1)
    step = max(1, 40 // count)
    return [latest - timedelta(days=step * index) for index in range(count)]


def get_dataset() -> EvaluationDataset:
    """Loads the dataset, which has to exist: run `build` first.

    Returns:
        The evaluation dataset `config.DATASET_NAME`.

    Raises:
        mlflow.exceptions.MlflowException: When the dataset does not exist.
    """
    return mlflow.genai.datasets.get_dataset(name=config.DATASET_NAME)


def dataset_dates() -> list[date]:
    """Returns every distinct date the dataset holds, for inference to forecast.

    The list is empty before the dataset is built, as it is when the ML side promotes a model.

    Returns:
        The dates, oldest first.
    """
    try:
        frame = get_dataset().to_df()
    except Exception:  # noqa: BLE001  MLflow raises different errors for a missing dataset
        return []
    return sorted({date.fromisoformat(item["today"]) for item in frame["inputs"]})


def build(date_count: int = 8) -> EvaluationDataset:
    """Creates the dataset, or adds the records that are missing to the one that exists.

    Args:
        date_count: How many dates the questions are asked on.

    Returns:
        The dataset.
    """
    assistant.setup()
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    try:
        data = get_dataset()
    except Exception:  # noqa: BLE001  MLflow raises different errors for a missing dataset
        data = mlflow.genai.datasets.create_dataset(
            name=config.DATASET_NAME,
            experiment_id=experiment.experiment_id,
            tags={"purpose": "regression and gate for the airq assistant"},
        )
    data.merge_records(build_records(_question_dates(date_count)))
    return data


def _observed_values(days: list[date], today: date) -> list[ExpectedValue]:
    """Returns the measured value of each day that has one as of `today`."""
    values = []
    for day in days:
        value = reports.observed(day, today)
        if value is not None:
            values.append(ExpectedValue(day.isoformat(), value))
    return values


def _forecast_values(days: list[date], today: date) -> list[ExpectedValue]:
    """Returns the champion's forecast of each day that has one as of `today`."""
    values = []
    for day in days:
        forecast = reports.champion_forecast(day, today)
        if forecast:
            values.append(ExpectedValue(day.isoformat(), forecast.value))
    return values


def expected(expectations: dict[str, Any], today: date) -> list[ExpectedValue]:
    """Returns the values a correct answer holds, read from the tables as of `today`.

    For `extreme` the list holds only the one value asked for, the highest or the lowest.

    Args:
        expectations: The record's expectations: the kind, the days and the order.
        today: The date of the question.

    Returns:
        The values, each with its label: the day, or the role of a model.
    """
    kind = expectations["kind"]
    days = [date.fromisoformat(item) for item in expectations["days"]]
    if kind == "observed":
        return _observed_values(days, today)
    if kind == "model_error":
        return [
            ExpectedValue(role, scored.error)
            for role, scored in reports.model_error(today).items()
        ]
    found = _forecast_values(days, today)
    if kind == "extreme" and found:
        pick = min if expectations["order"] == "min" else max
        return [pick(found, key=lambda item: item.value)]
    return found
