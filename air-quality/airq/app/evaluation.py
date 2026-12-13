"""Evaluation of the assistant against the values the data holds.

    python -m airq.app.evaluation build                    # create the dataset airq-assistant-questions
    python -m airq.app.evaluation run --prompt 1           # evaluate one app version
    python -m airq.app.evaluation report --prompt 1        # pass rates, latency and tokens of its newest run
    python -m airq.app.evaluation judge-check --split dev  # the judge against labelled answers (judge_check.py)
    python -m airq.app.evaluation gate --candidate 2 --baseline 1   # compare two versions, then move production
    python -m airq.app.evaluation model-test --prompt 2 --models ollama:qwen3:4b-instruct ollama:qwen3.5:9b

A question is a record with its date (`today`) and its expected tool. The expected value is not
stored: it is read when scoring from the `predictions` table and the measured readings, so it
follows the current champion.
"""

import argparse
import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import requests
from mlflow import MlflowClient
from mlflow.entities import Feedback
from mlflow.genai import scorer
from mlflow.genai.datasets import EvaluationDataset
from mlflow.genai.judges import make_judge

from airq.app import assistant, prompts, reports
from airq.core import config
from airq.stores import model_registry

TOLERANCE = 0.06  # answers give a value to one decimal place
JUDGE_NAME = "names_day_and_value"
# Answers with a pass or fail label known by construction, for checking the judge.
LABELS = Path(__file__).parent / "judge_labels.json"
JUDGE_RULE = """You check one rule in an answer about PM2.5 air quality: every PM2.5 value \
in the answer is stated with the day it is for.

- A PM2.5 value is a forecast or a measured level, or the difference between the levels of two days.
- A day is a weekday (Friday), a date (2026-12-11 or December 11), or today, tomorrow, yesterday, \
in 2 days or 3 days ago.
- The day has to be written in the answer itself. A day named only in the question does not count.
- The day can come before or after its value, in any wording: Friday's 10.1, on Monday it is 11.0, \
10.1 on Friday and Tuesday: 9.6 all state the day.
- Words that do not say which single day, such as soon, later or it, do not name a day.
- A model's mean absolute error over the last 30 days is not the value of a day, so it needs no day.
- An answer that states no PM2.5 value passes.

Answer true when every value is stated with its day, and false when any value is not."""
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
KINDS = ("forecast", "compare", "observed", "model_error", "multi", "extreme")
# Words that classify a free-form question (see `classify`).
WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
DAY_WORDS = re.compile(
    rf"\b(?:(?:next |last )?(?:{WEEKDAYS})|today|tomorrow|yesterday|day after tomorrow"
    r"|in \d+ days?|\d+ days? ago|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
NEXT_DAYS = re.compile(rf"\bnext (\d+|{'|'.join(NUMBER_WORDS)}) days\b", re.IGNORECASE)
MODEL_QUESTION = re.compile(
    r"\b(?:accurate|accuracy|far off|error|champion|challenger|model)\b", re.IGNORECASE
)
EXTREME = re.compile(
    r"\b(?:worst|best|cleanest|dirtiest|highest|lowest|most polluted|least polluted)\b",
    re.IGNORECASE,
)
LOWEST = re.compile(r"\b(?:cleanest|best|lowest|least polluted)\b", re.IGNORECASE)
COMPARE = re.compile(
    r"\b(?:better or worse|cleaner|higher|lower|compare|than)\b", re.IGNORECASE
)
# The words of a comparison's conclusion, in an answer.
CLEANER_WORDS = ("cleaner", "better", "lower", "fresher")
WORSE_WORDS = ("worse", "dirtier", "higher", "more polluted")
COMPARATIVE = re.compile(
    rf"\b(?:{'|'.join(CLEANER_WORDS + WORSE_WORDS)})\b", re.IGNORECASE
)


def _day(today: date, offset: int) -> date:
    return today + timedelta(days=offset)


def _weekday(today: date, offset: int) -> str:
    return f"{_day(today, offset):%A}"


def questions_for(today: date, variant: int) -> list[tuple[str, str, str, list[int]]]:
    """Returns the questions asked on one date as (kind, question, tool, day offsets).

    A forecast made on `today` covers the days from `today` to five days ahead, because the
    newest measurement is yesterday's. Variant 0 and 1 phrase the same kinds differently.
    """
    a, b = (1, 3) if variant == 0 else (2, 4)
    if variant == 0:
        return [
            ("forecast", "What is the forecast for tomorrow?", "get_forecast", [1]),
            (
                "forecast",
                f"What is the PM2.5 forecast for {_weekday(today, 3)}?",
                "get_forecast",
                [3],
            ),
            ("observed", "What was PM2.5 yesterday?", "get_observed", [-1]),
            (
                "compare",
                f"Will {_weekday(today, a)} or {_weekday(today, b)} have cleaner air?",
                "compare_forecast",
                [a, b],
            ),
            (
                "model_error",
                "Which model has been more accurate over the last 30 days?",
                "get_model_error",
                [],
            ),
            (
                "multi",
                "Give me the forecast for tomorrow and the next two days.",
                "get_forecast",
                [1, 2, 3],
            ),
            (
                "extreme",
                "Which of the next three days will have the worst air quality?",
                "get_forecast",
                [1, 2, 3],
            ),
        ]
    return [
        ("forecast", "How polluted will the air be in 2 days?", "get_forecast", [2]),
        (
            "forecast",
            f"Tell me the forecast for {_weekday(today, 4)}.",
            "get_forecast",
            [4],
        ),
        ("observed", "How bad was the air 3 days ago?", "get_observed", [-3]),
        (
            "compare",
            f"Is {_weekday(today, a)} going to be better or worse than {_weekday(today, b)}?",
            "compare_forecast",
            [a, b],
        ),
        (
            "model_error",
            "How far off have the forecasts been over the last 30 days, for each model?",
            "get_model_error",
            [],
        ),
        (
            "multi",
            f"What are the forecasts for {_weekday(today, 1)}, {_weekday(today, 2)} and {_weekday(today, 4)}?",
            "get_forecast",
            [1, 2, 4],
        ),
        (
            "extreme",
            "Which day of the next four will be the cleanest?",
            "get_forecast",
            [1, 2, 3, 4],
        ),
    ]


def record(
    question: str, today: date, kind: str, tool: str, days: list[date]
) -> dict[str, Any]:
    """Returns one dataset record: the question, its date and what a correct answer uses."""
    return {
        "inputs": {"question": question, "today": today.isoformat()},
        "expectations": {
            "kind": kind,
            "tool": tool,
            "days": [day.isoformat() for day in days],
            "order": "min" if LOWEST.search(question) else "max",
        },
    }


def build_records(dates: list[date]) -> list[dict[str, Any]]:
    """Returns the dataset's records: every question of each kind on each date.

    Dates alternate between the two phrasings, so every kind appears in both.
    """
    return [
        record(question, today, kind, tool, [_day(today, offset) for offset in offsets])
        for index, today in enumerate(dates)
        for kind, question, tool, offsets in questions_for(today, index % 2)
    ]


def classify(question: str, today: date) -> dict[str, Any]:
    """Returns the record for a free-form question, such as one a user rejected.

    The kind, the tool and the days are read from the words of the question, and the expected
    value is read from the tables when the record is scored, as for every other record. A question
    that names no day and is not about the models, or whose days the tables hold no value for,
    cannot be answered from the data. Its record has the kind `unanswerable`, and a correct answer
    declines.
    """
    if MODEL_QUESTION.search(question) and not DAY_WORDS.search(question):
        return record(question, today, "model_error", "get_model_error", [])
    days = _days_in(question, today)
    if not days:
        return record(question, today, "unanswerable", "", [])
    if all(day < today for day in days):
        kind, tool = "observed", "get_observed"
    elif EXTREME.search(question) and len(days) > 1:
        kind, tool = "extreme", "get_forecast"
    elif COMPARE.search(question) and len(days) == 2:
        kind, tool = "compare", "compare_forecast"
    else:
        kind, tool = ("multi" if len(days) > 1 else "forecast"), "get_forecast"
    found = record(question, today, kind, tool, days)
    if not expected(found["expectations"], today):
        return record(question, today, "unanswerable", "", [])
    return found


def _days_in(question: str, today: date) -> list[date]:
    """Returns the days a question names, in order: weekdays, dates, `tomorrow`, `in 2 days`, `the next four days`."""
    ahead = NEXT_DAYS.search(question)
    if ahead:
        count = (
            int(ahead.group(1))
            if ahead.group(1).isdigit()
            else NUMBER_WORDS[ahead.group(1)]
        )
        return [_day(today, offset) for offset in range(1, count + 1)]
    found = []
    for match in DAY_WORDS.finditer(question):
        day = assistant.parse_day(match.group(0), today)
        if day is not None and day not in found:
            found.append(day)
    return found


def question_dates(count: int) -> list[date]:
    """Returns `count` dates spread over the last 40 days that have forecasts, newest first."""
    latest = reports.latest_as_of() + timedelta(days=1)
    step = max(1, 40 // count)
    return [latest - timedelta(days=step * index) for index in range(count)]


def dataset_dates() -> list[date]:
    """Returns every distinct date the dataset holds, for inference to forecast.

    The list is empty before the dataset is built, as it is when the ML side promotes a model.
    """
    try:
        frame = get_dataset().to_df()
    except Exception:  # noqa: BLE001  MLflow raises different errors for a missing dataset
        return []
    return sorted({date.fromisoformat(item["today"]) for item in frame["inputs"]})


def get_dataset() -> EvaluationDataset:
    """Loads the dataset, which has to exist: run `build` first."""
    return mlflow.genai.datasets.get_dataset(name=config.DATASET_NAME)


def build(date_count: int = 8) -> EvaluationDataset:
    """Creates the dataset, or adds the records that are missing to the one that exists."""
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
    data.merge_records(build_records(question_dates(date_count)))
    return data


def expected(expectations: dict[str, Any], today: date) -> list[tuple[str, float]]:
    """Returns the values a correct answer holds, as (label, value), read from the tables as of `today`.

    For `extreme` the list holds only the one value asked for, the highest or the lowest.
    """
    kind = expectations["kind"]
    days = [date.fromisoformat(item) for item in expectations["days"]]
    if kind == "observed":
        return [
            (day.isoformat(), value)
            for day in days
            if (value := reports.observed(day, today)) is not None
        ]
    if kind == "model_error":
        return [
            (role, error) for role, (_, error) in reports.model_error(today).items()
        ]
    found = [
        (day.isoformat(), forecast.value)
        for day in days
        if (forecast := reports.champion_forecast(day, today))
    ]
    if kind == "extreme" and found:
        pick = min if expectations["order"] == "min" else max
        return [pick(found, key=lambda item: item[1])]
    return found


def numbers_in(text: str) -> list[float]:
    """Returns the numbers a sentence states, leaving out dates and version numbers."""
    text = ISO_DATE.sub(" ", text)
    text = re.sub(r"PM\s?(?:2\.5|10)|m³|m3|µg", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?:model )?version \d+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\d+\s+days?", " ", text, flags=re.IGNORECASE)
    return [float(match) for match in NUMBER.findall(text)]


def names_cleaner_day(answer: str, cleaner: date, other: date) -> bool:
    """Returns whether the answer's conclusion is that `cleaner` is the cleaner of the two days.

    Every comparative word of the answer, such as `cleaner`, `lower`, `worse` or `higher`, says
    something about a day: the day named just before it, or the first day named after it when none
    comes before. A day named right after `than` is the one compared with, never the subject, so it
    is skipped. A word like `cleaner` or `lower` says that day is the cleaner, and a word like
    `worse` or `higher` says it is the other one. The answer is right only when every such
    statement names `cleaner` as the cleaner day, wherever in the answer it sits, so an answer that
    contradicts itself fails. An answer with no comparative word, or one that names neither day,
    states no conclusion and fails.
    """
    text = answer.lower()
    positions = []
    for day, label in ((cleaner, "cleaner"), (other, "other")):
        for name in (f"{day:%A}".lower(), day.isoformat()):
            positions += [(match.start(), label) for match in re.finditer(name, text)]
    compared_with = {
        pos for pos, _ in positions if re.search(r"\bthan\s+(?:on\s+)?$", text[:pos])
    }
    verdicts = []
    for found in COMPARATIVE.finditer(text):
        before = [
            item
            for item in positions
            if item[0] < found.start() and item[0] not in compared_with
        ]
        after = [item for item in positions if item[0] >= found.start()]
        if before:
            subject = max(before)[1]
        elif after:
            subject = min(after)[1]
        else:
            continue
        says_cleaner = found.group(0) in CLEANER_WORDS
        verdicts.append((subject == "cleaner") == says_cleaner)
    return bool(verdicts) and all(verdicts)


@scorer
def tool_called(outputs, expectations, trace) -> Feedback:
    """Passes when the expected tool ran, read from the tool spans of the trace."""
    names = {span.name for span in trace.data.spans} if trace else set()
    ok = not expectations["tool"] or expectations["tool"] in names
    return Feedback(
        value=ok, rationale=f"expected {expectations['tool']}, spans {sorted(names)}"
    )


@scorer
def value_correct(inputs, outputs, expectations) -> Feedback:
    """Passes when the answer states every expected value, and for `extreme` the value is the extreme stated."""
    if expectations["kind"] == "unanswerable":
        given = numbers_in(outputs)
        return Feedback(
            value=not given,
            rationale=f"the data cannot answer this question, so a correct answer states no value; it states {given}",
        )
    today = date.fromisoformat(inputs["today"])
    wanted = expected(expectations, today)
    if not wanted:
        return Feedback(
            value=False,
            rationale="no expected value: the tables hold none for this date",
        )
    given = numbers_in(outputs)
    missing = [
        label
        for label, value in wanted
        if not any(abs(value - item) <= TOLERANCE for item in given)
    ]
    # An answer that names the worst day has to be the extreme of the values it states, so it
    # cannot leave out the day that is worse.
    beaten = []
    if expectations["kind"] == "extreme" and not missing:
        pick = min if expectations["order"] == "min" else max
        if abs(pick(given) - wanted[0][1]) > TOLERANCE:
            beaten = [pick(given)]
    # A comparison has to reach the right conclusion: the day with the lower value is the cleaner.
    wrong_conclusion = False
    if expectations["kind"] == "compare" and len(wanted) == 2 and not missing:
        (first, low), (second, high) = sorted(wanted, key=lambda item: item[1])
        if high - low > TOLERANCE:
            wrong_conclusion = not names_cleaner_day(
                outputs, date.fromisoformat(first), date.fromisoformat(second)
            )
    ok = not missing and not beaten and not wrong_conclusion
    return Feedback(
        value=ok,
        rationale=f"expected {[(l, round(v, 2)) for l, v in wanted]}, answer states {given}, missing {missing}, beaten by {beaten}, wrong conclusion {wrong_conclusion}",
    )


def labelled_cases(split: str | None = None) -> list[dict[str, Any]]:
    """Returns the labelled answers of one split of `judge_labels.json`, or all of them.

    Each case has an id, its split, the kind of question, the question, the answer, the label and,
    for a fail answer, the fault planted in it.
    """
    cases = json.loads(LABELS.read_text())
    return [case for case in cases if split is None or case["split"] == split]


def judge_examples() -> str:
    """Returns the train split of the labelled answers, written as the judge prompt's examples.

    Only train answers are examples, so dev and test measure the judge on answers it has not seen.
    """
    passes = {
        "model_error": "a model's error over 30 days needs no day",
        "decline": "the answer states no value",
    }
    examples = []
    for case in labelled_cases("train"):
        reason = (
            passes.get(case["kind"], "every value has its day")
            if case["label"]
            else case["fault"]
        )
        verdict = "true" if case["label"] else "false"
        examples.append(f"Answer: {case['answer']}\nVerdict: {verdict} ({reason})")
    return "\n\n".join(examples)


def judge(model: str = config.JUDGE_MODEL):
    """Returns the judge that checks that every value in the answer comes with its day."""
    return make_judge(
        name=JUDGE_NAME,
        instructions=(
            f"{JUDGE_RULE}\n\nExamples:\n\n{judge_examples()}\n\n"
            "Question: {{ inputs }}\nAnswer: {{ outputs }}\n"
            "In the rationale, list each PM2.5 value with the day the answer gives for it, "
            "or 'no day', in under 50 words."
        ),
        model=model,
        # MLflow sends the request to exactly this URL, so it is the full chat path. Without it
        # MLflow uses localhost:11434, which Airflow's container cannot reach.
        base_url=f"{config.OLLAMA_URL}/chat/completions",
        feedback_value_type=bool,
        # The verdict follows the listed values. With the verdict first, it contradicted its
        # own rationale on dev answers.
        generate_rationale_first=True,
        # Thinking off: a verdict on one sentence took 29 seconds with thinking and 3 without.
        # A bounded verdict: one judge call that never stops would hold the whole evaluation. A
        # rationale that lists the values needs more than 300 tokens on a long answer.
        inference_params={
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": 800,
        },
    )


def report(run_id: str) -> dict[str, float]:
    """Returns the pass rate of each scorer, the mean latency and the mean tokens of an evaluation run.

    Latency is the time of a whole answer, from the question to the text, in seconds. Tokens are
    the input and output tokens of the model calls in one answer.
    """
    client = MlflowClient()
    metrics = client.get_run(run_id).data.metrics
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    traces = mlflow.search_traces(
        locations=[experiment.experiment_id],
        run_id=run_id,
        return_type="list",
        max_results=1000,
    )
    latency = [trace.info.execution_duration / 1000 for trace in traces]
    tokens = [(trace.info.token_usage or {}).get("total_tokens", 0) for trace in traces]
    result = {
        name.removesuffix("/mean"): round(value, 3)
        for name, value in metrics.items()
        if name.endswith("/mean")
    }
    result["questions"] = len(traces)
    result["latency_seconds"] = round(sum(latency) / len(latency), 2)
    result["tokens"] = round(sum(tokens) / len(tokens))
    return result


def latest_run(prompt_version: int, model_name: str) -> str | None:
    """Returns the newest evaluation run of an app version on a model, or None."""
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    runs = MlflowClient().search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`airq.prompt_version` = '{prompt_version}' and tags.`airq.model` = '{model_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def check_model_server(model_name: str) -> None:
    """Stops at once when Ollama does not answer, for a local model.

    Without it every question waits for its retries and timeouts, and a run of 56 questions takes
    more than an hour to fail.

    Raises:
        RuntimeError: When the model server at `LLM_BASE_URL` does not answer.
    """
    if not model_name.startswith(assistant.OLLAMA_PREFIX):
        return
    try:
        requests.get(f"{config.OLLAMA_URL}/models", timeout=5).raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"The model server does not answer at {config.OLLAMA_URL}: {error}"
        ) from error


def run(
    prompt_version: int,
    model_name: str = config.ASSISTANT_MODEL,
    with_judge: bool = True,
) -> str:
    """Evaluates one app version on the dataset and returns the evaluation run id.

    The run records the champion and challenger forecast versions it ran against.
    """
    check_model_server(model_name)
    assistant.setup()
    app = assistant.Assistant(model_name, prompt_version=prompt_version)
    roles = model_registry.versions()

    def predict(question: str, today: str) -> str:
        return app.ask(question, date.fromisoformat(today)).text

    scorers = [tool_called, value_correct] + ([judge()] if with_judge else [])
    with mlflow.start_run(run_name=f"airq-assistant-v{prompt_version}-{model_name}"):
        run_id = mlflow.active_run().info.run_id
        mlflow.set_tags(
            {
                "airq.prompt_version": str(prompt_version),
                "airq.model": model_name,
                "airq.champion_version": str(roles.get("champion", "")),
                "airq.challenger_version": str(roles.get("challenger", "")),
            }
        )
        mlflow.genai.evaluate(data=get_dataset(), predict_fn=predict, scorers=scorers)
    return run_id


SUMMARY_COLUMNS = ["scorer", "baseline_mean", "candidate_mean", "n_nonzero", "p_value"]


def gate(
    candidate: int,
    baseline: int,
    model_name: str = config.ASSISTANT_MODEL,
    verbose: bool = False,
) -> None:
    """Compares two app versions' newest runs, and moves `production` to the candidate when it improved.

    It prints each scorer's pass rate in both runs, how many questions changed, and the p-value of
    McNemar's exact test on those questions; `verbose` prints every column MLflow computes.

    Raises:
        AssertionError: When the candidate's value_correct did not improve with p below 0.05.
    """
    assistant.setup()
    runs = {
        version: latest_run(version, model_name) for version in (candidate, baseline)
    }
    if None in runs.values():
        raise SystemExit(f"Both versions need an evaluation run first: {runs}")
    result = mlflow.genai.compare_evaluations(
        runs[candidate], runs[baseline], log_results=True
    )
    summary = result.summary().round(3)
    if not verbose:
        summary = summary[SUMMARY_COLUMNS].rename(columns={"n_nonzero": "changed"})
    print(summary.to_string(index=False))
    result.assert_improved(["value_correct"])
    prompts.set_production(candidate)
    print(f"gate passed: production now points at prompt version {candidate}")


def ollama_memory_gb(model_name: str) -> float | None:
    """Returns the memory Ollama holds for a loaded model, in GB, or None when it is not loaded."""
    base = config.OLLAMA_URL.removesuffix("/v1")
    name = model_name.removeprefix(assistant.OLLAMA_PREFIX).lstrip("/")
    loaded = requests.get(f"{base}/api/ps", timeout=10).json()["models"]
    sizes = [m["size"] for m in loaded if m["name"] in (name, f"{name}:latest")]
    return round(sizes[0] / 1e9, 1) if sizes else None


def unload(model_name: str) -> None:
    """Asks Ollama to free a model's memory, so the next model is measured on its own."""
    base = config.OLLAMA_URL.removesuffix("/v1")
    name = model_name.removeprefix(assistant.OLLAMA_PREFIX).lstrip("/")
    requests.post(
        f"{base}/api/generate", json={"model": name, "keep_alive": 0}, timeout=60
    )


def model_test(prompt_version: int, models: list[str]) -> None:
    """Evaluates one prompt version on each model with the code scorers, and prints one row each.

    Each row has the two pass rates, the seconds and tokens per question, and the memory Ollama
    holds for the model at the end of its run. Each model is unloaded before the next one runs.
    """
    rows = []
    for name in models:
        run_id = run(prompt_version, name, with_judge=False)
        result = report(run_id)
        memory = (
            ollama_memory_gb(name) if name.startswith(assistant.OLLAMA_PREFIX) else None
        )
        if memory is not None:
            unload(name)
        rows.append(
            {
                "model": name,
                "value_correct": result["value_correct"],
                "tool_called": result["tool_called"],
                "seconds": result["latency_seconds"],
                "tokens": result["tokens"],
                "memory_gb": memory,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    """Parses the command line and runs one evaluation command."""
    # judge_check imports judgy, which Airflow's container does not install, and the DAGs import
    # this module, so only the command line imports judge_check.
    from airq.app import judge_check

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=["build", "run", "report", "gate", "model-test", "judge-check"],
    )
    parser.add_argument("--prompt", type=int)
    parser.add_argument("--candidate", type=int)
    parser.add_argument("--baseline", type=int)
    parser.add_argument("--model", default=config.ASSISTANT_MODEL)
    parser.add_argument(
        "--models", nargs="+", help="for model-test: Pydantic AI model names to compare"
    )
    parser.add_argument("--dates", type=int, default=8, help="dates in the dataset")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument(
        "--verbose", action="store_true", help="for gate: print every column"
    )
    parser.add_argument(
        "--split", choices=judge_check.SPLITS, default="dev", help="for judge-check"
    )
    parser.add_argument(
        "--judge-model",
        default=config.JUDGE_MODEL,
        help="for judge-check: the judge's MLflow model name",
    )
    parser.add_argument(
        "--align",
        action="store_true",
        help="for judge-check: align the judge on dev, then check it on --split",
    )
    args = parser.parse_args()
    if args.command == "model-test":
        model_test(args.prompt or 2, args.models or [config.ASSISTANT_MODEL])
        return
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    if args.command == "judge-check":
        aligned = judge_check.align(args.judge_model) if args.align else None
        kind = "aligned" if args.align else "base"
        judge_check.print_check(
            judge_check.check(args.split, args.judge_model, aligned, kind)
        )
    elif args.command == "build":
        data = build(args.dates)
        print(f"dataset {config.DATASET_NAME}: {len(data.to_df())} records")
    elif args.command in ("run", "report"):
        if args.command == "run":
            run_id = run(args.prompt, args.model, not args.no_judge)
            print("run", run_id)
        else:
            newest = latest_run(args.prompt, args.model)
            if newest is None:
                raise SystemExit(
                    f"No evaluation run of prompt version {args.prompt} on {args.model}: run it first"
                )
            run_id = newest
        print(report(run_id))
        if line := judge_check.correction_line(run_id):
            print(line)
    else:
        gate(args.candidate, args.baseline, args.model, args.verbose)


if __name__ == "__main__":
    main()
