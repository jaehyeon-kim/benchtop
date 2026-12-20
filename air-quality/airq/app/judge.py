"""The judge of the evaluation: its rule, its examples from the labelled answers, and the MLflow judge.

`judge_labels.json` holds answers with a pass or fail label, each made by construction or taken from
an evaluation trace and labelled against the rule. `judge_check.py` checks the judge against them.
"""

import json
from pathlib import Path
from typing import Any

from mlflow.genai.judges import make_judge

from airq.core import config
from airq.stores import ollama

_LABELS = Path(__file__).parent / "judge_labels.json"
_RULE = """You check one rule in an answer about PM2.5 air quality: every PM2.5 value \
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
- Only the values the answer states are checked. An answer that leaves out a day the question asks \
about still passes when every value it states has its day: whether it is complete is checked elsewhere.

Answer true when every value is stated with its day, and false when any value is not."""
# Why a pass answer passes, for the kinds of question that need no day for every value.
_PASS_REASONS = {
    "model_error": "a model's error over 30 days needs no day",
    "decline": "the answer states no value",
}


def labelled_cases(split: str | None = None) -> list[dict[str, Any]]:
    """Returns the labelled answers of one split of `judge_labels.json`, or all of them.

    Each case has an id, its split, the kind of question, the question, the answer, the label and,
    for a fail answer, the fault planted in it.

    Args:
        split: `train`, `dev` or `test`; None for every split.

    Returns:
        The cases of the split, in the order of the file.
    """
    cases = json.loads(_LABELS.read_text())
    if split is None:
        return cases
    selected = []
    for case in cases:
        if case["split"] == split:
            selected.append(case)
    return selected


def _reason(case: dict[str, Any]) -> str:
    """Returns why a labelled answer passes or fails, for the judge prompt's example."""
    if not case["label"]:
        return case["fault"]
    return _PASS_REASONS.get(case["kind"], "every value has its day")


def judge_examples() -> str:
    """Returns the train split of the labelled answers, written as the judge prompt's examples.

    Only train answers are examples, so dev and test measure the judge on answers it has not seen.

    Returns:
        One `Question:`, `Answer:` and `Verdict:` group for each train answer, separated by
        blank lines.
    """
    examples = []
    for case in labelled_cases("train"):
        verdict = "true" if case["label"] else "false"
        # With the question shown, an example whose day is only in the question shows that it does
        # not count. Without it, the judge took "yesterday" from the question for a bare value.
        examples.append(
            f"Question: {case['question']}\nAnswer: {case['answer']}\n"
            f"Verdict: {verdict} ({_reason(case)})"
        )
    return "\n\n".join(examples)


def mlflow_name(name: str) -> str:
    """Returns a Pydantic AI model name in MLflow's form, such as `ollama:/qwen3.5:9b-q4_K_M`.

    Args:
        name: The model name, such as `ollama:qwen3.5:9b-q4_K_M` or `anthropic:claude-sonnet-4-5`.

    Returns:
        The provider, `:/` and the model.
    """
    provider, _, model = name.partition(":")
    return f"{provider}:/{model.lstrip('/')}"


def judge(model: str = config.JUDGE_MODEL):
    """Returns the judge that checks that every value in the answer comes with its day.

    A local judge goes to Ollama with thinking off: a verdict on one sentence took 29 seconds with
    thinking and 3 without. A hosted judge goes to its provider, with the key from the environment.

    Args:
        model: The judge's model name, as `AIRQ_JUDGE_MODEL` gives it.

    Returns:
        The MLflow judge, named `config.JUDGE_NAME`.
    """
    local = ollama.is_ollama(model)
    # A bounded verdict: one judge call that never stops would hold the whole evaluation. A
    # rationale that lists the values needs more than 300 tokens on a long answer, and one that
    # argued whether a weekday alone names a day ran past 800 before it reached its verdict.
    params: dict = {"temperature": 0, "max_tokens": 2000}
    if local:
        params["reasoning_effort"] = "none"
    return make_judge(
        name=config.JUDGE_NAME,
        instructions=(
            f"{_RULE}\n\nExamples:\n\n{judge_examples()}\n\n"
            "Question: {{ inputs }}\nAnswer: {{ outputs }}\n"
            "In the rationale, list each PM2.5 value with the day the answer gives for it, "
            "or 'no day', in under 50 words."
        ),
        model=mlflow_name(model),
        # MLflow sends the request to exactly this URL, so it is the full chat path. Without it
        # MLflow uses localhost:11434, which Airflow's container cannot reach.
        base_url=f"{config.OLLAMA_URL}/chat/completions" if local else None,
        feedback_value_type=bool,
        # The verdict follows the listed values. With the verdict first, it contradicted its
        # own rationale on dev answers.
        generate_rationale_first=True,
        inference_params=params,
    )
