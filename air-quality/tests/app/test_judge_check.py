import json
import re
from difflib import SequenceMatcher
from types import SimpleNamespace

import mlflow
import pandas as pd
import pytest

from airq.app import judge, judge_check
from airq.core import config

WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def verdict(label, given, case_id="c"):
    return judge_check.Verdict(case_id, "test", "forecast", "q", "a", label, given, "")


def _names_a_weekday(answer):
    return any(day in answer for day in WEEKDAYS)


def test_each_split_is_balanced_and_sized_as_the_guide_sets():
    cases = judge.labelled_cases()
    sizes = {}
    for split in config.SPLITS:
        labels = [case["label"] for case in judge.labelled_cases(split)]
        assert labels.count(True) == labels.count(False), split
        sizes[split] = len(labels) / len(cases)
    assert 0.10 <= sizes["train"] <= 0.20
    assert 0.40 <= sizes["dev"] <= 0.45
    assert 0.40 <= sizes["test"] <= 0.45
    held_out = [*judge.labelled_cases("dev"), *judge.labelled_cases("test")]
    assert sum(c["label"] for c in held_out) >= 30
    assert sum(not c["label"] for c in held_out) >= 30


def test_a_fail_answer_stays_in_the_split_of_the_pass_answer_it_was_built_from():
    cases = judge.labelled_cases()
    split_of_pass = {}
    for case in cases:
        if case["label"]:
            split_of_pass[case["id"].removesuffix("-pass")] = case["split"]
    for case in cases:
        if not case["label"]:
            assert case["fault"], case["id"]
            assert split_of_pass[case["id"].rsplit("-fail-", 1)[0]] == case["split"]


def test_the_judge_prompt_takes_its_examples_from_train_only():
    examples = judge.judge_examples()
    cases = judge.labelled_cases()
    assert len({case["answer"] for case in cases}) == len(cases)
    for case in cases:
        assert (f"Answer: {case['answer']}\n" in examples) is (case["split"] == "train")


NAMES = (
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|January|February"
    r"|March|April|May|June|July|August|September|October|November|December)\b"
)


def shape(answer):
    """The answer with dates, day and month names, and numbers replaced by placeholders."""
    answer = re.sub(r"\d{4}-\d{2}-\d{2}", "<DATE>", answer)
    answer = re.sub(NAMES, "<DAY>", answer)
    return re.sub(r"\d+(\.\d+)?", "<N>", answer)


def test_no_test_answer_is_a_near_copy_of_a_train_or_dev_answer():
    """A test answer whose shape is 0.85 or more like a seen answer measures the tuned prompt on seen shapes."""
    seen = []
    for split in ("train", "dev"):
        for case in judge.labelled_cases(split):
            seen.append(shape(case["answer"]))
    for case in judge.labelled_cases("test"):
        test_shape = shape(case["answer"])
        closest = max(SequenceMatcher(None, test_shape, s).ratio() for s in seen)
        assert closest < 0.85, case["id"]


RUNS = [
    json.loads(line)
    for line in (config.PROJECT_ROOT / "tests" / "judge_runs.jsonl")
    .read_text()
    .splitlines()
]


def kept_run(run_id):
    """The one kept judge check whose run id starts with run_id."""
    found = []
    for run in RUNS:
        if run["run"].startswith(run_id):
            found.append(run)
    (only,) = found
    return only


def kept_base_run_on_newest_test_answers():
    """The kept check of the newest prompt version of the base judge on the newest test answers."""
    found = []
    for run in RUNS:
        if run["test_answers"] == "traces" and run["judge"] == "base":
            found.append(run)
    newest = max(run["prompt"] for run in found)
    (only,) = [run for run in found if run["prompt"] == newest]
    return only


def table_rows(text):
    """Each row of a markdown table with a Run column, as a dict by header."""
    rows, header = [], None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if header is None:
            header = cells
        elif not set(line) <= set("|-") and "Run" in header:
            rows.append(dict(zip(header, cells)))
    return rows


def check_docs_table(doc):
    """Each row of the table in docs/judge.md matches its kept run."""
    columns = {
        "TPR": "tpr",
        "Dev TPR": "tpr",
        "TNR": "tnr",
        "Dev TNR": "tnr",
        "Seconds a verdict": "seconds",
        "Memory (GB)": "memory_gb",
    }
    rows = table_rows(doc)
    assert len(rows) == 17
    for row in rows:
        run = kept_run(row["Run"])
        for header, field in columns.items():
            if header in row:
                assert float(row[header]) == run[field], (row["Run"], header)


def check_readme(readme, judge_test):
    """The README's printed check and corrected rates match the kept test run."""
    printed = re.findall(
        r"judge check on test: TPR (\S+) on \d+ passes, TNR (\S+) on \d+ fails, "
        r"(\S+) seconds a verdict, memory (\S+) GB, run (\w+)",
        readme,
    )
    assert [p[4] for p in printed] == [judge_test["run"]]
    tpr, tnr, seconds, memory, _ = printed[0]
    assert (float(tpr), float(tnr), float(seconds), float(memory)) == (
        judge_test["tpr"],
        judge_test["tnr"],
        judge_test["seconds"],
        judge_test["memory_gb"],
    )
    corrected = re.findall(r"test rates \(TPR (\S+), TNR (\S+)\)", readme)
    assert corrected
    for tpr, tnr in corrected:
        assert (float(tpr), float(tnr)) == (judge_test["tpr"], judge_test["tnr"])


def test_every_judge_check_the_docs_quote_is_a_kept_run():
    """Each rate in docs/judge.md and the README matches tests/judge_runs.jsonl."""
    doc = (config.PROJECT_ROOT / "docs" / "judge.md").read_text()
    check_docs_table(doc)
    judge_test = kept_base_run_on_newest_test_answers()
    stated = re.search(r"test answers with traces, TPR (\S+) and TNR (\S+)\.", doc)
    assert (float(stated[1]), float(stated[2])) == (
        judge_test["tpr"],
        judge_test["tnr"],
    )
    check_readme((config.PROJECT_ROOT / "README.md").read_text(), judge_test)


def test_the_rates_count_a_missing_verdict_as_a_disagreement():
    found = judge_check.rates(
        [
            verdict(True, True),
            verdict(True, None),
            verdict(False, False),
            verdict(False, True),
        ]
    )
    assert (found.tpr, found.tnr, found.passes, found.fails) == (0.5, 0.5, 2, 2)


def test_the_rates_need_both_labels():
    with pytest.raises(ValueError, match="both"):
        judge_check.rates([verdict(True, True)])


@pytest.fixture
def local_mlflow(tmp_path):
    """Points MLflow at a SQLite file for one test, then back, with artifacts under tmp_path."""
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    # Without an artifact location MLflow writes artifacts to ./mlruns in the project.
    mlflow.create_experiment(
        "judge-test", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    yield
    mlflow.set_tracking_uri(before)


def scripted_evaluate(data, scorers):
    """A judge that passes every answer naming a weekday, in the form `mlflow.genai.evaluate` returns."""
    rows = [
        {
            "case_id/value": row["expectations"]["case_id"],
            f"{config.JUDGE_NAME}/value": _names_a_weekday(row["outputs"]),
            f"{config.JUDGE_NAME}/rationale": "scripted",
        }
        for row in data
    ]
    return SimpleNamespace(result_df=pd.DataFrame(rows))


def scripted_disagreements(cases):
    """The ids of the cases whose label differs from the scripted judge's verdict."""
    ids = []
    for case_id, case in cases.items():
        if _names_a_weekday(case["answer"]) is not case["label"]:
            ids.append(case_id)
    return ids


def test_a_check_logs_every_disagreement_with_the_rationale(local_mlflow, monkeypatch):
    """A scripted judge that passes every answer naming a weekday stands in for the model."""
    monkeypatch.setattr(mlflow.genai, "evaluate", scripted_evaluate)
    monkeypatch.setattr(config, "JUDGE_EXPERIMENT", "judge-test")
    found = judge_check.check("train", "scripted", judge=object())
    cases = {case["id"]: case for case in judge.labelled_cases("train")}
    expected = scripted_disagreements(cases)
    assert [v.case_id for v in found.disagreements] == expected
    logged = mlflow.artifacts.load_dict(f"runs:/{found.run_id}/disagreements.json")
    assert [item["case_id"] for item in logged["disagreements"]] == expected
    assert all(item["rationale"] == "scripted" for item in logged["disagreements"])
    run = mlflow.get_run(found.run_id)
    assert run.data.tags["airq.split"] == "train"
    assert run.data.metrics["tpr"] == found.rates.tpr
    assert run.data.params["test_size"] == str(len(judge.labelled_cases("test")))


def assessment_value(assessments, name):
    """The value of the assessment with this name."""
    for assessment in assessments:
        if assessment.name == name:
            return assessment.value
    raise LookupError(name)


def human_labels(assessments):
    """The judge-named assessments that a person logged."""
    found = []
    for assessment in assessments:
        is_judge = assessment.name == config.JUDGE_NAME
        if is_judge and assessment.source.source_type == "HUMAN":
            found.append(assessment)
    return found


def test_the_labels_go_on_the_traces_once_however_often_align_runs(
    local_mlflow, monkeypatch
):
    """A scorer that passes every answer stands in for the judge in a real evaluate run."""

    @mlflow.genai.scorer(name=config.JUDGE_NAME)
    def passes_all(outputs) -> bool:
        return True

    monkeypatch.setattr(config, "JUDGE_EXPERIMENT", "judge-test")
    found = judge_check.check("train", "scripted", judge=passes_all)
    judge_check.label_traces(found.run_id)
    traces = judge_check.label_traces(found.run_id)
    labels = {case["id"]: case["label"] for case in judge.labelled_cases("train")}
    assert len(traces) == len(labels)
    for trace in traces:
        assessments = trace.info.assessments
        case_id = assessment_value(assessments, "case_id")
        human = human_labels(assessments)
        assert [a.value for a in human] == [labels[case_id]], case_id


def test_a_check_on_a_judge_with_no_memory_figure_prints_no_memory(capsys):
    found = judge_check.Check(
        "run", "dev", judge_check.Rates(1.0, 1.0, 1, 1), [], 1.0, None
    )
    judge_check.print_check(found)
    assert "memory" not in capsys.readouterr().out


def test_the_pass_rate_is_corrected_by_the_judge_test_rates():
    """A judge with TPR 0.9 and TNR 0.8 that passes 60% of answers: (0.6 + 0.8 - 1) / 0.7."""
    test = (
        [verdict(True, True)] * 9
        + [verdict(True, False)]
        + [verdict(False, False)] * 8
        + [verdict(False, True)] * 2
    )
    found = judge_check.corrected([True] * 6 + [False] * 4, test, "run")
    assert found.raw == 0.6
    assert found.rate == pytest.approx(0.4 / 0.7, abs=0.001)
    assert found.low <= found.rate <= found.high


def trace(trace_id, *assessments):
    """A trace with assessments, each a (name, value) pair."""
    found = [SimpleNamespace(name=name, value=value) for name, value in assessments]
    return SimpleNamespace(info=SimpleNamespace(trace_id=trace_id, assessments=found))


def test_an_answer_the_judge_gave_no_verdict_is_counted_not_dropped():
    traces = [
        trace("tr-1", (config.JUDGE_NAME, True), ("value_correct", True)),
        trace("tr-2", (config.JUDGE_NAME, None), ("value_correct", True)),
        trace("tr-3", ("value_correct", False)),
    ]
    assert judge_check.verdicts_of(traces) == ([True], ["tr-2", "tr-3"])


def test_a_run_without_the_judge_has_no_missing_verdict():
    traces = [trace("tr-1", ("value_correct", True))]
    assert judge_check.verdicts_of(traces) == ([], [])


def test_the_line_names_the_answers_with_no_verdict(monkeypatch):
    monkeypatch.setattr(
        judge_check, "_judge_verdicts", lambda run_id: ([True], ["tr-2"])
    )
    monkeypatch.setattr(judge_check, "_newest_check", lambda model: None)
    lines = judge_check.correction_line("run").splitlines()
    assert lines[1] == (
        f"No {config.JUDGE_NAME} verdict on 1 of the answers, which the rate leaves out: tr-2"
    )
