"""Checks the judge against labelled answers, and corrects the pass rate it gives.

    python -m airq.app.evaluation judge-check --split dev            # improve the judge on dev
    python -m airq.app.evaluation judge-check --split test           # once: the judge's rates
    python -m airq.app.evaluation judge-check --split test --align   # align on dev, check on test

`judge_labels.json` holds answers whose label is known by construction: a pass answer names the
day of every value, and each fail answer is a pass answer with one day removed or made vague. Each
answer has a split: `train` gives the judge prompt its examples, `dev` is where the prompt is
improved, and `test` gives the judge's rates. A check is an MLflow run in the experiment
`airq-judge`, with the rates, the split sizes and every disagreement.
"""

import json
import time
from dataclasses import asdict, dataclass

import mlflow
from judgy import estimate_success_rate
from mlflow import MlflowClient
from mlflow.entities import AssessmentSource, AssessmentSourceType

from airq.app import judge as judge_module
from airq.core import config
from airq.stores import ollama


@dataclass(frozen=True)
class Verdict:
    """The judge's verdict on one labelled answer, with the label it is checked against.

    `verdict` is None when the judge returned no verdict, such as after a timeout; it counts as a
    disagreement.
    """

    case_id: str
    split: str
    kind: str
    question: str
    answer: str
    label: bool
    verdict: bool | None
    rationale: str

    @property
    def agrees(self) -> bool:
        """Returns whether the judge gave the label.

        Returns:
            True when the verdict is the label. A missing verdict never agrees.
        """
        return self.verdict is self.label

    @property
    def as_pass(self) -> int:
        """Returns the verdict as 1 for pass and 0 for fail; a missing verdict is the wrong one.

        Returns:
            1 or 0.
        """
        if self.verdict is None:
            return int(not self.label)
        return int(self.verdict)


@dataclass(frozen=True)
class Rates:
    """The judge's true positive and true negative rates on one split, with the split's size."""

    tpr: float
    tnr: float
    passes: int
    fails: int


@dataclass(frozen=True)
class Check:
    """The result of one judge check: its run, its rates and the answers the judge got wrong."""

    run_id: str
    split: str
    rates: Rates
    disagreements: list[Verdict]
    seconds: float
    memory_gb: float | None


@dataclass(frozen=True)
class _Corrected:
    """A judge's pass rate corrected by its test rates, with a 95% interval."""

    raw: float
    rate: float
    low: float
    high: float
    answers: int
    test_run_id: str


def rates(verdicts: list[Verdict]) -> Rates:
    """Returns the true positive and true negative rates of the verdicts, pass being positive.

    Args:
        verdicts: The judge's verdicts on labelled answers.

    Returns:
        The two rates, rounded to three decimals, with the number of pass and fail answers.

    Raises:
        ValueError: When the verdicts lack a pass or a fail label, so one rate is undefined.
    """
    passes = []
    fails = []
    for verdict in verdicts:
        if verdict.label:
            passes.append(verdict)
        else:
            fails.append(verdict)
    if not passes or not fails:
        raise ValueError("the verdicts need both pass and fail labels")
    return Rates(
        tpr=round(sum(verdict.agrees for verdict in passes) / len(passes), 3),
        tnr=round(sum(verdict.agrees for verdict in fails) / len(fails), 3),
        passes=len(passes),
        fails=len(fails),
    )


def _rows(cases: list[dict]) -> list[dict]:
    """Returns the cases as MLflow evaluation rows; the label rides along as an expectation."""
    return [
        {
            "inputs": {"question": case["question"]},
            "outputs": case["answer"],
            "expectations": {"case_id": case["id"], "label": case["label"]},
        }
        for case in cases
    ]


def _verdicts(cases: list[dict], result_df) -> list[Verdict]:
    """Returns one verdict for each case, from the result table of `mlflow.genai.evaluate`."""
    by_case = {row["case_id/value"]: row for _, row in result_df.iterrows()}
    verdicts = []
    for case in cases:
        row = by_case.get(case["id"], {})
        value = row.get(f"{config.JUDGE_NAME}/value")
        rationale = row.get(f"{config.JUDGE_NAME}/rationale")
        verdicts.append(
            Verdict(
                case_id=case["id"],
                split=case["split"],
                kind=case["kind"],
                question=case["question"],
                answer=case["answer"],
                label=case["label"],
                verdict=value if isinstance(value, bool) else None,
                rationale=rationale if isinstance(rationale, str) else "",
            )
        )
    return verdicts


def _disagreements(verdicts: list[Verdict]) -> list[Verdict]:
    """Returns the verdicts that differ from the label."""
    wrong = []
    for verdict in verdicts:
        if not verdict.agrees:
            wrong.append(verdict)
    return wrong


def _judge_memory_gb(model: str) -> float | None:
    """Returns the memory Ollama holds for a local judge, then unloads it.

    The judge is unloaded after the check, so the next model is measured on its own.
    """
    if not ollama.is_ollama(model):
        return None
    memory = ollama.memory_gb(model)
    ollama.unload(model)
    return memory


def _log_results(
    found: Rates, seconds: float, memory: float | None, verdicts: list[Verdict]
) -> list[Verdict]:
    """Logs the rates, the seconds, the memory, every verdict and every disagreement; returns the disagreements."""
    metrics = {"tpr": found.tpr, "tnr": found.tnr, "seconds_per_verdict": seconds}
    if memory is not None:
        metrics["memory_gb"] = memory
    mlflow.log_metrics(metrics)
    wrong = _disagreements(verdicts)
    mlflow.log_dict({"verdicts": [asdict(v) for v in verdicts]}, "verdicts.json")
    mlflow.log_dict({"disagreements": [asdict(v) for v in wrong]}, "disagreements.json")
    return wrong


def check(
    split: str, model: str = config.JUDGE_MODEL, judge=None, kind: str = "base"
) -> Check:
    """Runs the judge on one split through `mlflow.genai.evaluate`, inside an MLflow run.

    The run is tagged with the judge model, the split and the kind of judge (`base`, or `aligned`
    after `align()`). It logs both rates, the size of each split, the seconds a verdict, the
    memory Ollama holds for the judge, every verdict and every disagreement. The judge is unloaded
    after the check, so the next model is measured on its own.

    Args:
        split: `train`, `dev` or `test`.
        model: The judge's MLflow model name.
        judge: The judge to check, by default `judge.judge(model)`.
        kind: What the run's `airq.judge` tag records: `base` or `aligned`.

    Returns:
        The run id, the rates and the disagreements.
    """
    cases = judge_module.labelled_cases(split)
    judge = judge or judge_module.judge(model)
    mlflow.set_experiment(config.JUDGE_EXPERIMENT)
    with mlflow.start_run(run_name=f"judge-check-{split}-{kind}-{model}") as run:
        mlflow.set_tags(
            {"airq.judge_model": model, "airq.split": split, "airq.judge": kind}
        )
        mlflow.log_params(
            {
                f"{name}_size": len(judge_module.labelled_cases(name))
                for name in config.SPLITS
            }
        )
        start = time.perf_counter()
        result = mlflow.genai.evaluate(data=_rows(cases), scorers=[judge])
        seconds = round((time.perf_counter() - start) / len(cases), 2)
        verdicts = _verdicts(cases, result.result_df)
        found = rates(verdicts)
        memory = _judge_memory_gb(model)
        wrong = _log_results(found, seconds, memory, verdicts)
    return Check(run.info.run_id, split, found, wrong, seconds, memory)


def _newest_check(
    model: str = config.JUDGE_MODEL, split: str = "test", kind: str = "base"
) -> str | None:
    """Returns the newest judge-check run of a judge model on one split, or None."""
    experiment = mlflow.get_experiment_by_name(config.JUDGE_EXPERIMENT)
    if experiment is None:
        return None
    runs = MlflowClient().search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.`airq.judge_model` = '{model}' and tags.`airq.split` = '{split}'"
            f" and tags.`airq.judge` = '{kind}'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def _is_judge_verdict(assessment) -> bool:
    """Returns whether an assessment is the judge's verdict, leaving out a failed call."""
    return assessment.name == config.JUDGE_NAME and isinstance(assessment.value, bool)


def _judge_verdicts(run_id: str) -> list[bool]:
    """Returns the judge's verdicts on the answers of an evaluation run, leaving out failed calls."""
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    traces = mlflow.search_traces(
        locations=[experiment.experiment_id],
        run_id=run_id,
        return_type="list",
        max_results=1000,
    )
    verdicts = []
    for trace in traces:
        for assessment in trace.info.assessments:
            if _is_judge_verdict(assessment):
                verdicts.append(assessment.value)
    return verdicts


def corrected(
    verdicts: list[bool], test: list[Verdict], test_run_id: str
) -> _Corrected:
    """Returns the pass rate of the verdicts corrected by the judge's test verdicts, with judgy.

    judgy applies the Rogan-Gladen correction, (raw + TNR - 1) / (TPR + TNR - 1), and resamples
    the test verdicts for a 95% interval.

    Args:
        verdicts: The judge's verdicts on the answers of an evaluation run.
        test: The judge's verdicts on the labelled test answers.
        test_run_id: The judge-check run that the test verdicts come from.

    Returns:
        The raw pass rate, the corrected rate and its interval.

    Raises:
        ValueError: When the judge is no better than chance on test (TPR + TNR at most 1).
    """
    rate, low, high = estimate_success_rate(
        test_labels=[int(v.label) for v in test],
        test_preds=[v.as_pass for v in test],
        unlabeled_preds=[int(verdict) for verdict in verdicts],
    )
    return _Corrected(
        raw=round(sum(verdicts) / len(verdicts), 3),
        rate=round(rate, 3),
        low=round(low, 3),
        high=round(high, 3),
        answers=len(verdicts),
        test_run_id=test_run_id,
    )


def correction_line(run_id: str, model: str = config.JUDGE_MODEL) -> str | None:
    """Returns the line `run` and `report` print for the judge's corrected pass rate in a run.

    The rates are those of the newest judge-check run on test for the judge model. It is None when
    the run has no judge verdicts, as after `--no-judge`.

    Args:
        run_id: The evaluation run.
        model: The judge's MLflow model name.

    Returns:
        The line, or None when the run has no judge verdicts.
    """
    verdicts = _judge_verdicts(run_id)
    if not verdicts:
        return None
    test_run = _newest_check(model)
    if test_run is None:
        return (
            f"{config.JUDGE_NAME} is not corrected: the judge has no check on test yet, "
            "see judge-check"
        )
    stored = mlflow.artifacts.load_dict(f"runs:/{test_run}/verdicts.json")["verdicts"]
    test = [Verdict(**item) for item in stored]
    found, test_rates = corrected(verdicts, test, test_run), rates(test)
    return (
        f"{config.JUDGE_NAME} corrected for the judge's test rates "
        f"(TPR {test_rates.tpr}, TNR {test_rates.tnr}): {found.rate}, "
        f"95% interval {found.low} to {found.high}, from {found.raw} on {found.answers} answers"
    )


def print_check(found: Check) -> None:
    """Prints a check's rates and every disagreement with the judge's rationale.

    Args:
        found: The result of `check`.
    """
    memory = f"memory {found.memory_gb} GB, " if found.memory_gb is not None else ""
    print(
        f"judge check on {found.split}: TPR {found.rates.tpr} on {found.rates.passes} passes, "
        f"TNR {found.rates.tnr} on {found.rates.fails} fails, {found.seconds} seconds a verdict, "
        f"{memory}run {found.run_id}"
    )
    for verdict in found.disagreements:
        print(
            json.dumps(
                {
                    "case": verdict.case_id,
                    "label": verdict.label,
                    "verdict": verdict.verdict,
                    "answer": verdict.answer,
                    "rationale": verdict.rationale,
                },
                ensure_ascii=False,
            )
        )


def _is_label_from_file(assessment, source: AssessmentSource) -> bool:
    """Returns whether an assessment is the judge's label that `label_traces` logged from the file."""
    return (
        assessment.name == config.JUDGE_NAME
        and assessment.source.source_type == AssessmentSourceType.HUMAN
        and assessment.source.source_id == source.source_id
    )


def _label_of(trace) -> bool:
    """Returns the label that the evaluation logged on a trace as the `label` expectation.

    Raises:
        LookupError: When the trace has no `label` assessment.
    """
    for assessment in trace.info.assessments:
        if assessment.name == "label":
            return assessment.value
    raise LookupError(f"trace {trace.info.trace_id} has no label")


def label_traces(run_id: str) -> list:
    """Logs each case's label on its trace of a judge-check run, as a person's feedback.

    The feedback has the judge's name, which is what `align()` reads. A trace that already has
    the label from an earlier `--align` is left as it is, so no trace carries the label twice.

    Args:
        run_id: The judge-check run whose traces get the labels.

    Returns:
        The run's traces with their spans, each carrying the label.
    """
    experiment = mlflow.get_experiment_by_name(config.JUDGE_EXPERIMENT)
    traces = mlflow.search_traces(
        locations=[experiment.experiment_id],
        run_id=run_id,
        return_type="list",
        max_results=1000,
    )
    source = AssessmentSource(
        source_type=AssessmentSourceType.HUMAN, source_id="judge_labels.json"
    )
    for trace in traces:
        if any(_is_label_from_file(a, source) for a in trace.info.assessments):
            continue
        mlflow.log_feedback(
            trace_id=trace.info.trace_id,
            name=config.JUDGE_NAME,
            value=_label_of(trace),
            source=source,
            rationale="label known by construction",
        )
    return mlflow.search_traces(
        locations=[experiment.experiment_id],
        run_id=run_id,
        return_type="list",
        include_spans=True,
        max_results=1000,
    )


def align(
    model: str = config.JUDGE_MODEL, embedding_model: str = config.EMBEDDING_MODEL
):
    """Aligns the judge with MLflow's MemAlign on the dev labels, and returns the aligned judge.

    It takes the traces of the newest check on dev, or checks the judge on dev when there is
    none, then logs each dev label on its trace as a person's feedback and runs `align()` once.

    Args:
        model: The judge's MLflow model name.
        embedding_model: The embedding model that MemAlign uses to find similar labelled answers.

    Returns:
        The aligned judge.
    """
    import dspy
    import litellm
    from mlflow.genai.judges.optimizers import MemAlignOptimizer
    from mlflow.genai.judges.optimizers.memalign import utils
    from mlflow.metrics.genai.model_utils import convert_mlflow_uri_to_litellm

    # MemAlign builds its guideline writer from the model name alone, with thinking on, which
    # spends the reply on thinking. This builds the same model with thinking off.
    def construct_lm_without_thinking(uri):
        return dspy.LM(
            model=convert_mlflow_uri_to_litellm(uri), reasoning_effort="none"
        )

    utils.construct_dspy_lm = construct_lm_without_thinking
    # MemAlign packs examples up to the model's input limit, which it reads from LiteLLM. LiteLLM
    # does not know Ollama models and assumes 128000 tokens, so the prompt would overflow the
    # server's context of 8192 tokens. Registering the real limit makes MemAlign batch them.
    litellm.register_model(
        {
            model.replace(":/", "/"): {
                "max_input_tokens": 8192,
                "mode": "chat",
                "litellm_provider": "ollama",
            }
        }
    )
    dev_run = _newest_check(model, "dev") or check("dev", model).run_id
    traces = label_traces(dev_run)
    optimizer = MemAlignOptimizer(reflection_lm=model, embedding_model=embedding_model)
    return judge_module.judge(model).align(traces, optimizer=optimizer)
