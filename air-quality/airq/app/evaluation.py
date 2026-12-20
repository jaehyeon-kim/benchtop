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
from datetime import date

import mlflow
import pandas as pd
from mlflow import MlflowClient

from airq.app import assistant, judge, prompts, questions, scorers
from airq.core import config
from airq.stores import model_registry, ollama

_SUMMARY_COLUMNS = [
    "scorer",
    "baseline_mean",
    "candidate_mean",
    "n_nonzero",
    "p_value",
]


def _report(run_id: str) -> dict[str, float]:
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
    result = {}
    for name, value in metrics.items():
        if name.endswith("/mean"):
            result[name.removesuffix("/mean")] = round(value, 3)
    result["questions"] = len(traces)
    result["latency_seconds"] = round(sum(latency) / len(latency), 2)
    result["tokens"] = round(sum(tokens) / len(tokens))
    return result


def _latest_run(prompt_version: int, model_name: str) -> str | None:
    """Returns the newest evaluation run of an app version on a model, or None."""
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    runs = MlflowClient().search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`airq.prompt_version` = '{prompt_version}' and tags.`airq.model` = '{model_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def run(
    prompt_version: int,
    model_name: str = config.ASSISTANT_MODEL,
    with_judge: bool = True,
) -> str:
    """Evaluates one app version on the dataset and returns the evaluation run id.

    The run records the champion and challenger forecast versions it ran against.

    Args:
        prompt_version: The registered prompt version to evaluate.
        model_name: A Pydantic AI model name: `ollama:<model>` or a hosted one.
        with_judge: Whether the judge scores each answer as well as the code scorers.

    Returns:
        The id of the MLflow run that holds the evaluation.

    Raises:
        RuntimeError: When a local model server does not answer.
    """
    ollama.check_server(model_name)
    assistant.setup()
    app = assistant.Assistant(model_name, prompt_version=prompt_version)
    roles = model_registry.versions()

    def predict(question: str, today: str) -> str:
        return app.ask(question, date.fromisoformat(today)).text

    checks = [scorers.tool_called, scorers.value_correct, scorers.dates_right]
    if with_judge:
        checks.append(judge.judge())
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
        mlflow.genai.evaluate(
            data=questions.get_dataset(), predict_fn=predict, scorers=checks
        )
    return run_id


def _gate(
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
        version: _latest_run(version, model_name) for version in (candidate, baseline)
    }
    if None in runs.values():
        raise SystemExit(f"Both versions need an evaluation run first: {runs}")
    result = mlflow.genai.compare_evaluations(
        runs[candidate], runs[baseline], log_results=True
    )
    summary = result.summary().round(3)
    if not verbose:
        summary = summary[_SUMMARY_COLUMNS].rename(columns={"n_nonzero": "changed"})
    print(summary.to_string(index=False))
    result.assert_improved(["value_correct"])
    prompts.set_production(candidate)
    print(f"gate passed: production now points at prompt version {candidate}")


def _model_test(prompt_version: int, models: list[str]) -> None:
    """Evaluates one prompt version on each model with the code scorers, and prints one row each.

    Each row has the two pass rates, the seconds and tokens per question, and the memory Ollama
    holds for the model at the end of its run. Each model is unloaded before the next one runs.
    """
    rows = []
    for name in models:
        run_id = run(prompt_version, name, with_judge=False)
        result = _report(run_id)
        memory = None
        if ollama.is_ollama(name):
            memory = ollama.memory_gb(name)
        if memory is not None:
            ollama.unload(name)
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


def _parser() -> argparse.ArgumentParser:
    """Returns the command line of the evaluation commands."""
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
        "--split", choices=config.SPLITS, default="dev", help="for judge-check"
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
    return parser


def _judge_check(args: argparse.Namespace) -> None:
    """Checks the judge on one split, aligned or not, and prints the result."""
    # judge_check imports judgy, which Airflow's container does not install, and the DAGs import
    # this module, so only the command line imports judge_check.
    from airq.app import judge_check

    aligned = judge_check.align(args.judge_model) if args.align else None
    kind = "aligned" if args.align else "base"
    judge_check.print_check(
        judge_check.check(args.split, args.judge_model, aligned, kind)
    )


def _run_or_report(args: argparse.Namespace) -> None:
    """Runs an evaluation or reads the newest one, then prints its rates and the judge's corrected rate."""
    from airq.app import judge_check

    if args.command == "run":
        run_id = run(args.prompt, args.model, not args.no_judge)
        print("run", run_id)
    else:
        newest = _latest_run(args.prompt, args.model)
        if newest is None:
            raise SystemExit(
                f"No evaluation run of prompt version {args.prompt} on {args.model}: run it first"
            )
        run_id = newest
    print(_report(run_id))
    if line := judge_check.correction_line(run_id):
        print(line)


def main() -> None:
    """Parses the command line and runs one evaluation command."""
    args = _parser().parse_args()
    if args.command == "model-test":
        _model_test(args.prompt or 2, args.models or [config.ASSISTANT_MODEL])
        return
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    if args.command == "judge-check":
        _judge_check(args)
    elif args.command == "build":
        data = questions.build(args.dates)
        print(f"dataset {config.DATASET_NAME}: {len(data.to_df())} records")
    elif args.command in ("run", "report"):
        _run_or_report(args)
    else:
        _gate(args.candidate, args.baseline, args.model, args.verbose)


if __name__ == "__main__":
    main()
