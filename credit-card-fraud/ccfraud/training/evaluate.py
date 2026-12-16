"""The gate against the champion on CP@k and average precision, and the candidate's SHAP explanation from MLflow."""

import importlib.util
from dataclasses import dataclass

import mlflow
import pandas as pd
from mlflow.models import MetricThreshold
from mlflow.models.evaluation import EvaluationResult
from mlflow.models.evaluation.validation import (
    ModelValidationFailedException,
    validate_evaluation_results,
)

from ccfraud.core import config

AP = "precision_recall_auc"
CP = "cp_at_k"
# A model must reach these on the gate block. Fraud is 1.5% of the transactions before the change day
# and 3.5% after it, and 11.9 of 399 active cards a day before it and 45.9 after it (seed 42), so a
# model that ranks at random scores an average precision of about 0.02 to 0.03 and a CP@k of about
# 0.03 to 0.11.
_MIN_AP = 0.2
_MIN_CP = 0.2
# A candidate may be worse than the champion by this much on the same rows, because two models
# trained a week apart differ by noise too. A shuffled-label model is worse by far more.
TOLERANCE = 0.02
# MLflow needs a gain above 0. This is the smallest that still counts as beating the lowered baseline.
_MIN_GAIN = 1e-9
_SHAP_ROWS = 25
# The most rows of the gate block that MLflow evaluates.
_SAMPLE_ROWS = 400


@dataclass(frozen=True)
class Verdict:
    """The result of a gate or a shadow test.

    Attributes:
        passed: Whether the candidate passes.
        reason: Why it does not, or a description of the comparison. Empty when a gate passes.
    """

    passed: bool
    reason: str


def result(ap: float, cp_at_k: float) -> EvaluationResult:
    """Returns the two measures of a model on the gate block as an MLflow evaluation result.

    The measures are computed from the booster's probabilities by `tune.score_block`, because
    MLflow's own evaluation of the logged model took four minutes for the same block.

    Args:
        ap: The average precision.
        cp_at_k: The CP@k.
    """
    return EvaluationResult(metrics={AP: ap, CP: cp_at_k}, artifacts={})


def explain(model_uri: str, encoded: pd.DataFrame, label: pd.Series) -> None:
    """Evaluates the logged gate model with MLflow on a sample of the gate block, and logs its SHAP explanation.

    The model is named by the URI that `log_model` returned. A `runs:/<run>/gate_scorer` URI makes MLflow
    retry a download of a file that is not there for four minutes, because MLflow 3 stores a model
    under its own id.

    The sample has every fraud of the block and as many genuine rows, so the explanation is of what
    the model does with the frauds. MLflow logs its classifier metrics for the sample, the confusion
    matrix, the curves and the SHAP summary to the run.

    Args:
        model_uri: The URI of the logged gate model.
        encoded: The gate block's rows as that run's encoder and selection made them.
        label: The block's labels.

    Raises:
        RuntimeError: When `shap` cannot be imported, because MLflow then logs no explanation and
            only a warning.
    """
    if importlib.util.find_spec("shap") is None:
        raise RuntimeError(
            "shap is not installed here, so MLflow would log no SHAP explanation. "
            "Install it, or use an Airflow image that has it."
        )
    positions = pd.Series(range(len(label)))
    is_fraud = label.to_numpy() == 1
    each = min(_SAMPLE_ROWS // 2, int(is_fraud.sum()), int((~is_fraud).sum()))
    picked = sorted(
        [
            *positions[is_fraud].sample(each, random_state=0),
            *positions[~is_fraud].sample(each, random_state=0),
        ]
    )
    data = encoded.iloc[picked].assign(**{config.LABEL: label.to_numpy()[picked]})
    mlflow.models.evaluate(
        model=model_uri,
        data=data,
        targets=config.LABEL,
        model_type="classifier",
        evaluator_config={
            "pos_label": 1,
            "log_model_explainability": True,
            "explainability_algorithm": "permutation",
            "explainability_nsamples": _SHAP_ROWS,
            "ignore_exceptions": False,
        },
    )


def gate(candidate: EvaluationResult, champion: EvaluationResult | None) -> Verdict:
    """Returns whether the candidate passes, and why not when it does not.

    With no champion the candidate must reach `_MIN_AP` and `_MIN_CP`. With a champion the floors do not
    apply, because the gate block can be the week after a change of pattern, when no model reaches them.
    The candidate must then be no worse than the champion's average precision and CP@k on the same rows
    by more than `TOLERANCE`. MLflow's threshold takes only a positive gain over the baseline, so the
    baseline is the champion's measures lowered by the tolerance, and the candidate must beat that by any
    amount.

    Args:
        candidate: The candidate's result on the gate block.
        champion: The champion's result on the same block, or None when there is no champion.
    """
    gain = None if champion is None else _MIN_GAIN
    floors = {AP: _MIN_AP, CP: _MIN_CP}
    thresholds = {
        name: MetricThreshold(
            threshold=floor if champion is None else None,
            min_absolute_change=gain,
            greater_is_better=True,
        )
        for name, floor in floors.items()
    }
    baseline = None
    if champion is not None:
        lowered = {name: champion.metrics[name] - TOLERANCE for name in (AP, CP)}
        baseline = EvaluationResult(metrics=lowered, artifacts={})
    try:
        validate_evaluation_results(thresholds, candidate, baseline)
    except ModelValidationFailedException as error:
        return Verdict(False, str(error))
    return Verdict(True, "")
