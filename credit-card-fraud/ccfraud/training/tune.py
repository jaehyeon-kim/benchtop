"""The Optuna study of XGBoost models, on prequential average precision and CP@k.

Each trial is a child MLflow run, and each of its folds a run inside it with MLflow's XGBoost autolog.
A trial chooses whether to weight the fraud class (`scale_pos_weight` equal to the ratio of the
classes) or not, with the tree settings. Its value is the mean over the prequential folds of the mean
of average precision and CP@k, and it is pruned when the folds so far fall behind the median of the
trials before it. The Handbook found that weighting tends to raise AUC ROC and lower both measures
(Chapter 6, Summary), so the study compares the two by the same value. `search_runs` finds the best.
"""

from dataclasses import dataclass
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import mlflow
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from ccfraud.core import config, metrics

SEED = 42
TRIALS = 20
_WEIGHTINGS = ("none", "balanced")
# The settings a trial chooses, with how each is read back from a run's parameters.
_SETTINGS = {
    "max_depth": int,
    "learning_rate": float,
    "min_child_weight": float,
    "subsample": float,
    "colsample_bytree": float,
    "reg_lambda": float,
    "rounds": int,
    "weighting": str,
}


@dataclass(frozen=True)
class FoldData:
    """One prequential fold's encoded rows.

    Attributes:
        x_train: The training block's features.
        y_train: Its labels, as known when the fold's model would have been trained.
        x_valid: The validation block's features.
        y_valid: Its labels.
        cards: Columns `day` and `card_id` of the validation rows, in the same order.
    """

    x_train: pd.DataFrame
    y_train: pd.Series
    x_valid: pd.DataFrame
    y_valid: pd.Series
    cards: pd.DataFrame


class FoldScore(NamedTuple):
    """A prequential fold's measures on its validation block."""

    ap: float
    cp_at_k: float


def fit(
    settings: dict, train: tuple[pd.DataFrame, pd.Series], rounds: int | None = None
) -> xgb.Booster:
    """Trains a booster with the trial's settings on a training block.

    Args:
        settings: The booster's settings.
        train: The features and labels of the training block.
        rounds: The number of rounds, or None for the settings' own.
    """
    x_train, y_train = train
    positives = float(y_train.sum())
    balanced = settings["weighting"] == "balanced" and positives > 0
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "seed": SEED,
        "max_depth": settings["max_depth"],
        "eta": settings["learning_rate"],
        "min_child_weight": settings["min_child_weight"],
        "subsample": settings["subsample"],
        "colsample_bytree": settings["colsample_bytree"],
        "lambda": settings["reg_lambda"],
        "scale_pos_weight": (len(y_train) - positives) / positives if balanced else 1.0,
    }
    dtrain = xgb.DMatrix(x_train, label=y_train, feature_names=list(x_train.columns))
    return xgb.train(
        params,
        dtrain,
        num_boost_round=rounds or settings["rounds"],
        evals=[(dtrain, "train")],
        verbose_eval=False,
    )


def score_block(
    booster: xgb.Booster, x: pd.DataFrame, y: pd.Series, cards: pd.DataFrame
) -> FoldScore:
    """Returns the average precision and CP@k of a booster's probabilities on a block.

    Args:
        booster: The trained booster.
        x: The encoded rows.
        y: The labels.
        cards: Columns `day` and `card_id` of the rows, in the same order.
    """
    scores = booster.predict(xgb.DMatrix(x, feature_names=list(x.columns)))
    frame = cards[["day", "card_id"]].assign(score=scores, is_fraud=y.to_numpy())
    return FoldScore(
        float(average_precision_score(y, scores)),
        metrics.card_precision_at_k(frame, config.CARDS_PER_DAY),
    )


def score_fold(settings: dict, data: FoldData) -> FoldScore:
    """Trains on a fold's training block and returns the average precision and CP@k on its validation block.

    Args:
        settings: The booster's settings.
        data: The fold.
    """
    booster = fit(settings, (data.x_train, data.y_train))
    return score_block(booster, data.x_valid, data.y_valid, data.cards)


def _suggest(trial: optuna.Trial) -> dict:
    """Returns the settings one trial tries."""
    return {
        "weighting": trial.suggest_categorical("weighting", list(_WEIGHTINGS)),
        "max_depth": trial.suggest_int("max_depth", 2, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 0.5, 10.0, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        "rounds": trial.suggest_int("rounds", 50, 300),
    }


def _run_trial(
    trial: optuna.Trial, settings: dict, folds: list[FoldData]
) -> list[FoldScore] | None:
    """Scores a trial's settings on each fold, inside nested runs, and reports to the pruner after each.

    Args:
        trial: The Optuna trial.
        settings: The settings the trial tries.
        folds: The prequential folds.

    Returns:
        The score of every fold, or None when the pruner stopped the trial.
    """
    results: list[FoldScore] = []
    for step, data in enumerate(folds):
        with mlflow.start_run(run_name=f"fold-{step}", nested=True):
            results.append(score_fold(settings, data))
        trial.report(sum(sum(r) / 2 for r in results) / len(results), step)
        if trial.should_prune():
            mlflow.set_tag("pruned", "true")
            return None
    return results


def _objective(trial: optuna.Trial, folds: list[FoldData]) -> float:
    """Returns the mean of the average precision and CP@k of a trial's settings over the folds.

    A pruned trial ends its run normally, so MLflow does not mark it failed. The pruning exception goes
    to Optuna after the run has ended.

    Args:
        trial: The Optuna trial.
        folds: The prequential folds.

    Raises:
        optuna.TrialPruned: When the pruner stops the trial.
    """
    settings = _suggest(trial)
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.set_tag("optuna.trial_number", trial.number)
        mlflow.log_params({f"trial_{k}": v for k, v in settings.items()})
        results = _run_trial(trial, settings, folds)
        if results is not None:
            aps = [r.ap for r in results]
            cps = [r.cp_at_k for r in results]
            value = (sum(aps) + sum(cps)) / (2 * len(results))
            mlflow.log_metrics(
                {
                    "objective": value,
                    "ap_mean": sum(aps) / len(aps),
                    "cp_at_k_mean": sum(cps) / len(cps),
                }
            )
    if results is None:
        raise optuna.TrialPruned()
    return value


def run_study(folds: list[FoldData], trials: int = TRIALS) -> optuna.Study:
    """Runs the study inside the active MLflow run, with one child run for each trial.

    A pruned trial has the tag `pruned` and no `objective` metric, so the search for the best run
    skips it. Each fold of a trial runs inside the trial's run, with MLflow's XGBoost autolog.

    Args:
        folds: The prequential folds.
        trials: How many trials to run.
    """
    mlflow.xgboost.autolog(log_models=False, log_datasets=False, silent=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0),
    )
    study.optimize(lambda trial: _objective(trial, folds), n_trials=trials)
    mlflow.xgboost.autolog(disable=True)
    return study


def completed_trials(parent_run_id: str) -> pd.DataFrame:
    """Returns the finished child runs of a study with their value, best first, found by `search_runs`."""
    return mlflow.search_runs(
        filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}' and metrics.objective >= 0",
        order_by=["metrics.objective DESC", "tags.`optuna.trial_number` ASC"],
        search_all_experiments=True,
    )


def settings_of(trial_run: pd.Series) -> dict:
    """Reads a trial's settings back from its run's parameters."""
    return {
        name: kind(trial_run[f"params.trial_{name}"])
        for name, kind in _SETTINGS.items()
    }


def best_by_weighting(trials: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Returns the best trial's value, average precision and CP@k among the finished trials of each weighting."""
    out = {}
    for name in _WEIGHTINGS:
        rows = trials[trials["params.trial_weighting"] == name]
        if len(rows):
            best = rows.iloc[0]
            out[name] = {
                "objective": float(best["metrics.objective"]),
                "ap_mean": float(best["metrics.ap_mean"]),
                "cp_at_k_mean": float(best["metrics.cp_at_k_mean"]),
            }
        else:
            out[name] = {
                "objective": float("nan"),
                "ap_mean": float("nan"),
                "cp_at_k_mean": float("nan"),
            }
    return out
