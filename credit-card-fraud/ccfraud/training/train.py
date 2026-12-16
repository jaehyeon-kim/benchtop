"""Trains, evaluates and registers the fraud model.

    python -m ccfraud.training.train --cutoff-day 28      # the model that scores week 4
    python -m ccfraud.training.train --cutoff-day 28 --worse   # labels shuffled, fails the gate

The cutoff is the start of the week the model will score. The training set is the weekly blocks before
the delay block, labelled by the feedback known at the cutoff (`ccfraud.training.blocks`). Prequential
validation holds out the newest block with feedback and moves one block into the past for each further
fold. The Optuna study (`ccfraud.training.tune`) chooses the settings on the folds. The model that
goes into the registry is trained on all the training blocks with those settings. Its calibrator is
fitted on the folds' out-of-fold scores, each scored by a model that had not seen the block, which is
what the registered model faces on the week it scores. The gate evaluates the first fold's model, which
has not seen its validation block, against the champion's settings fitted on the same training block,
both on true training labels even for a run with shuffled labels.

A version that passes the gate becomes the `challenger`, and also the `champion` when there is none yet
or when `promote` is set. A challenger that is not the champion waits for the shadow test
(`ccfraud.training.shadow`). A version that fails the gate gets no alias.

A second run with the same cutoff and flags, and the same training set and feedback known at the
cutoff, finds the finished run and registers nothing again. Tables that only gained later days do not
change the key.
"""

import argparse
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models.evaluation import EvaluationResult
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from ccfraud.core import config
from ccfraud.feedback import known
from ccfraud.serving import model as serving
from ccfraud.stores import feature_store
from ccfraud.training import (
    artifacts,
    blocks,
    bundle,
    calibrate,
    dataset,
    evaluate,
    foldset,
    preprocess,
    registry,
    tune,
)
from ccfraud.training.card import model_card
from ccfraud.training.models import AlreadyTrained, Spec, Trained
from ccfraud.training.scorer import Scorer

_MIN_FRAUDS = 5
# A study for the model that must fail the gate needs no search: its labels are shuffled.
_WORSE_TRIALS = 5
_REGISTERED_TAG = "ccfraud.registered"
# The last days of the validation block that check the calibration: the calibrator is fitted on the
# earlier days.
_CHECK_DAYS = 3


class _Brier(NamedTuple):
    raw: float
    calibrated: float


@dataclass(frozen=True)
class _Tuned:
    settings: dict
    by_weighting: dict


@dataclass(frozen=True)
class _Prequential:
    ap: list[float]
    cp: list[float]


@dataclass(frozen=True)
class _Calibration:
    calibrator: IsotonicRegression
    brier: _Brier
    out_of_fold: np.ndarray


@dataclass(frozen=True)
class _Final:
    rows: pd.DataFrame
    label: pd.Series
    fitted: foldset.Encoded


@dataclass(frozen=True)
class _Gated:
    ap: float
    cp_at_k: float
    all_features: tune.FoldScore
    verdict: evaluate.Verdict


def run_key(spec: Spec, tset: dataset.TrainingSet) -> str:
    """Returns a short hash of everything that decides a run's result.

    That is the cutoff, the flags, the transactions of the training set, the feedback that had
    arrived by the cutoff, and the served model's code. A table that only gained later days changes
    none of them.

    Args:
        spec: What to train.
        tset: The training set as the tables stood at the cutoff.
    """
    feedback = known.known_by(tset.feedback, tset.cutoff_millis)
    rows = hashlib.sha1("\n".join(sorted(tset.frame["txn_id"])).encode()).hexdigest()
    arrived = hashlib.sha1(
        feedback.sort_values("txn_id").to_csv(index=False).encode()
    ).hexdigest()
    # The served model's code and signature, and the choices of the features and the search, decide
    # what the run registers.
    code = hashlib.sha1(
        b"".join(
            Path(str(module.__file__)).read_bytes()
            for module in (serving, bundle, preprocess, tune)
        )
    ).hexdigest()
    text = json.dumps(
        [spec.cutoff_day, spec.worse, spec.trials, rows, arrived, code],
        sort_keys=True,
    )
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _finished_run(key: str) -> pd.Series | None:
    """Returns the registered run with a key, or None when there is none."""
    runs = mlflow.search_runs(
        filter_string=(
            f"tags.`ccfraud.run_key` = '{key}' and tags.`{_REGISTERED_TAG}` = 'true'"
        ),
        search_all_experiments=True,
    )
    return runs.iloc[0] if len(runs) else None


def _held_out_brier(raw: np.ndarray, label: pd.Series, day: pd.Series) -> _Brier:
    """Returns the Brier score before and after calibration, on the last days of a block.

    The calibrator is fitted on the earlier days, so the score after is on rows it has not seen.

    Args:
        raw: The booster's probabilities for the block.
        label: The block's labels.
        day: The event day of each row.
    """
    last = (day >= day.max() - _CHECK_DAYS + 1).to_numpy()
    calibrator = calibrate.fit_calibrator(raw[~last], label[~last])
    return _Brier(
        float(brier_score_loss(label[last], raw[last])),
        float(brier_score_loss(label[last], calibrator.predict(raw[last]))),
    )


def _gate_scorer(
    newest: foldset.Fold, settings: dict, y_train: pd.Series
) -> tuple[xgb.Booster, str]:
    """Fits a model on the newest fold's training block, logs it as `gate_scorer` in the active run, and returns its booster and model URI.

    The gate ranks by the booster's probability, which is what CP@k and average precision need, so
    the model is logged without a calibrator (an identity one).

    Args:
        newest: The newest prequential fold.
        settings: The booster's settings.
        y_train: The labels to fit on.
    """
    booster = tune.fit(settings, (newest.data.x_train, y_train))
    info = mlflow.sklearn.log_model(
        Scorer(booster, calibrate.identity(), newest.fitted.kept),
        "gate_scorer",
        serialization_format="cloudpickle",
    )
    return booster, info.model_uri


def _champion_result(
    newest: foldset.Fold, labels: pd.Series, cards: pd.DataFrame
) -> EvaluationResult | None:
    """Evaluates the champion's settings on the gate block, or returns None when there is no champion.

    The champion's own model was trained on weeks that the gate block's fold keeps out, so it is not
    comparable with the gate model. The comparison is of settings: the champion's settings are fitted on
    the same training block as the candidate's, with its true labels, and evaluated on the same rows.

    Args:
        newest: The newest prequential fold.
        labels: The gate block's labels.
        cards: The gate block's `day` and `card_id`.
    """
    champion = registry.alias_version(config.CHAMPION_ALIAS)
    if champion is None:
        return None
    settings = bundle.load_parts(champion.run_id).saved["settings"]
    booster = tune.fit(settings, (newest.data.x_train, newest.true_y_train))
    score = tune.score_block(booster, newest.data.x_valid, labels, cards)
    return evaluate.result(score.ap, score.cp_at_k)


def _tune(folds: list[foldset.Fold], spec: Spec, run_id: str) -> _Tuned:
    """Runs the Optuna study on the folds, logs what it found, and returns the best settings.

    Args:
        folds: The prequential folds.
        spec: What to train.
        run_id: The active run, which holds the trials as child runs.
    """
    study = tune.run_study(
        [fold.data for fold in folds], _WORSE_TRIALS if spec.worse else spec.trials
    )
    ranked = tune.completed_trials(run_id)
    best = ranked.iloc[0]
    mlflow.set_tags(
        {
            "ccfraud.best_trial_run_id": best["run_id"],
            "ccfraud.best_trial_number": str(best["tags.optuna.trial_number"]),
        }
    )
    by_weighting = tune.best_by_weighting(ranked)
    for name, found in by_weighting.items():
        mlflow.log_metrics({f"best_{key}_{name}": v for key, v in found.items()})
    pruned = sum(trial.state.name == "PRUNED" for trial in study.trials)
    mlflow.log_metrics(
        {"trials_finished": float(len(ranked)), "trials_pruned": float(pruned)}
    )
    return _Tuned(tune.settings_of(best), by_weighting)


def _prequential(folds: list[foldset.Fold], settings: dict) -> _Prequential:
    """Scores the chosen settings on every fold and logs the mean and spread of each measure.

    Args:
        folds: The prequential folds.
        settings: The best trial's settings.
    """
    scores = [tune.score_fold(settings, fold.data) for fold in folds]
    ap = [score.ap for score in scores]
    cp = [score.cp_at_k for score in scores]
    mlflow.log_metrics(
        {
            "prequential_ap_mean": float(np.mean(ap)),
            "prequential_ap_std": float(np.std(ap)),
            "prequential_cp_at_k_mean": float(np.mean(cp)),
            "prequential_cp_at_k_std": float(np.std(cp)),
        }
    )
    return _Prequential(ap, cp)


def _calibrated(folds: list[foldset.Fold], settings: dict) -> _Calibration:
    """Fits the calibrator on the folds' out-of-fold scores, and logs the Brier score on held-out days.

    Each fold's model scores its own validation block, which it has not seen, as the registered model
    will score the week after its cutoff. The scores of all the folds are pooled, so the newest
    folds come first and the last days of the newest block are the held-out days that the Brier score
    is measured on.

    Args:
        folds: The prequential folds, the newest first.
        settings: The best trial's settings.
    """
    raw, label, day = [], [], []
    for fold in folds:
        booster = tune.fit(settings, (fold.data.x_train, fold.data.y_train))
        raw.append(serving.probability(booster, fold.data.x_valid))
        label.append(fold.data.y_valid.reset_index(drop=True))
        day.append(fold.data.cards["day"].reset_index(drop=True))
    scores = np.concatenate(raw)
    labels = pd.concat(label, ignore_index=True)
    days = pd.concat(day, ignore_index=True)
    brier = _held_out_brier(scores, labels, days)
    mlflow.log_metrics({"brier_raw": brier.raw, "brier_calibrated": brier.calibrated})
    calibrator = calibrate.fit_calibrator(scores, labels)
    return _Calibration(calibrator, brier, calibrator.predict(scores))


def _kept_inputs(inputs: list[str], kept: list[str]) -> list[str]:
    """Returns the inputs that have an encoded column among the kept ones, such as `category` for `category_Fuel`.

    Args:
        inputs: The model's raw input names.
        kept: The encoded columns that the feature selection kept.
    """
    return [
        name
        for name in inputs
        if any(column == name or column.startswith(f"{name}_") for column in kept)
    ]


def _log_final_model(
    tset: dataset.TrainingSet,
    spec: Spec,
    settings: dict,
    calibration: _Calibration,
) -> _Final:
    """Trains the model that is registered on every training block, and logs it with its reference data.

    Args:
        tset: The training set.
        spec: What to train.
        settings: The best trial's settings.
        calibration: The calibrator, fitted on the newest validation block.
    """
    features = dataset.feature_columns(tset.frame)
    columns = dataset.model_columns(features)
    rows = tset.days(0, blocks.final_end_day(spec.cutoff_day))
    label = tset.labels(rows)
    artifacts.log_set_keys(rows, label)
    fitted = foldset.encode_block(rows, label, columns)
    mlflow.log_dict(fitted.information.to_dict(), "mutual_information.json")
    mlflow.log_params(
        {"kept_features": len(fitted.kept), "dropped_features": str(fitted.dropped)}
    )
    booster = tune.fit(
        settings, (fitted.x, foldset.shuffled(label) if spec.worse else label)
    )
    bundle.log_bundle(
        fitted.encoder,
        booster,
        calibration.calibrator,
        settings,
        bundle.Columns(features, columns, fitted.kept),
    )
    checked = pd.concat(
        [
            tset.days(f.valid_start_day, f.valid_end_day)
            for f in blocks.folds(spec.cutoff_day)
        ]
    )
    artifacts.log_reference(
        checked.assign(**{config.LABEL: tset.labels(checked)}),
        _kept_inputs(["amount", "card_present", *features], fitted.kept),
        calibration.out_of_fold,
    )
    return _Final(rows, label, fitted)


def _gate(
    tset: dataset.TrainingSet,
    spec: Spec,
    newest: foldset.Fold,
    gate_uri: str,
    settings: dict,
    booster: xgb.Booster,
) -> _Gated:
    """Evaluates the gate model and the champion's settings on the newest validation block and applies the gate.

    Args:
        tset: The training set.
        spec: What to train.
        newest: The newest prequential fold.
        gate_uri: The model URI of the logged gate model.
        settings: The best trial's settings, for the measure with every feature.
        booster: The gate model, trained on the newest fold's training block.
    """
    fold = blocks.folds(spec.cutoff_day)[0]
    rows = tset.days(fold.valid_start_day, fold.valid_end_day)
    labels = tset.labels(rows)
    score = tune.score_block(
        booster, newest.data.x_valid, labels, rows[["day", "card_id"]]
    )
    candidate = evaluate.result(score.ap, score.cp_at_k)
    evaluate.explain(gate_uri, newest.data.x_valid, labels)
    champion = _champion_result(newest, labels, rows[["day", "card_id"]])
    columns = dataset.model_columns(dataset.feature_columns(tset.frame))
    with_all = tune.score_block(
        tune.fit(settings, (newest.fitted.full, newest.data.y_train)),
        foldset.encode_all(rows, newest.fitted, columns),
        labels,
        rows[["day", "card_id"]],
    )
    return _Gated(
        candidate.metrics[evaluate.AP],
        candidate.metrics[evaluate.CP],
        with_all,
        evaluate.gate(candidate, champion),
    )


def _check_blocks(folds: list[foldset.Fold]) -> None:
    """Raises when a prequential block has too few frauds to measure anything.

    Raises:
        ValueError: When a training or validation block has fewer than `_MIN_FRAUDS` frauds.
    """
    for fold in folds:
        if (
            fold.data.y_train.sum() < _MIN_FRAUDS
            or fold.data.y_valid.sum() < _MIN_FRAUDS
        ):
            raise ValueError(f"a prequential block has fewer than {_MIN_FRAUDS} frauds")


def _fit_and_register(
    store, tset: dataset.TrainingSet, spec: Spec, snapshots: dict[str, int]
) -> Trained:
    """Runs the study, fits, calibrates, evaluates and registers inside the active run.

    Args:
        store: The Feast feature store, whose MLflow integration registers the model.
        tset: The training set with its features.
        spec: What to train.
        snapshots: The Iceberg snapshots that were read.
    """
    run_id = mlflow.active_run().info.run_id
    columns = dataset.model_columns(dataset.feature_columns(tset.frame))
    folds = [
        foldset.fold_data(tset, fold, columns, spec.worse)
        for fold in blocks.folds(spec.cutoff_day)
    ]
    _check_blocks(folds)
    mlflow.log_param("folds", len(folds))
    tuned = _tune(folds, spec, run_id)
    prequential = _prequential(folds, tuned.settings)
    calibration = _calibrated(folds, tuned.settings)
    booster, gate_uri = _gate_scorer(folds[0], tuned.settings, folds[0].data.y_train)
    final = _log_final_model(tset, spec, tuned.settings, calibration)
    gated = _gate(tset, spec, folds[0], gate_uri, tuned.settings, booster)
    mlflow.log_metrics(
        {
            "ap_gate_block": gated.ap,
            "cp_at_k_gate_block": gated.cp_at_k,
            "ap_gate_block_all_features": gated.all_features.ap,
            "cp_at_k_gate_block_all_features": gated.all_features.cp_at_k,
        }
    )
    trained = Trained(
        run_id=run_id,
        version="",
        cutoff_day=spec.cutoff_day,
        last_block=blocks.week_of(spec.cutoff_day) - 2,
        rows=len(final.rows),
        frauds=int(final.label.sum()),
        snapshots=snapshots,
        kept=final.fitted.kept,
        dropped=final.fitted.dropped,
        settings=tuned.settings,
        by_weighting=tuned.by_weighting,
        fold_ap=prequential.ap,
        fold_cp=prequential.cp,
        ap=gated.ap,
        cp_at_k=gated.cp_at_k,
        ap_all_features=gated.all_features.ap,
        cp_all_features=gated.all_features.cp_at_k,
        brier_raw=calibration.brier.raw,
        brier_calibrated=calibration.brier.calibrated,
        passed=gated.verdict.passed,
        reason=gated.verdict.reason,
    )
    card = model_card(trained)
    mlflow.log_text(card, "model_card.md")
    version = store.mlflow.register_model(f"runs:/{run_id}/model", config.MODEL_NAME)
    registry.finish_registration(
        version, trained.passed, trained.reason, card, spec.promote
    )
    return dataclasses.replace(trained, version=str(version.version))


def train(spec: Spec) -> Trained | AlreadyTrained:
    """Runs the whole pipeline and returns what the run found, or the earlier run that did the same.

    Args:
        spec: What to train.

    Raises:
        ValueError: When a block has fewer than `_MIN_FRAUDS` frauds, or the cutoff leaves no fold.
        RuntimeError: When an Iceberg table changed while the features were read.
    """
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    store = feature_store.get_store()
    before = dataset.snapshot_ids()
    tset = dataset.entity_frame(spec.cutoff_day, before)
    key = run_key(spec, tset)
    done = _finished_run(key)
    if done is not None:
        # After a replay reset the aliases are gone, and the earlier run's version takes them again.
        registry.restore_aliases(done["run_id"])
        return AlreadyTrained(done["run_id"])

    with store.mlflow.start_run(
        run_name=f"train-day{spec.cutoff_day}{'-worse' if spec.worse else ''}",
        tags={"ccfraud.run_key": key, "ccfraud.cutoff_day": str(spec.cutoff_day)},
    ) as run:
        frame = dataset.read_features(store, tset.frame)
        if dataset.snapshot_ids() != before:
            raise RuntimeError("an Iceberg table changed while the features were read")
        tset = dataclasses.replace(tset, frame=frame)
        artifacts.tag_snapshots(before, run.info.run_id)
        mlflow.log_params({f"snapshot_{k}": v for k, v in before.items()})
        mlflow.log_params({"cutoff_day": spec.cutoff_day, "worse": spec.worse})
        store.mlflow.log_training_dataset(frame, "training_set")
        trained = _fit_and_register(store, tset, spec, before)
        mlflow.set_tag(_REGISTERED_TAG, "true")
    return trained


def main() -> None:
    """Parses the command line, trains, and prints what the run found."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cutoff-day", required=True, type=int)
    parser.add_argument("--worse", action="store_true")
    parser.add_argument("--trials", type=int, default=tune.TRIALS)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    result = train(Spec(args.cutoff_day, args.worse, args.trials, args.promote))
    if isinstance(result, AlreadyTrained):
        print(f"already trained: run {result.run_id}, nothing registered")
        return
    for name, value in dataclasses.asdict(result).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
