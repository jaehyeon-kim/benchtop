"""Prints what the training runs show, read back from MLflow and Iceberg.

python -m ccfraud.training.shows

It reads the champion's run and the newest run trained with shuffled labels, and checks that no label
that arrived after the cutoff is in the set, that the set holds nothing from the delay block, that a
blocked card has no transaction after its block, that
an unseen category is encoded as infrequent, the average precision and CP@k with and without the
dropped features, the weighting that wins, the prequential estimate of each version next to its
score on the week it scored, the Brier score before and after calibration, that the shuffled-label
model failed the gate, and that the version resolves to the feature service. It exits with 1 when a
check fails.
"""

import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ccfraud.core import config
from ccfraud.core.metrics import card_precision_at_k
from ccfraud.feature import transforms
from ccfraud.feedback import known
from ccfraud.serving import alerts
from ccfraud.stores import feature_store, iceberg
from ccfraud.training import blocks, bundle, registry
from ccfraud.training.artifacts import SET_KEYS


def _set_keys(run_id: str) -> pd.DataFrame:
    """Returns the transaction ids, event days, read times and labels that a run logged for its set."""
    return pd.read_parquet(
        mlflow.artifacts.download_artifacts(f"runs:/{run_id}/{SET_KEYS}")
    )


def _late_labels(run_id: str, cutoff_millis: int) -> tuple[int, int]:
    """Returns how many fraud labels in the run's set rest on feedback after the cutoff, and how many such feedback rows exist.

    The first number must be 0. The second shows that the check has something to find.
    """
    keys = _set_keys(run_id)
    feedback = known.fraud_feedback(
        iceberg.read("disputes", columns=("txn_id", "card_id", "dispute_time_millis")),
        iceberg.read(
            "investigations",
            columns=("txn_id", "card_id", "investigated_at_millis", "outcome"),
        ),
    )
    late = feedback[feedback["known_at_millis"] > cutoff_millis]
    frauds = keys[keys["label"] == 1]
    return int(frauds["txn_id"].isin(late["txn_id"]).sum()), len(late)


def _delay_rows(run_id: str, cutoff_day: int) -> int:
    """Returns how many rows of the run's set are from the delay block or later."""
    keys = _set_keys(run_id)
    return int((keys["day"] >= blocks.final_end_day(cutoff_day)).sum())


def _rows_after_block(run_id: str, cutoff_millis: int) -> int:
    """Returns how many rows of the run's set arrived while their card was blocked."""
    keys = _set_keys(run_id).merge(
        iceberg.read("transactions", columns=("txn_id", "ingest_time")),
        on="txn_id",
    )
    placed = iceberg.read("blocks", columns=("card_id", "blocked_at_millis"))
    keys["ingest_time_millis"] = transforms.epoch_millis(
        pd.to_datetime(keys["ingest_time"], utc=True)
    )
    return int(
        known.in_block(keys, placed[placed["blocked_at_millis"] <= cutoff_millis]).sum()
    )


def _infrequent_code(run_id: str) -> int:
    """Returns the `infrequent` indicator the run's encoder gives a category it never saw."""
    encoder, saved = bundle.load_parts(run_id)
    row = pd.DataFrame([{name: 0 for name in saved["encoder_input"]}])
    row["category"] = "Casino"
    return int(encoder.transform(row)["category_infrequent_sklearn"].iloc[0])


def _newest_worse_run() -> pd.Series | None:
    """Returns the newest finished run trained with shuffled labels, or None."""
    runs = mlflow.search_runs(
        filter_string="params.worse = 'True' and attributes.status = 'FINISHED'",
        search_all_experiments=True,
        order_by=["start_time DESC"],
    )
    return runs.iloc[0] if len(runs) else None


def _check_set(run_id: str, cutoff_day: int) -> int:
    """Prints what the run's training set holds that it must not, and returns how many checks failed.

    Args:
        run_id: The champion's run.
        cutoff_day: The run's cutoff day.
    """
    cutoff_millis = config.START_MS + cutoff_day * config.DAY_MS
    inside, existing = _late_labels(run_id, cutoff_millis)
    print(
        f"feedback after the cutoff (day {cutoff_day}): {existing} rows exist, {inside} fraud labels rest on it"
    )
    delayed = _delay_rows(run_id, cutoff_day)
    print(f"rows from the delay block or later: {delayed}")
    declined = _rows_after_block(run_id, cutoff_millis)
    print(f"rows of a blocked card after its block: {declined}")
    code = _infrequent_code(run_id)
    print(f"an unseen category 'Casino' sets the infrequent column to {code}")
    return sum([inside != 0, delayed != 0, declined != 0, code != 1])


def _check_metrics(run: mlflow.entities.Run) -> int:
    """Prints the run's measures and returns 1 when calibration did not lower the champion's Brier score.

    It also reports the registered versions where calibration did not lower it.

    Args:
        run: The champion's run.
    """
    metrics = run.data.metrics
    print(
        f"gate block: AP {metrics['ap_gate_block']:.3f} and CP@k {metrics['cp_at_k_gate_block']:.3f} with"
        f" {run.data.params['kept_features']} features; dropped {run.data.params['dropped_features']}"
    )
    print(
        f"gate block with every feature: AP {metrics['ap_gate_block_all_features']:.3f} and"
        f" CP@k {metrics['cp_at_k_gate_block_all_features']:.3f}"
    )
    print(
        f"prequential over {run.data.params['folds']} folds: AP {metrics['prequential_ap_mean']:.3f}"
        f" (std {metrics['prequential_ap_std']:.3f}), CP@k {metrics['prequential_cp_at_k_mean']:.3f}"
        f" (std {metrics['prequential_cp_at_k_std']:.3f})"
    )
    print(
        f"best value by weighting: none {metrics['best_objective_none']:.3f},"
        f" balanced {metrics['best_objective_balanced']:.3f}; the best trial used"
        f" {mlflow.get_run(run.data.tags['ccfraud.best_trial_run_id']).data.params['trial_weighting']}"
    )
    print(
        f"Brier score on the last days of the validation block: {metrics['brier_raw']:.4f} before calibration,"
        f" {metrics['brier_calibrated']:.4f} after"
    )
    _report_calibration()
    return int(metrics["brier_calibrated"] >= metrics["brier_raw"])


def calibration_changes(versions: list[tuple[str, float, float]]) -> list[str]:
    """Returns the versions whose Brier score did not fall after calibration, as text with both values.

    Args:
        versions: Each registered version with its Brier score before and after calibration.
    """
    return [
        f"version {version} ({raw:.4f} to {calibrated:.4f})"
        for version, raw, calibrated in versions
        if calibrated >= raw
    ]


def _report_calibration() -> None:
    """Prints the versions of the registered model where calibration did not lower the Brier score."""
    measured = []
    for version in registry.client().search_model_versions(
        f"name='{config.MODEL_NAME}'"
    ):
        metrics = mlflow.get_run(version.run_id).data.metrics
        if "brier_raw" in metrics:
            measured.append(
                (
                    str(version.version),
                    metrics["brier_raw"],
                    metrics["brier_calibrated"],
                )
            )
    worse = calibration_changes(measured)
    print(
        f"calibration lowered the Brier score in {len(measured) - len(worse)} of"
        f" {len(measured)} versions"
        + (f"; it did not in {', '.join(worse)}" if worse else "")
    )


def following_block_score(
    scores: pd.DataFrame,
    truth: pd.DataFrame,
    version: str,
    first_day: int,
    end_day: int,
) -> tuple[float, float, int]:
    """Returns the average precision and CP@k of a version on the days it scored, and the days it scored.

    The version's score is the champion's `model_score` where it was the champion and the
    `challenger_score` where it was the challenger. The labels are the simulation's ground truth,
    which only an evaluation reads.

    Args:
        scores: The `scores` table.
        truth: The `ground_truth` table, with `txn_id` and `is_fraud`.
        version: The registered model version.
        first_day: The first day of the block.
        end_day: The day after the block's last.

    Returns:
        The two measures, and how many days of the block the version scored.
    """
    day = alerts.day_of(scores["timestamp"])
    own = np.where(
        scores["champion_version"] == version,
        scores["model_score"],
        np.where(
            scores["challenger_version"] == version, scores["challenger_score"], np.nan
        ),
    )
    rows = scores.assign(day=day, score=own)
    rows = rows[
        (rows["decision"] == "scored")
        & (rows["day"] >= first_day)
        & (rows["day"] < end_day)
        & rows["score"].notna()
    ].merge(truth[["txn_id", "is_fraud"]], on="txn_id")
    if rows.empty or not rows["is_fraud"].any():
        return float("nan"), float("nan"), 0
    return (
        float(average_precision_score(rows["is_fraud"], rows["score"])),
        card_precision_at_k(rows, config.CARDS_PER_DAY),
        int(rows["day"].nunique()),
    )


def _check_following_block() -> int:
    """Prints each version's prequential estimate next to its score on the week it scored, and returns 1 when none has a full week."""
    scores = iceberg.read("scores")
    truth = iceberg.read("ground_truth", columns=("txn_id", "is_fraud"))
    shown = 0
    for version in registry.client().search_model_versions(
        f"name='{config.MODEL_NAME}'"
    ):
        run = mlflow.get_run(version.run_id)
        if "prequential_ap_mean" not in run.data.metrics:
            continue
        cutoff = int(run.data.params["cutoff_day"])
        ap, cp, days = following_block_score(
            scores, truth, str(version.version), cutoff, cutoff + 7
        )
        if days < 7:
            continue
        m = run.data.metrics
        shown += 1
        print(
            f"version {version.version} (cutoff {cutoff}): prequential AP"
            f" {m['prequential_ap_mean']:.3f} (std {m['prequential_ap_std']:.3f}), CP@k"
            f" {m['prequential_cp_at_k_mean']:.3f} (std {m['prequential_cp_at_k_std']:.3f});"
            f" the week it scored: AP {ap:.3f}, CP@k {cp:.3f}"
        )
    if not shown:
        print("no version has scored a full week yet")
    return int(not shown)


def _check_shuffled() -> int:
    """Prints the shuffled-label model's gate result and returns 1 unless it failed the gate."""
    worse = _newest_worse_run()
    if worse is None:
        print("no run was trained with shuffled labels")
        return 1
    versions = registry.client().search_model_versions(f"run_id = '{worse['run_id']}'")
    status = versions[0].tags.get("validation_status") if versions else None
    print(
        f"shuffled-label model: AP {worse['metrics.ap_gate_block']:.3f}, gate {status}"
    )
    return int(status != "failed")


def _check_resolve(version: str) -> int:
    """Prints the feature service that a model version resolves to and returns 1 when it is the wrong one.

    Args:
        version: The champion's version.
    """
    resolved = feature_store.get_store().mlflow.resolve_features(
        f"models:/{config.MODEL_NAME}/{version}"
    )
    print(f"resolve_features for version {version}: {resolved}")
    return int(resolved != config.FEATURE_SERVICE)


def main() -> int:
    """Prints each check and returns the number that failed."""
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    champion = registry.alias_version(config.CHAMPION_ALIAS)
    if champion is None:
        print("no champion is registered")
        return 1
    run = mlflow.get_run(champion.run_id)
    failed = (
        _check_set(champion.run_id, int(run.data.params["cutoff_day"]))
        + _check_metrics(run)
        + _check_following_block()
        + _check_shuffled()
        + _check_resolve(champion.version)
    )
    print("FAILED" if failed else "all checks passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
