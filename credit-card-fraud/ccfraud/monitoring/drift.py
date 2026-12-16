"""Daily data and prediction drift pushed to Evidently, and the day's CP@k and average precision from the feedback that has arrived.

    python -m ccfraud.monitoring.drift --day 40      # one scored day
    python -m ccfraud.monitoring.drift               # every scored day

The `ccfraud_drift` DAG runs `report_day` for each day. A day's drift report compares the features and
the scores of its transactions with the training period of the model that scored them, which the
training run logged as `reference.parquet`. The day's quality is the Handbook's card precision at k
and the average precision, from the feedback that had arrived by the `as_of` time, which is what the
system can see. The same measures from `ground_truth` are stored beside them, so the gap between what
the feedback shows and what happened is visible. The recall is the share of the day's fraud cards that
are among the k alerted cards.

The scored rows leave out the transactions the client declined, so the cards the system blocked are
already out of a day's CP@k and recall.

A second run for the same day and `as_of` time reuses the Evidently report of the first, because
Evidently's remote workspace cannot delete a report, and replaces the day's row in `drift_days`.
"""

import argparse
import json
from datetime import datetime, timezone

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import RemoteWorkspace
from pyiceberg.expressions import And, EqualTo
from sklearn.metrics import average_precision_score

from ccfraud.core import config, metrics
from ccfraud.feedback import daily, known
from ccfraud.serving import alerts
from ccfraud.stores import iceberg
from ccfraud.training import registry

# A day is flagged when at least this share of the stable columns drifted.
DRIFT_SHARE = 0.25
# The columns whose distribution does not depend on how much history the system holds: the request
# and its distance from the card's last purchase. The windows, the merchant rates and the profiles
# grow or change as the history fills, and the score of a day differs from the out-of-fold scores of
# the reference on every day, so none of these is compared for the flag. The share of these columns
# that drifted stays under `DRIFT_SHARE` on every day of the 70 in a run with seed 42, so no day is
# flagged. The stored report compares every column.
STABLE_COLUMNS = [
    "amount",
    "card_present",
    "amount_ratio",
    "is_night",
    "distance_km",
]
_REFERENCE = "reference.parquet"
_CATEGORICAL = ["category", "card_present"]


def expand(scores: pd.DataFrame) -> pd.DataFrame:
    """Returns the scored transactions with each one's logged features as columns, and the model score as `score`."""
    scored = scores[
        (scores["decision"] == "scored") & scores["model_score"].notna()
    ].reset_index(drop=True)
    features = pd.DataFrame([json.loads(text) for text in scored["features"]])
    out = pd.concat(
        [
            scored.drop(columns=["features"]),
            features.drop(columns=["amount"], errors="ignore"),
        ],
        axis=1,
    )
    out["score"] = out["model_score"]
    return out


def _reference_for(version: str) -> pd.DataFrame:
    """Returns the training period of a model version: the features, scores and labels of its training run."""
    run_id = registry.client().get_model_version(config.MODEL_NAME, version).run_id
    path = mlflow.artifacts.download_artifacts(
        f"runs:/{run_id}/{_REFERENCE}", tracking_uri=config.MLFLOW_URI
    )
    return pd.read_parquet(path)


def _definition(columns: list[str]) -> DataDefinition:
    """Returns the data definition: the score and the numeric features as numbers, the others as categories."""
    names = pd.Index(columns)
    categorical = names[names.isin(_CATEGORICAL)]
    numeric = names[~names.isin(_CATEGORICAL)]
    return DataDefinition(
        numerical_columns=list(numeric), categorical_columns=list(categorical)
    )


def _drifted_share(snapshot) -> float:
    """Returns the share of compared columns that drifted, from a data drift report.

    Raises:
        KeyError: When the report has no drifted-columns metric.
    """
    for entry in snapshot.dict()["metrics"]:
        if entry["metric_name"].startswith("DriftedColumnsCount"):
            return float(entry["value"]["share"])
    raise KeyError("DriftedColumnsCount")


def drift_report(current: pd.DataFrame, reference: pd.DataFrame, when: datetime):
    """Returns the data and prediction drift report of a day against the reference, and the share of stable columns that drifted.

    Args:
        current: The day's rows.
        reference: The training period's rows.
        when: The time the report is for.
    """
    columns = list(current.columns.intersection(reference.columns, sort=False))
    report = _run_report(current, reference, columns, when)
    stable = [name for name in STABLE_COLUMNS if name in columns]
    return report, _drifted_share(_run_report(current, reference, stable, when))


def _run_report(
    current: pd.DataFrame, reference: pd.DataFrame, columns: list[str], when: datetime
):
    """Returns Evidently's data drift report of some columns of a day against the reference."""
    spec = _definition(columns)
    return Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current[columns], data_definition=spec),
        Dataset.from_pandas(reference[columns], data_definition=spec),
        timestamp=when,
        name="Data and prediction drift",
    )


def day_quality(
    today: pd.DataFrame,
    fraud: pd.Series,
    k: int,
) -> dict[str, float | None]:
    """Returns a day's CP@k, average precision and recall for one source of labels.

    Args:
        today: The day's scored transactions, with `day`, `card_id` and `risk`.
        fraud: Each transaction's label from the source, in the same order.
        k: The cards investigators check a day.
    """
    frame = today.assign(score=today["risk"], is_fraud=fraud.to_numpy())
    return {
        "cp_at_k": metrics.card_precision_at_k(frame, k),
        "ap": float(average_precision_score(fraud, today["risk"]))
        if fraud.any()
        else None,
        "recall": metrics.alert_recall(frame, k),
    }


def _workspace(url: str):
    """Returns the Evidently workspace and the project of this model, created when it is missing."""
    ws = RemoteWorkspace(url)
    found = ws.search_project(config.EVIDENTLY_PROJECT)
    project = found[0] if found else ws.create_project(config.EVIDENTLY_PROJECT)
    return ws, project


def _previous_drift(day: int) -> dict | None:
    """Returns the drift columns that an earlier run stored for the day, at any as-of time, or None.

    The drift report compares the day's rows with the training period, so it does not depend on
    the as-of time. Evidently's remote workspace cannot delete a report, so a second run for the
    day, with the same or another as-of time, reuses the stored one.

    Args:
        day: The day, counted from 0 at the start of the data.
    """
    rows = iceberg.read(
        "drift_days",
        f"day = {day}",
        ("drifted_share", "drift_flagged", "drift_report"),
    )
    rows = rows[rows["drift_report"].notna()]
    return None if rows.empty else rows.iloc[0].to_dict()


def _quality_row(scored: pd.DataFrame, day: int, as_of_ms: int) -> dict:
    """Returns the `drift_days` row of a day without its drift columns: its quality from two sources of labels.

    The feedback known at `as_of_ms` gives one set of labels. `ground_truth` gives the other, which only
    this evaluation reads.

    Args:
        scored: The day's scored transactions.
        day: The day, counted from 0 at the start of the data.
        as_of_ms: Feedback that arrived after this time, in epoch milliseconds, is not used.
    """
    feedback = daily.feedback_until(as_of_ms)
    truth = iceberg.read("ground_truth", columns=("txn_id", "is_fraud"))
    truth_label = scored[["txn_id"]].merge(truth, on="txn_id", how="left")["is_fraud"]
    from_feedback = day_quality(
        scored, known.label(scored, feedback, as_of_ms), config.CARDS_PER_DAY
    )
    from_truth = day_quality(scored, truth_label, config.CARDS_PER_DAY)
    versions = scored["champion_version"].dropna()
    return {
        "timestamp": datetime.now(timezone.utc).replace(tzinfo=None),
        "day": day,
        "as_of_millis": as_of_ms,
        "champion_version": None if versions.empty else str(versions.mode().iloc[0]),
        "rows": len(scored),
        "drifted_share": None,
        "drift_flagged": None,
        "cp_at_k_feedback": from_feedback["cp_at_k"],
        "ap_feedback": from_feedback["ap"],
        "cp_at_k_truth": from_truth["cp_at_k"],
        "ap_truth": from_truth["ap"],
        "recall_feedback": from_feedback["recall"],
        "recall_truth": from_truth["recall"],
        "drift_report": None,
    }


def _add_drift(row: dict, today: pd.DataFrame, evidently_url: str) -> None:
    """Stores the day's Evidently report and adds its columns to the row, or reuses an earlier run's report.

    A day scored by rules alone has no report, because there is no training period to compare with.

    Args:
        row: The day's `drift_days` row, which this fills in.
        today: The day's rows of `scores`.
        evidently_url: The Evidently server.
    """
    if row["champion_version"] is None:
        return
    previous = _previous_drift(row["day"])
    if previous is not None:
        row.update(previous)
        return
    ws, project = _workspace(evidently_url)
    when = datetime.fromtimestamp(daily.day_start(row["day"]) / 1000, tz=timezone.utc)
    drift, share = drift_report(
        expand(today), _reference_for(row["champion_version"]), when
    )
    stored = ws.add_run(project.id, drift)
    row.update(
        drifted_share=share,
        drift_flagged=share >= DRIFT_SHARE,
        drift_report=str(stored.id),
    )


def report_day(
    day: int, as_of_ms: int, evidently_url: str = config.EVIDENTLY_URL
) -> dict:
    """Reports on one day of scores: drift against the training period, and quality from the feedback so far.

    Args:
        day: The day the transactions arrived on, counted from 0 at the start of the data.
        as_of_ms: Feedback that arrived after this time, in epoch milliseconds, is not used.
        evidently_url: The Evidently server.

    Returns:
        The row stored in `drift_days`.

    Raises:
        ValueError: When no transaction arrived and was scored on the day.
    """
    scores = iceberg.read("scores", row_filter="True")
    scores["day"] = alerts.day_of(scores["timestamp"])
    today = scores[scores["day"] == day]
    scored = today[today["decision"] == "scored"]
    if scored.empty:
        raise ValueError(f"no transaction of day {day} was scored")
    row = _quality_row(scored.reset_index(drop=True), day, as_of_ms)
    _add_drift(row, today, evidently_url)
    iceberg.replace(
        "drift_days",
        pd.DataFrame([row]),
        And(EqualTo("day", day), EqualTo("as_of_millis", as_of_ms)),
    )
    return row


def scored_days() -> list[int]:
    """Returns the days that have scored transactions, oldest first."""
    stamps = iceberg.read("scores", columns=("timestamp",))["timestamp"]
    return sorted(int(day) for day in alerts.day_of(stamps).unique())


def as_of_millis(text: str | None, day: int) -> int:
    """Returns an ISO time in UTC as epoch milliseconds, or the end of the day when it is None.

    Args:
        text: An ISO-8601 time in UTC, or None.
        day: The day to end at when the text is None.
    """
    if text is None:
        return daily.day_start(day + 1)
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp() * 1000)


def _text(value: float | None) -> str:
    """Returns a measure to 3 decimals, or `none` when the day has none, such as a recall with no known fraud."""
    return "none" if value is None else f"{value:.3f}"


def main() -> None:
    """Parses the command line and reports on one scored day, or on every scored day."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--day", type=int)
    parser.add_argument("--as-of")
    parser.add_argument("--evidently", default=config.EVIDENTLY_URL)
    args = parser.parse_args()
    for day in [args.day] if args.day is not None else scored_days():
        row = report_day(day, as_of_millis(args.as_of, day), args.evidently)
        print(
            f"day {day}: {row['rows']} rows, drifted {_text(row['drifted_share'])},"
            f" CP@k {_text(row['cp_at_k_feedback'])} from feedback and"
            f" {_text(row['cp_at_k_truth'])} from truth, recall"
            f" {_text(row['recall_feedback'])} and {_text(row['recall_truth'])}"
        )


if __name__ == "__main__":
    main()
