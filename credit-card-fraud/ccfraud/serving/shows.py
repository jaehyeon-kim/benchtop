"""Prints what serving shows, from the running model server, the `scores` table and Grafana.

python -m ccfraud.serving.shows

It checks that a request with no `card_id` is refused, that a rules version the file lacks is
refused, that rescoring the logged features gives the logged model scores and risks, and that
rescoring a transaction of the last scored day with the features read from `feast-serve` gives the
same (the batch views hold the values of the last materialised day, so an earlier day's merchant
rates have moved on), that each declined transaction
has no score and is counted as prevented, that the weeks before the first champion were scored by
rules alone, the share of alerts raised by the rules only, by the model only and by both, that the
p95 latency of each model is in Grafana over the replay, and the shadow test of each challenger
against the champion. It exits with 1 when a check fails.
"""

import json
import sys

import numpy as np
import pandas as pd
import requests

from ccfraud.core import config
from ccfraud.feedback import daily
from ccfraud.serving import alerts, client
from ccfraud.stores import iceberg
from ccfraud.training import shadow

_GRAFANA = "http://127.0.0.1:3004"
_LOGIN = ("user", "password")
_SAMPLE = 200
# A histogram's buckets are counters, and an instant query returns nothing for a series that has
# not been written for 5 minutes, so the quantile is taken over the increase in a range that
# covers the replay.
LATENCY_RANGE = "7d"
P95_QUERY = (
    "histogram_quantile(0.95, sum by (le, model) "
    f"(increase({client.HISTOGRAM}_milliseconds_bucket[{LATENCY_RANGE}])))"
)


def _post(columns: list[str], row: list, params: dict | None = None):
    """Posts one row to the model server and returns the response."""
    body: dict = {"dataframe_split": {"columns": columns, "data": [row]}}
    if params:
        body["params"] = params
    return requests.post(f"{config.SERVE_URL}/invocations", json=body, timeout=60)


def _request_columns(row: pd.Series, with_features: bool) -> tuple[list[str], list]:
    """Returns the columns and values of a request for a scored transaction."""
    columns = [
        "card_id",
        "merchant_id",
        "txn_id",
        "amount",
        "card_present",
        "event_time_millis",
    ]
    values = [
        row["card_id"],
        row["merchant_id"],
        row["txn_id"],
        float(row["amount"]),
        bool(row["card_present"]),
        int(row["event_time_millis"]),
    ]
    if with_features:
        for name, value in json.loads(row["features"]).items():
            columns.append(name)
            values.append(value)
    return columns, values


def _refusals(row: pd.Series) -> tuple[int, int, int]:
    """Returns the status of a request without a `card_id`, one with an empty `card_id` and one with an unknown rules version."""
    columns, values = _request_columns(row, with_features=False)
    cut = columns.index("card_id")
    missing = _post(
        columns[:cut] + columns[cut + 1 :], values[:cut] + values[cut + 1 :]
    )
    empty_values = list(values)
    empty_values[cut] = ""
    empty = _post(columns, empty_values)
    unknown = _post(columns, values, {"rules_version": "999"})
    return missing.status_code, empty.status_code, unknown.status_code


def _rescore(scores: pd.DataFrame, with_features: bool) -> float:
    """Returns the largest difference between the logged scores and the rescored ones.

    Args:
        scores: Scored transactions with a model score and their logged features.
        with_features: True to send the logged features in the request, false to let the model read
            them from `feast-serve`.
    """
    differences = []
    for _, row in scores.iterrows():
        columns, values = _request_columns(row, with_features=with_features)
        reply = _post(
            columns,
            values,
            {
                "model_version": str(row["champion_version"]),
                "rules_version": str(row["rules_version"]),
            },
        )
        reply.raise_for_status()
        out = reply.json()["predictions"][0]
        differences.append(abs(out["model_score"] - row["model_score"]))
        differences.append(abs(out["risk"] - row["risk"]))
    return float(max(differences))


def _grafana_p95() -> dict[str, float]:
    """Returns the p95 latency in milliseconds of each model, from Grafana's Prometheus data source."""
    sources = requests.get(
        f"{_GRAFANA}/api/datasources", auth=_LOGIN, timeout=30
    ).json()
    prometheus = {source["type"]: source for source in sources}["prometheus"]
    reply = requests.get(
        f"{_GRAFANA}/api/datasources/proxy/uid/{prometheus['uid']}/api/v1/query",
        params={"query": P95_QUERY},
        auth=_LOGIN,
        timeout=30,
    )
    reply.raise_for_status()
    return {
        item["metric"].get("model", ""): float(item["value"][1])
        for item in reply.json()["data"]["result"]
    }


def _prevented(scores: pd.DataFrame) -> pd.DataFrame:
    """Returns the declined transactions with their reason and whether they were fraud, from `ground_truth`.

    This is an evaluation: the system itself never reads `ground_truth`.
    """
    declined = scores[scores["decision"] == "declined"]
    truth = iceberg.read("ground_truth", columns=("txn_id", "is_fraud"))
    return declined.merge(truth, on="txn_id", how="left")


def _check_refusals(sample: pd.DataFrame) -> int:
    """Prints the status of the three refused requests and returns 1 when one was accepted.

    Args:
        sample: Scored transactions with a model score.
    """
    statuses = _refusals(sample.iloc[0])
    print(
        f"without card_id: status {statuses[0]}; empty card_id: status {statuses[1]};"
        f" rules version 999: status {statuses[2]}"
    )
    return int(not all(status >= 400 for status in statuses))


def _check_rescore(sample: pd.DataFrame, latest: pd.DataFrame) -> int:
    """Prints the largest difference of the rescored scores, with the logged features and with the features read from `feast-serve`, and returns 1 when one is not 0.

    `feast-serve` holds the batch views as of the last materialised day, which is the last scored
    day, so only a transaction of that day is rescored from it.

    Args:
        sample: Scored transactions with a model score, from any day.
        latest: Scored transactions with a model score, from the last scored day.
    """
    failed = 0
    for with_features, source, rows in (
        (True, "logged feature sets", sample),
        (False, "feast-serve", latest),
    ):
        biggest = _rescore(rows, with_features)
        print(
            f"rescoring {len(rows)} transactions with {source} on champion"
            f" version(s) {sorted(rows['champion_version'].unique())}: largest difference {biggest:.2e}"
        )
        failed += int(not np.isfinite(biggest) or biggest > 1e-9)
    return int(failed > 0)


def _check_declined(scores: pd.DataFrame) -> int:
    """Prints the declined transactions by reason and returns 1 when none exist or one has a model score.

    Args:
        scores: The `scores` table.
    """
    gone = _prevented(scores)
    by_reason = gone.groupby("rule").agg(
        transactions=("txn_id", "size"),
        frauds=("is_fraud", "sum"),
        amount=("amount", "sum"),
    )
    print(f"declined transactions by reason:\n{by_reason.to_string()}")
    return int(gone["model_score"].notna().any() or by_reason.empty)


def _check_rules_only(scored: pd.DataFrame) -> int:
    """Prints the days scored by rules alone and returns 1 unless they all precede the first model's days.

    Args:
        scored: The scored transactions of the `scores` table.
    """
    days = alerts.day_of(scored["timestamp"])
    with_model = days[scored["model_score"].notna()]
    rules_only = days[scored["model_score"].isna()]
    print(
        f"scored by rules alone: {len(rules_only)} transactions, up to day"
        f" {-1 if rules_only.empty else rules_only.max()}; the first model scores from day"
        f" {-1 if with_model.empty else with_model.min()}"
    )
    return int(
        rules_only.empty or with_model.empty or rules_only.max() >= with_model.min()
    )


def _check_latency() -> int:
    """Prints the p95 latency from Grafana and returns 1 when it is not there."""
    try:
        p95 = _grafana_p95()
    except (requests.RequestException, StopIteration, KeyError) as error:
        print(f"p95 latency in Grafana: not found ({error})")
        return 1
    print(f"p95 latency in Grafana over {LATENCY_RANGE}, ms: {p95}")
    return int(not p95)


def alert_sources(alert_rows: pd.DataFrame, scored: pd.DataFrame) -> dict[str, float]:
    """Returns the share of alerts raised by the rules only, by the model only and by both.

    An alert is raised by the rules when a scoring rule fired on its transaction, and by the model
    when its model score is within the day's k highest model scores of the cards.

    Args:
        alert_rows: The `alerts` table.
        scored: The scored transactions that have a model score.
    """
    days = alerts.day_of(scored["timestamp"])
    best = (
        scored.assign(day=days)
        .groupby(["day", "card_id"])["model_score"]
        .max()
        .reset_index()
    )
    best["by_model"] = (
        best.groupby("day")["model_score"].rank(method="first", ascending=False)
        <= config.CARDS_PER_DAY
    )
    modelled = alert_rows.merge(
        best[["day", "card_id", "by_model"]], on=["day", "card_id"]
    )
    by_rule = modelled["rule_score"] > 0
    shares = {
        "rules only": (by_rule & ~modelled["by_model"]).mean(),
        "model only": (~by_rule & modelled["by_model"]).mean(),
        "both": (by_rule & modelled["by_model"]).mean(),
    }
    return {name: float(share) for name, share in shares.items()} | {
        "alerts": float(len(modelled))
    }


def _check_alert_sources(scored: pd.DataFrame) -> int:
    """Prints the share of alerts by the rules only, the model only and both, and returns 1 when there is none.

    Args:
        scored: The scored transactions of the `scores` table.
    """
    modelled = scored[scored["model_score"].notna()]
    alert_rows = iceberg.read("alerts", row_filter="True")
    alert_rows = alert_rows[alert_rows["model_score"].notna()]
    if alert_rows.empty:
        print("alert sources: no alert was ranked with a model score")
        return 1
    shares = alert_sources(alert_rows, modelled)
    print(
        f"alerts raised by the rules only {shares['rules only']:.3f}, by the model only"
        f" {shares['model only']:.3f}, by both {shares['both']:.3f}"
        f" ({int(shares['alerts'])} alerts)"
    )
    return 0


def _check_shadow(scores: pd.DataFrame, scored: pd.DataFrame) -> int:
    """Prints the shadow test of each challenger against the champion and returns 1 when nothing was shadowed.

    Each is compared as the retrain DAG settles it, at the next cutoff with the disputes that had
    arrived, and a week later with all the feedback.

    Args:
        scores: The `scores` table.
        scored: Its scored transactions.
    """
    shadowed = scored[scored["challenger_risk"].notna()]
    if shadowed.empty:
        print("shadow test: no transaction was scored by a challenger")
        return 1
    days = alerts.day_of(shadowed["timestamp"])
    for version in sorted(shadowed["challenger_version"].unique()):
        mine = days[shadowed["challenger_version"] == version]
        first, end = int(mine.min()), int(mine.max()) + 1
        for label, at, feedback in (
            ("at the cutoff, disputes", daily.day_start(end), daily.disputes_until),
            (
                "a week later, all feedback",
                daily.day_start(end + 7),
                daily.feedback_until,
            ),
        ):
            result = shadow.compare(scores, feedback(at), first, end, at, str(version))
            verdict = shadow.better(result)
            print(
                f"shadow test of version {version}, days {first} to {end - 1}, {label}:"
                f" {verdict.reason}; {'promoted' if verdict.passed else 'not promoted'}"
            )
    return 0


def main() -> int:
    """Prints each check and returns the number that failed."""
    scores = iceberg.read("scores")
    scored = scores[scores["decision"] == "scored"]
    modelled = scored[scored["model_score"].notna()]
    sample = modelled.sample(min(_SAMPLE, len(modelled)), random_state=0)
    days = alerts.day_of(modelled["timestamp"])
    last_day = modelled[days == days.max()]
    latest = last_day.sample(min(_SAMPLE, len(last_day)), random_state=0)
    failed = (
        _check_refusals(sample)
        + _check_rescore(sample, latest)
        + _check_declined(scores)
        + _check_rules_only(scored)
        + _check_alert_sources(scored)
        + _check_latency()
        + _check_shadow(scores, scored)
    )
    print("FAILED" if failed else "all checks passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
