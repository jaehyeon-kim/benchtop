"""Checks that the simulation's output matches the constants of `ccfraud.feature.simulation`.

python -m ccfraud.feature.shows   # read Iceberg, print each measure beside its value in the simulation, exit 1 when one is off
"""

import sys

import pandas as pd

from ccfraud.core import config
from ccfraud.feature import simulation, transforms
from ccfraud.feedback import daily
from ccfraud.stores import iceberg

_HOUR_MS = 3_600_000
DAY_MS = 86_400_000
# A burst has two to eight transactions, and a run of quick purchases one to three more.
_BURST_MEAN = sum(simulation.BURST_SIZE) / 2
_QUICK_MEAN = sum(simulation.QUICK_SIZE) / 2
# A dispute is checked only for a fraud at least this old, so that the delay of a dispute, a few
# multiples of its mean, has had time to end before the run did.
_CHECKED_DAYS = 14


def gamma_mean_hours(parameters: tuple[float, float]) -> float:
    """Returns the mean of a gamma delay of the simulation, shape times scale, in hours."""
    shape, scale = parameters
    return shape * scale / simulation.HOUR


def dispute_lag_hours(
    ground_truth: pd.DataFrame, disputes: pd.DataFrame, run_days: int = simulation.DAYS
) -> float:
    """Returns the mean hours from a fraud's event time to its dispute.

    Only frauds from the first days count, because the dispute of a fraud near the end of the run can
    come after the run.

    Args:
        ground_truth: The `ground_truth` table.
        disputes: The `disputes` table.
        run_days: The days the simulation ran.
    """
    early = ground_truth[
        ground_truth["event_time_millis"]
        < config.START_MS + (run_days - _CHECKED_DAYS) * DAY_MS
    ]
    merged = disputes.merge(early[["txn_id"]], on="txn_id")
    lag = (merged["dispute_time_millis"] - merged["event_time_millis"]) / _HOUR_MS
    return float(lag.mean())


def _dispute_share(
    ground_truth: pd.DataFrame, disputes: pd.DataFrame, run_days: int = simulation.DAYS
) -> float:
    """Returns the share of frauds from the first days that have a dispute."""
    frauds = ground_truth[
        (ground_truth["is_fraud"] == 1)
        & (
            ground_truth["event_time_millis"]
            < config.START_MS + (run_days - _CHECKED_DAYS) * DAY_MS
        )
    ]
    return float(frauds["txn_id"].isin(disputes["txn_id"]).mean())


def late_hours(transactions: pd.DataFrame) -> tuple[float, float]:
    """Returns the share of transactions that reached Kafka late, and the mean hours they were late."""
    delay = transactions["ingest_time_millis"] - transactions["event_time_millis"]
    late = delay[delay > 0]
    return len(late) / len(transactions), float((late / _HOUR_MS).mean())


def fraud_process_share(
    ground_truth: pd.DataFrame, first_day: int, last_day: int, kind: str | None = None
) -> float:
    """Returns the geographic and burst frauds started per purchase, over the days from `first_day` to `last_day`.

    A purchase is a legitimate or a compromised-merchant transaction that is not one of a shopping run's
    extra purchases. A burst of mean size 5 counts once.

    Args:
        ground_truth: The `ground_truth` table.
        first_day: The first day of the range, counted from the start.
        last_day: The last day of the range.
        kind: `geographic` or `burst` for one process, or None for both together.
    """
    day = (ground_truth["event_time_millis"] - config.START_MS) // DAY_MS
    kinds = ground_truth[(day >= first_day) & (day <= last_day)][
        "fraud_kind"
    ].value_counts()
    geographic = kinds.get("geographic", 0)
    burst = kinds.get("burst", 0) / _BURST_MEAN
    processes = {"geographic": geographic, "burst": burst, None: geographic + burst}[
        kind
    ]
    purchases = (kinds.get("none", 0) + kinds.get("merchant", 0)) / (
        1 + simulation.QUICK_SHARE * _QUICK_MEAN
    )
    return float(processes / purchases)


def credentials_online_share(
    ground_truth: pd.DataFrame, transactions: pd.DataFrame
) -> float:
    """Returns the share of an attacked card's online purchases that are fraud, between its first and last compromised-credentials fraud.

    Args:
        ground_truth: The `ground_truth` table.
        transactions: The `transactions` table with `event_time_millis`.
    """
    fraud = ground_truth[ground_truth["fraud_kind"] == "credentials"]
    spans = fraud.groupby("card_id")["event_time_millis"].agg(["min", "max"])
    online = transactions[~transactions["card_present"]].merge(
        ground_truth[["txn_id", "fraud_kind"]], on="txn_id"
    )
    online = online[online["card_id"].isin(spans.index)]
    first = online["card_id"].map(spans["min"])
    last = online["card_id"].map(spans["max"])
    inside = online[
        (online["event_time_millis"] >= first) & (online["event_time_millis"] <= last)
    ]
    return float((inside["fraud_kind"] == "credentials").mean())


def credentials_before_change(ground_truth: pd.DataFrame, day: int) -> int:
    """Returns how many compromised-credentials frauds have an event time before the change day.

    Args:
        ground_truth: The `ground_truth` table.
        day: The change day.
    """
    before = ground_truth["event_time_millis"] < config.START_MS + day * DAY_MS
    return int(((ground_truth["fraud_kind"] == "credentials") & before).sum())


def compromised_merchant_share(ground_truth: pd.DataFrame) -> float:
    """Returns the share of purchases that are fraud, at each compromised merchant between its first and last fraud of the kind.

    The merchant's period holds every one of those purchases, so each is fraud.
    """
    merchant_fraud = ground_truth[ground_truth["fraud_kind"] == "merchant"]
    times = merchant_fraud.groupby("merchant_id")["event_time_millis"].agg(
        ["min", "max"]
    )
    shares = []
    for merchant, span in times.iterrows():
        inside = ground_truth[
            (ground_truth["merchant_id"] == merchant)
            & (ground_truth["event_time_millis"] >= span["min"])
            & (ground_truth["event_time_millis"] <= span["max"])
        ]
        shares.append(inside["is_fraud"].mean())
    return float(pd.Series(shares).mean())


def merchant_risk_rises(
    risk: pd.DataFrame, feedback: pd.DataFrame, compromised: set[str]
) -> tuple[int, int]:
    """Returns how many merchants' risk rose before their first fraud feedback was known, and how many compromised merchants' risk rose after it.

    A merchant's risk rises on the first row where one of its risk columns is above 0. The row's
    time is the time its feedback was counted at, so a rise before the first feedback is a leak.

    Args:
        risk: The `merchant_risk` table, with `merchant_id`, `timestamp` and the `risk_*` columns.
        feedback: The fraud feedback with `merchant_id` and `known_at_millis`.
        compromised: The merchants that the simulation compromised.
    """
    risen = risk[(risk[["risk_1d", "risk_7d", "risk_30d"]] > 0).any(axis=1)]
    rise = (
        transforms.epoch_millis(pd.to_datetime(risen["timestamp"], utc=True))
        .groupby(risen["merchant_id"])
        .min()
    )
    first = feedback.groupby("merchant_id")["known_at_millis"].min()
    before = [m for m, t in rise.items() if t < first.get(m, float("inf"))]
    after = [m for m in compromised if m in rise.index and rise[m] >= first.get(m, 0)]
    return len(before), len(after)


def _risk_report(truth: pd.DataFrame) -> list[tuple[str, float, float, float]]:
    """Returns the merchant-risk measures: no rise before the first feedback, and a rise at each compromised merchant."""
    merchants = iceberg.read("transactions", columns=("txn_id", "merchant_id"))
    feedback = daily.feedback_until(daily.day_start(simulation.DAYS * 2)).merge(
        merchants, on="txn_id"
    )
    compromised = set(truth.loc[truth["fraud_kind"] == "merchant", "merchant_id"])
    before, after = merchant_risk_rises(
        iceberg.read("merchant_risk"), feedback, compromised
    )
    return [
        ("merchants whose risk rose before their first feedback was known", float(before), 0.0, 0.0),
        ("compromised merchants whose risk rose after their first feedback", float(after), float(len(compromised)), 0.0),
    ]  # fmt: skip


# A measure from a sample is allowed to differ from the simulation's value by this share of it.
_TOLERANCE = 0.3


def _report() -> list[tuple[str, float, float, float]]:
    """Returns each measure of the output with its value in the simulation, as (name, found, expected, allowed difference)."""
    truth = iceberg.read("ground_truth")
    disputes = iceberg.read("disputes")
    changes = iceberg.read("scenario_changes")
    stored = iceberg.read("transactions")
    transactions = stored.assign(
        event_time_millis=transforms.epoch_millis(stored["event_time"]),
        ingest_time_millis=transforms.epoch_millis(stored["ingest_time"]),
    )
    share, hours = late_hours(transactions)
    before, after = simulation.SCENARIO[0].rates, simulation.SCENARIO[1].rates
    change_day = simulation.CHANGE_DAY
    return [
        ("dispute delay, mean hours", dispute_lag_hours(truth, disputes), *_within(gamma_mean_hours(simulation.DISPUTE_DELAY))),
        ("share of frauds disputed", _dispute_share(truth, disputes), *_within(simulation.DISPUTE_SHARE)),
        ("late delay, mean hours", hours, *_within(gamma_mean_hours(simulation.LATE_DELAY))),
        ("share of transactions that reached Kafka late", share, *_within(simulation.OFFLINE_SHARE)),
        ("change day", float(changes["day"].iloc[0]), float(change_day), 0.0),
        ("geographic frauds per purchase before the change day", fraud_process_share(truth, 0, change_day - 1, "geographic"), *_within(before.geographic)),
        ("burst frauds per purchase before the change day", fraud_process_share(truth, 0, change_day - 1, "burst"), *_within(before.burst)),
        ("geographic frauds per purchase after the change day", fraud_process_share(truth, change_day, simulation.DAYS, "geographic"), *_within(after.geographic)),
        ("burst frauds per purchase after the change day", fraud_process_share(truth, change_day, simulation.DAYS, "burst"), *_within(after.burst)),
        ("compromised-credentials frauds before the change day", float(credentials_before_change(truth, change_day)), 0.0, 0.0),
        ("share of an attacked card's online purchases that are fraud", credentials_online_share(truth, transactions), *_within(simulation.CREDENTIALS_ONLINE_SHARE)),
        ("share of purchases at a compromised merchant that are fraud", compromised_merchant_share(truth), 1.0, 0.0),
        *_risk_report(truth),
    ]  # fmt: skip


def _within(expected: float) -> tuple[float, float]:
    """Returns the expected value and the difference from it that the sample may have."""
    return expected, _TOLERANCE * expected


def failed(measures: list[tuple[str, float, float, float]]) -> list[str]:
    """Returns the names of the measures whose found value differs from the expected one by more than allowed."""
    return [
        name
        for name, found, expected, allowed in measures
        if abs(found - expected) > allowed
    ]


def main() -> int:
    """Prints each measure beside its value in the simulation, and returns the number that are off."""
    measures = _report()
    for name, found, expected, _ in measures:
        print(f"{name}: found {found:.4f}, simulation {expected:.4f}")
    off = failed(measures)
    for name in off:
        print(f"OFF: {name}")
    print("FAILED" if off else "all checks passed")
    return len(off)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
