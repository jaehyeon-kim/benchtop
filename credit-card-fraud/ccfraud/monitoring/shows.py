"""Prints what drift monitoring shows, by week, from the `drift_days` table.

python -m ccfraud.monitoring.shows

Each scored day is reported again with an `as_of` time one delay period after the day, so the
table holds the day's CP@k and recall twice: from the feedback at the end of the day, and from the
feedback a week later. It prints, by week, the champion, the days drift was flagged, the CP@k from the
feedback and from the ground truth, and the recall from the feedback and from the ground truth. It
returns the number of failed checks: drift flagged on a day before the change day, a fall of the
CP@k from the ground truth of less than 0.1 in the week after it, and no rise of that CP@k from the
week after the change day to the last two weeks, which models trained after the change day score.
"""

import sys

import pandas as pd

from ccfraud.core import config
from ccfraud.feature import simulation
from ccfraud.feedback import daily
from ccfraud.monitoring import drift
from ccfraud.stores import iceberg

_WEEK_DAYS = 7
# The week after the change day must lose at least this much CP@k.
_MIN_DROP = 0.1


def report_again() -> None:
    """Reports each scored day at the end of the day and one delay period after it."""
    for day in drift.scored_days():
        drift.report_day(day, daily.day_start(day + 1))
        drift.report_day(day, daily.day_start(day + 1 + config.DELAY_DAYS))


def weekly(rows: pd.DataFrame) -> pd.DataFrame:
    """Returns the table by week from the `drift_days` rows of both as-of times.

    Args:
        rows: The `drift_days` table, with a row for each day at the end of the day and at the end
            of the delay period after it.

    Returns:
        One row for each week: the champion versions, the days flagged, the CP@k from the feedback
        at the end of each day and a delay period later, the CP@k and recall from the feedback a
        delay period later, and the CP@k and recall from the ground truth.
    """
    end_of_day = rows["as_of_millis"] == rows["day"].map(
        lambda d: daily.day_start(d + 1)
    )
    early, late = rows[end_of_day], rows[~end_of_day]
    out = pd.DataFrame(
        {
            "champion": early.groupby(early["day"] // _WEEK_DAYS)[
                "champion_version"
            ].agg(lambda v: ",".join(sorted(set(v.dropna())))),
            "days_flagged": early.groupby(early["day"] // _WEEK_DAYS)[
                "drift_flagged"
            ].sum(),
            "cp_feedback_same_day": early.groupby(early["day"] // _WEEK_DAYS)[
                "cp_at_k_feedback"
            ].mean(),
            "cp_feedback_later": late.groupby(late["day"] // _WEEK_DAYS)[
                "cp_at_k_feedback"
            ].mean(),
            "cp_truth": late.groupby(late["day"] // _WEEK_DAYS)["cp_at_k_truth"].mean(),
            "recall_feedback_later": late.groupby(late["day"] // _WEEK_DAYS)[
                "recall_feedback"
            ].mean(),
            "recall_truth": late.groupby(late["day"] // _WEEK_DAYS)[
                "recall_truth"
            ].mean(),
        }
    )
    out.index = out.index + 1
    out.index.name = "week"
    return out


def flagged_days(rows: pd.DataFrame) -> list[int]:
    """Returns the days on which drift was flagged, oldest first."""
    flagged = rows[rows["drift_flagged"].fillna(False).astype(bool)]
    return sorted({int(day) for day in flagged["day"]})


def champion_drop(rows: pd.DataFrame) -> float:
    """Returns how far the CP@k from the ground truth falls from the week before the change day to the week after it.

    Args:
        rows: The `drift_days` table.
    """
    table = weekly(rows)
    change_week = simulation.CHANGE_DAY // _WEEK_DAYS + 1
    return float(table["cp_truth"][change_week - 1] - table["cp_truth"][change_week])


def champion_recovery(rows: pd.DataFrame) -> float:
    """Returns how far the CP@k from the ground truth rises from the week after the change day to the last two weeks.

    Models trained on days after the change day score in the last two weeks, so this is the rise
    the weekly retrain brings.

    Args:
        rows: The `drift_days` table.
    """
    table = weekly(rows)
    weeks = simulation.DAYS // _WEEK_DAYS
    last_two = table["cp_truth"][[weeks - 1, weeks]].mean()
    return float(last_two - table["cp_truth"][simulation.CHANGE_DAY // _WEEK_DAYS + 1])


def main() -> int:
    """Reports each day again, prints the table by week and the flagged days, and returns the number of failed checks."""
    report_again()
    rows = iceberg.read("drift_days")
    print(weekly(rows).round(3).to_string())
    change = simulation.CHANGE_DAY
    before = [day for day in flagged_days(rows) if day < change]
    drop = champion_drop(rows)
    rise = champion_recovery(rows)
    print(f"days flagged before the change day {change}: {before or 'none'}")
    print(f"CP@k from the ground truth falls by {drop:.3f} in the week after it")
    print(
        f"CP@k from the ground truth rises by {rise:.3f} from that week to the last two weeks"
    )
    return int(bool(before)) + int(drop < _MIN_DROP) + int(rise <= 0)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
