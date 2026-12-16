import pandas as pd
from ccfraud.feedback import daily
from ccfraud.monitoring import shows


def rows() -> pd.DataFrame:
    """Days 6 and 7 at both as-of times: day 6 in week 1 and day 7 in week 2, with drift flagged on day 7."""
    data = []
    for day, flagged in ((6, False), (7, True)):
        for as_of in (daily.day_start(day + 1), daily.day_start(day + 8)):
            late = as_of > daily.day_start(day + 1)
            data.append(
                {
                    "day": day,
                    "as_of_millis": as_of,
                    "champion_version": "3",
                    "drift_flagged": flagged,
                    "cp_at_k_feedback": 0.4 if late else 0.1,
                    "cp_at_k_truth": 0.5,
                    "recall_feedback": 0.6 if late else None,
                    "recall_truth": 0.7,
                }
            )
    return pd.DataFrame(data)


def test_the_weeks_hold_each_measure_at_its_own_as_of_time():
    table = shows.weekly(rows())
    assert table.index.tolist() == [1, 2]
    assert table["cp_feedback_same_day"].tolist() == [0.1, 0.1]
    assert table["cp_feedback_later"].tolist() == [0.4, 0.4]
    assert table["recall_feedback_later"].tolist() == [0.6, 0.6]
    assert table["days_flagged"].tolist() == [0, 1]
    assert table["champion"].tolist() == ["3", "3"]


def test_the_drop_is_the_week_before_the_change_day_less_the_week_after_it():
    data = []
    for day, truth in ((34, 0.5), (35, 0.2)):
        data.append(
            {
                "day": day,
                "as_of_millis": daily.day_start(day + 8),
                "champion_version": "3",
                "drift_flagged": False,
                "cp_at_k_feedback": 0.4,
                "cp_at_k_truth": truth,
                "recall_feedback": 0.6,
                "recall_truth": 0.7,
            }
        )
    assert abs(shows.champion_drop(pd.DataFrame(data)) - 0.3) < 1e-9


def test_the_recovery_is_the_last_two_weeks_less_the_week_after_the_change_day():
    data = []
    for day, truth in ((35, 0.2), (56, 0.4), (63, 0.6)):
        data.append(
            {
                "day": day,
                "as_of_millis": daily.day_start(day + 8),
                "champion_version": "3",
                "drift_flagged": False,
                "cp_at_k_feedback": 0.4,
                "cp_at_k_truth": truth,
                "recall_feedback": 0.6,
                "recall_truth": 0.7,
            }
        )
    assert abs(shows.champion_recovery(pd.DataFrame(data)) - 0.3) < 1e-9


def test_the_flagged_days_are_listed_once_each():
    assert shows.flagged_days(rows()) == [7]
