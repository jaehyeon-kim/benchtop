import pandas as pd

from airq.app import reports
from airq.stores import iceberg

DAYS = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])


def rows(version, as_of, value):
    return pd.DataFrame(
        {
            "as_of": pd.to_datetime([as_of] * len(DAYS)),
            "day": DAYS,
            "lead_days": [1, 2, 3],
            "model_version": [version] * len(DAYS),
            "pm2_5_predicted": [value] * len(DAYS),
        }
    )


def stored(monkeypatch, table, roles):
    monkeypatch.setattr(iceberg, "read", lambda *args, **kwargs: table)
    monkeypatch.setattr(
        reports,
        "measured",
        lambda: pd.DataFrame({"day": DAYS, "pm2_5": [12.0, 12.0, 12.0]}),
    )
    monkeypatch.setattr(reports.model_registry, "versions", lambda: roles)


def test_versions_are_scored_on_the_same_forecasts(monkeypatch):
    # Version 1 also forecast from 29 November, which version 2 did not.
    table = pd.concat(
        [
            rows(1, "2026-11-30", 10.0),
            rows(1, "2026-11-29", 10.0),
            rows(2, "2026-11-30", 11.0),
        ]
    )
    stored(monkeypatch, table, {"champion": 2, "challenger": 1})
    summary = reports.error_by_version().set_index("model_version")
    assert summary["predictions"].to_dict() == {1: 3, 2: 3}
    assert summary["mae"].round(3).to_dict() == {1: 2.0, 2: 1.0}


def test_a_retired_version_does_not_empty_the_scores(monkeypatch):
    # Version 1 was retired by a retraining: it has rows only for the older as-of date.
    # Versions 2 and 3 hold the roles, and version 3 has rows only for the newer one.
    table = pd.concat(
        [
            rows(1, "2026-11-28", 10.0),
            rows(2, "2026-11-28", 11.0),
            rows(2, "2026-11-30", 11.0),
            rows(3, "2026-11-30", 9.0),
        ]
    )
    stored(monkeypatch, table, {"champion": 3, "challenger": 2})
    summary = reports.error_by_version().set_index("model_version")
    assert summary["predictions"].to_dict() == {2: 3, 3: 3}
    assert 1 not in summary.index


def test_a_served_version_with_no_forecasts_yet_leaves_the_other_scored(monkeypatch):
    # Version 3 was just trained and holds the challenger role, with no forecasts stored yet.
    table = rows(2, "2026-11-30", 11.0)
    stored(monkeypatch, table, {"champion": 2, "challenger": 3})
    summary = reports.error_by_version().set_index("model_version")
    assert summary["predictions"].to_dict() == {2: 3}
