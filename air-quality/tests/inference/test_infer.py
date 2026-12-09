"""Inference never predicts from missing features, and defaults to the newest measured day."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from airq.inference import infer
from airq.stores import model_registry
from airq.training import dataset

AS_OF = date(2026, 12, 6)


class FakeModel:
    """Predicts the first input column, so the result shows which rows it was given."""

    def predict(self, frame):
        return frame.iloc[:, 0].to_numpy()


def feature_frame(missing_from: int | None = None) -> pd.DataFrame:
    """Returns what Feast gives back for the seven leads, with NaN from one lead on."""
    leads = list(range(1, 8))
    frame = pd.DataFrame(
        {
            "station_id": "syd-01",
            "lead_days": leads,
            "event_timestamp": pd.to_datetime(
                [AS_OF + timedelta(days=lead) for lead in leads], utc=True
            ),
            "temperature_2m_mean": [20.0 + lead for lead in leads],
            "wind_speed_10m_mean": 5.0,
            "wet_hours": 0,
        }
    )
    if missing_from is not None:
        frame.loc[frame["lead_days"] >= missing_from, "temperature_2m_mean"] = np.nan
    return frame


SERVED = model_registry.Served("champion", 2, ("weather_v1",))


def test_a_forecast_with_all_its_features_is_made(monkeypatch):
    monkeypatch.setattr(
        dataset, "read_features", lambda entities, views: feature_frame()
    )
    result = infer.forecast(AS_OF, SERVED, FakeModel())
    assert list(result["pm2_5_predicted"]) == [21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0]


def test_a_forecast_with_a_missing_feature_raises_instead_of_predicting(monkeypatch):
    monkeypatch.setattr(
        dataset, "read_features", lambda entities, views: feature_frame(missing_from=3)
    )
    monkeypatch.setattr(infer.reports, "latest_as_of", lambda: AS_OF)
    with pytest.raises(LookupError, match="5 of the 7 days"):
        infer.forecast(AS_OF + timedelta(days=2), SERVED, FakeModel())


def test_the_default_as_of_date_is_the_newest_measured_day(monkeypatch):
    seen = []
    monkeypatch.setattr(infer.reports, "latest_as_of", lambda: AS_OF)
    monkeypatch.setattr(model_registry, "served", lambda: [SERVED])
    monkeypatch.setattr(infer.mlflow.xgboost, "load_model", lambda uri: FakeModel())
    monkeypatch.setattr(
        infer,
        "forecast",
        lambda day, served, model: seen.append(day) or feature_frame(),
    )
    monkeypatch.setattr(infer, "write", lambda frame: None)
    infer.run()
    assert seen == [AS_OF]
