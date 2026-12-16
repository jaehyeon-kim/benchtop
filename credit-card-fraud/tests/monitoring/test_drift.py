import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.monitoring import drift

WHEN = datetime(2026, 12, 12, tzinfo=timezone.utc)


def test_the_logged_features_become_columns_and_only_scored_rows_with_a_model_score_stay():
    scores = pd.DataFrame(
        {
            "txn_id": ["a", "b", "c", "d"],
            "amount": [5.0, 6.0, 7.0, 8.0],
            "decision": ["scored", "scored", "declined", "scored"],
            "model_score": [0.1, 0.2, None, None],
            "features": [
                json.dumps({"amount": 5.0, "sum_7d": 10.0}),
                json.dumps({"amount": 6.0, "sum_7d": 12.0}),
                None,
                json.dumps({"amount": 8.0, "sum_7d": 1.0}),
            ],
        }
    )
    out = drift.expand(scores)
    assert out["txn_id"].tolist() == ["a", "b"]
    assert out["sum_7d"].tolist() == [10.0, 12.0]
    assert out["score"].tolist() == [0.1, 0.2]


def test_a_shifted_column_is_counted_and_an_unshifted_day_is_not():
    rng = np.random.default_rng(0)

    def frame(shift: float, rows: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "amount": rng.normal(shift, 1, rows),
                "score": rng.random(rows) * 0.1 + shift / 20,
                "category": rng.choice(["a", "b"], rows),
            }
        )

    reference = frame(0, 3000)
    _, same = drift.drift_report(frame(0, 600), reference, WHEN)
    _, moved = drift.drift_report(frame(4, 600), reference, WHEN)
    assert same == 0.0
    assert moved >= drift.DRIFT_SHARE


def test_a_days_quality_is_its_card_precision_average_precision_and_recall():
    today = pd.DataFrame(
        {
            "day": 0,
            "card_id": ["C1", "C2", "C3", "C4"],
            "risk": [0.9, 0.8, 0.7, 0.1],
        }
    )
    fraud = pd.Series([1, 0, 1, 0])
    quality = drift.day_quality(today, fraud, k=2)
    # The top two cards are C1 (fraud) and C2 (genuine), and one of the two compromised cards is in them.
    assert quality["cp_at_k"] == pytest.approx(0.5)
    assert quality["recall"] == pytest.approx(0.5)
    assert quality["ap"] == pytest.approx((1 + 2 / 3) / 2)
    # A day with no known fraud has no average precision and no recall.
    none = drift.day_quality(today, fraud * 0, k=2)
    assert none["ap"] is None and none["recall"] is None


def test_the_as_of_time_is_read_in_utc_and_defaults_to_the_end_of_the_day():
    assert drift.as_of_millis("2026-12-02", 0) == config.START_MS + 86_400_000
    assert drift.as_of_millis(None, 3) == config.START_MS + 4 * 86_400_000
