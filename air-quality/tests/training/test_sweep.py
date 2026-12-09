import pandas as pd

from airq.training import sweep


def test_the_first_input_that_does_not_gain_stops_the_chain(monkeypatch):
    """The weekend flag gains 60 percent, lag 1 gains 1 percent, and lag 2 would gain 8 percent."""
    scores = {
        ("is_weekend",): 1.0,
        ("is_weekend", "pm2_5_lag1"): 0.99,
        ("is_weekend", "pm2_5_lag2"): 0.92,
        ("is_weekend", "pm2_5_lag3"): 0.99,
    }

    def mae_on_test_days(frame, columns):
        extra = tuple(
            column
            for column in columns
            if column in {"is_weekend", "pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3"}
        )
        return 2.5 if not extra else scores[extra]

    monkeypatch.setattr(sweep, "mae_on_test_days", mae_on_test_days)
    steps = sweep.add_inputs(pd.DataFrame())
    assert [(step.name, step.kept) for step in steps] == [
        ("weather", True),
        ("+ is_weekend", True),
        ("+ pm2_5_lag1", False),
        ("+ pm2_5_lag2", False),
        ("+ pm2_5_lag3", False),
    ]
