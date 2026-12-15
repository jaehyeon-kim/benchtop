"""The ordering the project claims: the model with the weekend flag beats the weather-only model, which beats yesterday's value."""

from airq.core import config
from airq.training import dataset, train


def _fit(frame, version):
    return train.fit_and_score(frame, dataset.FEATURE_SETS[version].columns)


def test_split_keeps_days_in_order(world_frame):
    fit = _fit(world_frame, "v1")
    assert fit.train_set["day"].max() < fit.test_set["day"].min()
    assert len(fit.test_set) == round(len(world_frame) * config.TEST_SHARE)


def test_v2_beats_v1_beats_baseline_on_the_last_30_days(world_frame):
    last_30 = world_frame["day"].sort_values().iloc[-30]
    errors = {}
    for version in ("v1", "v2"):
        fit = _fit(world_frame, version)
        test_set = fit.test_set.assign(predicted=fit.predicted)
        errors[version] = test_set[test_set["day"] >= last_30]
    recent_v1, recent_v2 = errors["v1"], errors["v2"]
    for metric in (lambda e: e.abs().mean(), lambda e: (e**2).mean()):
        baseline = metric(recent_v1["pm2_5"] - recent_v1["pm2_5_lag1"])
        v1 = metric(recent_v1["pm2_5"] - recent_v1["predicted"])
        v2 = metric(recent_v2["pm2_5"] - recent_v2["predicted"])
        assert v2 < v1 < baseline


def test_scores_over_the_whole_test_set_have_the_same_order(world_frame):
    results = {version: _fit(world_frame, version).scores for version in ("v1", "v2")}
    assert results["v2"]["mae"] < results["v1"]["mae"] < results["v1"]["baseline_mae"]
    assert (
        results["v2"]["rmse"] < results["v1"]["rmse"] < results["v1"]["baseline_rmse"]
    )
