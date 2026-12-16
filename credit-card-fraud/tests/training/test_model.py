"""The served model and the scorer that training evaluates share their scoring functions."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ccfraud.core import config
from ccfraud.serving import model as serving
from ccfraud.training import (
    blocks,
    dataset,
    evaluate,
    foldset,
    preprocess,
    train,
    tune,
)
from ccfraud.training.scorer import Scorer
from sklearn.isotonic import IsotonicRegression

FEATURES = ["sum_7d", "category", "count_10m", "distance_km", "time_since_last_trans"]
ENCODER_INPUT = ["amount", "card_present", "hour", *FEATURES]
SETTINGS = {
    "weighting": "none",
    "max_depth": 3,
    "learning_rate": 0.3,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "rounds": 20,
}


def rows(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < 0.3
    return pd.DataFrame(
        {
            "card_id": [f"C{i}" for i in range(n)],
            "merchant_id": ["M1"] * n,
            "amount": np.where(fraud, 300.0, 20.0) + rng.normal(0, 3, n),
            "card_present": rng.random(n) < 0.5,
            "event_time_millis": 1_796_083_200_000 + np.arange(n) * 60_000,
            "sum_7d": rng.normal(100, 10, n),
            "category": rng.choice(["Food", "Fuel", "Rare"], n, p=[0.5, 0.4, 0.1]),
            "count_10m": rng.integers(0, 3, n),
            "distance_km": rng.uniform(0, 20, n),
            "time_since_last_trans": rng.integers(3600, 86400, n),
            "is_fraud": fraud.astype(int),
        }
    )


@pytest.fixture
def served(tmp_path):
    """Returns a PythonModel loaded from a small trained bundle."""
    data = rows(600)
    derived = serving.derive(data)
    encoder = preprocess.fit_encoder(derived, ENCODER_INPUT)
    encoded = serving.encode(derived, encoder, ENCODER_INPUT)
    booster = tune.fit(SETTINGS, (encoded, data["is_fraud"]))
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        serving.probability(booster, encoded), data["is_fraud"]
    )
    selected = list(encoded.columns)
    saved = {
        "feature_service": "fraud_v1",
        "features": FEATURES,
        "references": {"category": "merchant_profile:category"},
        "encoder_input": ENCODER_INPUT,
        "selected": selected,
    }
    paths = {
        "encoder": tmp_path / "encoder.pkl",
        "calibrator": tmp_path / "calibrator.pkl",
        "booster": tmp_path / "booster.json",
        "config": tmp_path / "config.json",
        "rules": config.RULES_FILE,
    }
    for name, fitted in (("encoder", encoder), ("calibrator", calibrator)):
        with open(paths[name], "wb") as handle:
            pickle.dump(fitted, handle)
    booster.save_model(str(paths["booster"]))
    paths["config"].write_text(json.dumps(saved))
    model = serving.FraudModel()
    model.load_context(SimpleNamespace(artifacts={k: str(v) for k, v in paths.items()}))
    return model, data, Scorer(booster, calibrator, selected), encoder, selected


def test_a_request_without_a_card_is_refused(served):
    model, data, *_ = served
    request = data.head(2).copy()
    request.loc[request.index[0], "card_id"] = ""
    with pytest.raises(ValueError):
        model.predict(None, request)


def test_the_risk_is_the_higher_of_the_model_score_and_the_rule_score(served):
    model, data, *_ = served
    # The shipped rules give 0.9 to a purchase 1000 km or more from the card's last one, within two hours.
    fired = data.head(40).assign(distance_km=3000.0, time_since_last_trans=600)
    out = model.predict(None, fired)
    assert (out["rule_score"] == 0.9).all() and (out["rule"] == "far_and_fast").all()
    assert (out["risk"] == np.maximum(out["model_score"], 0.9)).all()
    quiet = model.predict(None, data.head(40).assign(distance_km=1.0, count_10m=0))
    assert (quiet["rule_score"] == 0.0).all()
    assert (quiet["risk"] == quiet["model_score"]).all()


def test_a_rules_version_the_file_lacks_is_refused(served):
    model, data, *_ = served
    with pytest.raises(ValueError):
        model.predict(None, data.head(2), {"rules_version": "999"})


def test_a_model_version_in_the_parameters_is_scored_by_that_version(
    served, monkeypatch
):
    model, data, *_ = served
    asked = {}

    class Other:
        def predict(self, request, params=None):
            asked.update(rows=len(request), params=params)
            return "from the other version"

    monkeypatch.setattr(model, "other", lambda version: Other())
    out = model.predict(None, data.head(3), {"model_version": "7"})
    assert out == "from the other version"
    assert asked["rows"] == 3


def test_rescoring_the_features_gives_the_scorers_scores(served):
    model, data, scorer, encoder, selected = served
    request = data.head(50)
    served_score = model.predict(None, request)["model_score"].to_numpy()
    encoded = serving.encode(serving.derive(request), encoder, ENCODER_INPUT, selected)
    assert np.allclose(served_score, scorer(encoded))


def test_the_three_drivers_are_named_with_their_contribution(served):
    model, data, *_ = served
    out = model.predict(None, data.head(3))
    assert out[["driver_1", "driver_2", "driver_3"]].notna().all().all()
    assert "(" in out["driver_1"].iloc[0]


def test_a_request_without_the_served_features_reads_them_from_the_feature_server(
    served, monkeypatch
):
    model, data, *_ = served
    request = data.head(3).drop(columns=["category"]).assign(txn_id=["a", "b", "c"])
    asked = {}

    def read(frame, references, url):
        asked.update(rows=len(frame), references=references)
        return data.head(3)[["category"]]

    monkeypatch.setattr(serving, "read_features", read)
    out = model.predict(None, request)
    assert asked == {"rows": 3, "references": {"category": "merchant_profile:category"}}
    assert len(out) == 3


def test_a_feature_the_server_has_no_value_for_is_read_as_a_number(monkeypatch):
    body = {
        "metadata": {"feature_names": ["sum_10m", "category"]},
        "results": [{"values": [None]}, {"values": ["Groceries"]}],
    }
    reply = SimpleNamespace(status_code=200, json=lambda: body)
    monkeypatch.setattr(serving.requests, "post", lambda *args, **kwargs: reply)
    frame = pd.DataFrame(
        {
            "card_id": ["C1"],
            "merchant_id": ["M1"],
            "txn_id": ["T1"],
            "amount": [5.0],
            "event_time_millis": [1],
        }
    )
    out = serving.read_features(
        frame,
        {"sum_10m": "card_windows:sum_10m", "category": "merchant_profile:category"},
        "http://x",
    )
    assert out["sum_10m"].dtype == float
    assert out["category"].tolist() == ["Groceries"]


def test_a_request_whose_features_are_read_needs_a_txn_id(served):
    model, data, *_ = served
    with pytest.raises(ValueError, match="txn_id"):
        model.predict(None, data.head(3).drop(columns=["category"]))


def test_a_feature_in_the_request_wins_over_the_feature_server(served, monkeypatch):
    model, data, *_ = served

    def refuse(*args):
        raise AssertionError(
            "the request carries every feature, so the server is not asked"
        )

    monkeypatch.setattr(serving, "read_features", refuse)
    request = data.head(3)
    used = [json.loads(text) for text in model.predict(None, request)["features"]]
    assert [u["sum_7d"] for u in used] == request["sum_7d"].tolist()


def a_training_set() -> dataset.TrainingSet:
    """Returns 28 days of transactions, a fifth of them fraud, each reported a day after it happens."""
    data = rows(616)
    data["txn_id"] = [f"T{i}" for i in range(len(data))]
    data["day"] = np.arange(len(data)) // 22
    data["event_time_millis"] = config.START_MS + data["day"] * config.DAY_MS
    fraud = data[data["is_fraud"] == 1]
    feedback = pd.DataFrame(
        {
            "txn_id": fraud["txn_id"],
            "card_id": fraud["card_id"],
            "known_at_millis": fraud["event_time_millis"] + config.DAY_MS,
        }
    )
    return dataset.TrainingSet(data, feedback, config.START_MS + 28 * config.DAY_MS)


def test_a_worse_fold_shuffles_the_candidates_labels_and_keeps_the_true_ones():
    tset = a_training_set()
    first = blocks.folds(28)[0]
    honest = foldset.fold_data(tset, first, ENCODER_INPUT, worse=False)
    worse = foldset.fold_data(tset, first, ENCODER_INPUT, worse=True)
    assert (honest.data.y_train == honest.true_y_train).all()
    # The champion's settings are fitted on the true labels, so a shuffled candidate faces a real model.
    assert (worse.true_y_train == honest.true_y_train).all()
    assert worse.data.y_train.sum() == honest.data.y_train.sum()
    assert not (worse.data.y_train == honest.data.y_train).all()


def test_therun_key_does_not_change_when_a_table_gains_later_days_and_does_change_with_the_data():
    tset = a_training_set()
    spec = train.Spec(28, False, 5)
    key = train.run_key(spec, tset)
    later = pd.DataFrame(
        {
            "txn_id": ["Tx"],
            "card_id": ["C1"],
            "known_at_millis": [tset.cutoff_millis + config.DAY_MS],
        }
    )
    grown = dataset.TrainingSet(
        tset.frame, pd.concat([tset.feedback, later]), tset.cutoff_millis
    )
    assert train.run_key(spec, grown) == key
    fewer = dataset.TrainingSet(tset.frame.iloc[1:], tset.feedback, tset.cutoff_millis)
    assert train.run_key(spec, fewer) != key
    assert train.run_key(train.Spec(28, True, 5), tset) != key


def result(ap: float, cp: float) -> SimpleNamespace:
    return SimpleNamespace(metrics={evaluate.AP: ap, evaluate.CP: cp})


def test_a_model_below_the_floor_fails_the_gate():
    assert not evaluate.gate(result(0.05, 0.9), None).passed
    verdict = evaluate.gate(result(0.9, 0.05), None)
    assert not verdict.passed and verdict.reason


def test_a_candidate_worse_than_the_champion_on_either_measure_fails():
    champion = result(0.6, 0.6)
    assert not evaluate.gate(result(0.4, 0.7), champion).passed
    assert not evaluate.gate(result(0.7, 0.4), champion).passed
    assert evaluate.gate(result(0.7, 0.7), champion).passed


def test_with_a_champion_a_candidate_under_the_floor_passes_when_it_is_no_worse():
    champion = result(0.07, 0.11)
    assert evaluate.gate(result(0.066, 0.114), champion).passed


def test_settings_read_back_from_a_runs_parameters():
    run = pd.Series(
        {
            "params.trial_max_depth": "4",
            "params.trial_learning_rate": "0.1",
            "params.trial_min_child_weight": "2.5",
            "params.trial_subsample": "0.9",
            "params.trial_colsample_bytree": "0.8",
            "params.trial_reg_lambda": "1.0",
            "params.trial_rounds": "120",
            "params.trial_weighting": "balanced",
        }
    )
    settings = tune.settings_of(run)
    assert settings["max_depth"] == 4 and settings["weighting"] == "balanced"


def test_the_best_value_of_each_weighting_comes_from_the_best_ranked_trial_of_it():
    trials = pd.DataFrame(
        {
            "params.trial_weighting": ["none", "balanced", "none"],
            "metrics.objective": [0.5, 0.4, 0.3],
            "metrics.ap_mean": [0.6, 0.5, 0.4],
            "metrics.cp_at_k_mean": [0.4, 0.3, 0.2],
        }
    )
    best = tune.best_by_weighting(trials)
    assert best["none"]["objective"] == 0.5 and best["balanced"]["ap_mean"] == 0.5


def test_a_fold_gives_the_average_precision_and_the_card_precision_at_k_of_its_validation_block():
    data = rows(500)
    derived = serving.derive(data)
    encoder = preprocess.fit_encoder(derived, ENCODER_INPUT)
    encoded = serving.encode(derived, encoder, ENCODER_INPUT)
    fold = tune.FoldData(
        x_train=encoded.iloc[:300],
        y_train=data["is_fraud"].iloc[:300],
        x_valid=encoded.iloc[300:],
        y_valid=data["is_fraud"].iloc[300:],
        cards=pd.DataFrame({"day": 0, "card_id": data["card_id"].iloc[300:]}),
    )
    ap, cp = tune.score_fold(SETTINGS, fold)
    # Amount separates the classes, so the model ranks the frauds on top.
    assert ap > 0.9 and cp > 0.5
