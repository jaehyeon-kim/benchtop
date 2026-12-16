"""The fraud model as `mlflow-serve` runs it, and the functions that training, serving and the client share.

MLflow logs this file as the model's code (`python_model="…/model.py"`) and the container runs it
without the `ccfraud` package, so it imports only what that container has: MLflow, NumPy, pandas,
requests, PyYAML and XGBoost. Training imports the same functions, so a score computed while
training and a score served for the same features come from the same code.

A request has the serving keys `card_id` and `merchant_id`, the transaction's `txn_id` and the
passed features `amount`, `card_present` and `event_time_millis`. The model reads the features it is
not given from the feature server: the card's profile, the merchant's, the merchant's risk, the window
features that Flink computed for the transaction (keyed by `txn_id`) and the request context that
Feast computes from them, so a transaction is scored on the values that training read for it. A
request that carries every feature column is scored on those values, which is how a logged score is
rescored. The model returns the calibrated model score, the scoring rules' score and the rule
that fired, the risk (the higher of the two) and the three features that drove the model score.

Two parameters change what a request does. `rules_version` picks the version of the rules file, and
`model_version` makes the container score with that registered version instead of the one it started
with, so that one running server can score with the champion and with the challenger of the moment.
"""

import json
import os
import pickle

import mlflow.pyfunc
import numpy as np
import pandas as pd
import requests
import xgboost as xgb
import yaml
from mlflow.models import set_model

SERVING_KEYS = ["card_id", "merchant_id"]
# The key of the window features. A request needs it only when the model reads them.
TXN_KEY = "txn_id"
PASSED = ["amount", "card_present", "event_time_millis"]
# The columns the encoder takes besides the features that Feast serves.
DERIVED = ["hour"]
_HOUR_MS = 3_600_000
DRIVERS = 3
_FEATURE_SERVER = "http://feast-serve:6566"
MODEL_NAME = "ccfraud"
_OUTPUT = [
    "model_score",
    "rule_score",
    "rule",
    "risk",
    "rules_version",
    "features",
    *[f"driver_{n}" for n in range(1, DRIVERS + 1)],
]


def derive(frame: pd.DataFrame) -> pd.DataFrame:
    """Returns the frame with the model's own columns added: the hour of day of the event time, in UTC."""
    out = frame.copy()
    out["hour"] = (out["event_time_millis"] // _HOUR_MS) % 24
    out["card_present"] = out["card_present"].astype(int)
    return out


def encode(
    raw: pd.DataFrame, encoder, columns: list[str], selected: list[str] | None = None
) -> pd.DataFrame:
    """Returns the encoded columns of a frame that holds the encoder's input columns.

    With `selected`, only those columns, in that order.

    Args:
        raw: A frame that holds the encoder's input columns.
        encoder: The fitted encoder.
        columns: The columns the encoder takes.
        selected: The columns to keep, or None for all.
    """
    encoded = encoder.transform(raw[columns])
    return encoded if selected is None else encoded[selected]


def probability(booster: xgb.Booster, encoded: pd.DataFrame) -> np.ndarray:
    """Returns the booster's fraud probability for each row, before calibration.

    Args:
        booster: The trained booster.
        encoded: The encoded columns.
    """
    return booster.predict(xgb.DMatrix(encoded, feature_names=list(encoded.columns)))


def _contributions(booster: xgb.Booster, encoded: pd.DataFrame) -> np.ndarray:
    """Returns each feature's contribution to each row's raw score, in log-odds, without the bias column."""
    matrix = xgb.DMatrix(encoded, feature_names=list(encoded.columns))
    return booster.predict(matrix, pred_contribs=True)[:, :-1]


def _top_drivers(encoded: pd.DataFrame, contribution: np.ndarray) -> list[list[str]]:
    """Returns, for each row, the features with the largest absolute contribution, with value and contribution."""
    names = list(encoded.columns)
    rows = []
    for values, row in zip(encoded.to_numpy(), contribution):
        order = np.argsort(-np.abs(row))[:DRIVERS]
        rows.append([f"{names[i]}={values[i]:.4g} ({row[i]:+.3f})" for i in order])
    return rows


def used_features(raw: pd.DataFrame, features: list[str]) -> list[str]:
    """Returns each row's served features as a JSON object, so that a caller can log what was scored.

    Args:
        raw: The request's rows.
        features: The names of the served features.
    """
    rows = []
    for values in raw[features].to_dict("records"):
        rows.append(
            json.dumps(
                {k: (None if pd.isna(v) else v) for k, v in values.items()},
                default=float,
            )
        )
    return rows


def load_rules(path: str) -> list[dict]:
    """Reads the rules file and returns its versions, oldest first."""
    with open(path) as handle:
        return yaml.safe_load(handle)["versions"]


def rules_of(versions: list[dict], version: str | None) -> dict:
    """Returns one version of the rules, or the newest when `version` is None or `latest`.

    Args:
        versions: The versions of the rules file.
        version: The version to return, `latest` or None for the newest.

    Raises:
        ValueError: When the file has no such version.
    """
    if version in (None, "", "latest"):
        return versions[-1]
    for entry in versions:
        if entry["id"] == str(version):
            return entry
    raise ValueError(f"the rules file has no version {version}")


def _hits(frame: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    """Returns a boolean column for each rule, true where the rule's condition holds."""
    prepared = frame.assign(card_present=frame["card_present"].astype(int))
    return pd.DataFrame(
        {rule["id"]: prepared.eval(rule["when"]).astype(bool) for rule in rules},
        index=frame.index,
    )


def blocking_hits(request: pd.DataFrame, rules: dict) -> pd.Series:
    """Returns the id of the blocking rule that each request matches, or an empty string for none.

    A request that matches several rules gets the first in the file.

    Args:
        request: The request's rows, with the derived columns.
        rules: The rules of one version.
    """
    hit = _hits(request, rules["blocking"])
    first = hit.idxmax(axis=1).where(hit.any(axis=1), "")
    return first.astype(str)


def scoring_rules(features: pd.DataFrame, rules: dict) -> tuple[np.ndarray, list[str]]:
    """Returns each row's rule score and the id of the rule that gave it.

    A row that matches several rules gets the highest score, and a row that matches none gets 0 and an
    empty rule.

    Args:
        features: The rows' features.
        rules: The rules of one version.
    """
    hit = _hits(features, rules["scoring"])
    scores = np.zeros(len(features))
    names = [""] * len(features)
    for rule in rules["scoring"]:
        better = hit[rule["id"]].to_numpy() & (rule["score"] > scores)
        scores = np.where(better, rule["score"], scores)
        names = [rule["id"] if b else n for b, n in zip(better, names)]
    return scores, names


def read_features(
    frame: pd.DataFrame, references: dict[str, str], url: str
) -> pd.DataFrame:
    """Reads features by reference, such as `merchant_risk:risk_7d`, for each row's card, merchant and transaction.

    Args:
        frame: The requests, with `card_id`, `merchant_id`, `txn_id`, `amount` and `event_time_millis`.
        references: Each feature name mapped to its `view:name` reference.
        url: The feature server's address.

    Raises:
        RuntimeError: When the server does not answer with 200 or returns another number of rows.
    """
    reply = requests.post(
        f"{url}/get-online-features",
        json={
            "features": list(references.values()),
            "entities": {
                "card_id": frame["card_id"].tolist(),
                "merchant_id": frame["merchant_id"].tolist(),
                TXN_KEY: frame[TXN_KEY].tolist(),
                # The request context is computed from these two and the windows.
                "amount": frame["amount"].astype(float).tolist(),
                "event_time_millis": frame["event_time_millis"]
                .astype("int64")
                .tolist(),
            },
        },
        timeout=30,
    )
    if reply.status_code != 200:
        raise RuntimeError(
            f"feature server answered {reply.status_code}: {reply.text[:200]}"
        )
    body = reply.json()
    got = len(body["results"][0]["values"]) if body["results"] else 0
    if got != len(frame):
        raise RuntimeError(f"asked for {len(frame)} rows and got {got}")
    columns = {
        name: res["values"]
        for name, res in zip(body["metadata"]["feature_names"], body["results"])
    }
    out = pd.DataFrame(columns, index=frame.index)
    # A column of nothing but nulls, such as the windows of a late transaction, is an object column.
    empty = out.columns[out.isna().all()]
    out[empty] = out[empty].astype(float)
    return out[[ref.split(":")[1] for ref in references.values()]].set_axis(
        list(references), axis=1
    )


class FraudModel(mlflow.pyfunc.PythonModel):
    """Scores a transaction: its calibrated fraud probability, its rule score and the features that drove it."""

    def load_context(self, context):
        """Loads the encoder, booster, calibrator, rules and settings that training logged with the model."""
        with open(context.artifacts["config"]) as handle:
            self.config = json.load(handle)
        with open(context.artifacts["encoder"], "rb") as handle:
            self.encoder = pickle.load(handle)
        with open(context.artifacts["calibrator"], "rb") as handle:
            self.calibrator = pickle.load(handle)
        self.booster = xgb.Booster()
        self.booster.load_model(context.artifacts["booster"])
        self.rules = load_rules(context.artifacts["rules"])
        self.url = os.environ.get("FEATURE_SERVER", _FEATURE_SERVER)
        self.others: dict[str, mlflow.pyfunc.PyFuncModel] = {}

    def raw_frame(self, model_input: pd.DataFrame) -> pd.DataFrame:
        """Returns the encoder's input columns for the requests.

        A feature that the request carries is used as it is. The others come from the feature server,
        and the server is not called when the request carries them all.
        """
        features = self.config["features"]
        references = self.config["references"]
        absent = pd.Index(list(references)).difference(model_input.columns, sort=False)
        missing = {name: references[name] for name in absent}
        served = model_input[
            pd.Index(features).intersection(model_input.columns, sort=False)
        ]
        if missing:
            served = pd.concat(
                [
                    served.reset_index(drop=True),
                    read_features(model_input, missing, self.url).reset_index(
                        drop=True
                    ),
                ],
                axis=1,
            )
        merged = pd.concat(
            [
                model_input[PASSED].reset_index(drop=True),
                served.reset_index(drop=True)[features],
            ],
            axis=1,
        )
        return derive(merged)

    def predict(
        self, context, model_input: pd.DataFrame, params: dict | None = None
    ) -> pd.DataFrame:
        """Returns the scores for each request row.

        Args:
            model_input: One row for each transaction, with the serving keys and the passed features.
            params: `rules_version`, the version of the rules file (the newest by default), and
                `model_version`, a registered version to score with instead of this container's own.

        Raises:
            ValueError: When a row has no card or no merchant, or the rules file lacks the version.
        """
        params = params or {}
        version = params.get("model_version")
        if version:
            return self.other(str(version)).predict(
                model_input, params={"rules_version": params.get("rules_version", "")}
            )
        missing = model_input[SERVING_KEYS].isna() | (model_input[SERVING_KEYS] == "")
        if missing.to_numpy().any():
            raise ValueError("every request needs a card_id and a merchant_id")
        reads = not set(self.config["references"]) <= set(model_input.columns)
        if reads and (TXN_KEY not in model_input or model_input[TXN_KEY].isna().any()):
            raise ValueError("a request whose features are read needs a txn_id")
        rules = rules_of(self.rules, params.get("rules_version"))
        raw = self.raw_frame(model_input)
        encoded = encode(
            raw, self.encoder, self.config["encoder_input"], self.config["selected"]
        )
        score = self.calibrator.predict(probability(self.booster, encoded)).astype(
            float
        )
        rule_score, rule = scoring_rules(raw, rules)
        drivers = _top_drivers(encoded, _contributions(self.booster, encoded))
        out = pd.DataFrame(
            {
                "model_score": score,
                "rule_score": rule_score,
                "rule": rule,
                "risk": np.maximum(score, rule_score),
                "rules_version": rules["id"],
            }
        )
        out["features"] = used_features(raw, self.config["features"])
        for number in range(DRIVERS):
            out[f"driver_{number + 1}"] = [row[number] for row in drivers]
        return out

    def other(self, version: str) -> "mlflow.pyfunc.PyFuncModel":
        """Loads a registered version of this model from the registry, once, and returns it."""
        if version not in self.others:
            self.others[version] = mlflow.pyfunc.load_model(
                f"models:/{MODEL_NAME}/{version}"
            )
        return self.others[version]


set_model(FraudModel())
