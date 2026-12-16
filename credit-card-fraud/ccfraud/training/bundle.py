"""What a run logs for serving: the encoder, booster, calibrator, rules and settings, and the served model itself."""

import json
import pickle
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mlflow
import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, DataType, ParamSchema, ParamSpec, Schema
from sklearn.compose import ColumnTransformer

from ccfraud.core import config
from ccfraud.serving import model as serving
from ccfraud.training import dataset
from ccfraud.training.scorer import Scorer

_MODEL_FILE = Path(serving.__file__)
# The files of the served model: the name `FraudModel.load_context` reads each by, and the file.
_FILES = {
    "encoder": "encoder.pkl",
    "calibrator": "calibrator.pkl",
    "booster": "booster.json",
    "rules": "rules.yaml",
    "config": "config.json",
}
_PIP_REQUIREMENTS = [
    "mlflow==3.18.0",
    "xgboost==3.2.0",
    "scikit-learn==1.9.1",
    f"pandas=={pd.__version__}",
    f"numpy=={np.__version__}",
    f"requests=={requests.__version__}",
    "pyyaml",
]
# Features that are text. Every other feature is a number.
_TEXT_FEATURES = {"category"}


@dataclass(frozen=True)
class Columns:
    """The column lists of a model.

    Attributes:
        features: The features that Feast serves or the client computes.
        encoder_input: The columns the encoder takes: the passed, derived and served ones.
        selected: The encoded columns the booster uses.
    """

    features: list[str]
    encoder_input: list[str]
    selected: list[str]


class Parts(NamedTuple):
    """What a run logged under `bundle/`: the fitted encoder and the saved settings."""

    encoder: ColumnTransformer
    saved: dict


def _signature(features: list[str]) -> ModelSignature:
    """Returns the served model's signature.

    A request must carry the serving keys and the passed features. The Feast features are optional:
    a request that has them all is scored on them, and a feature that the request lacks and the feature
    server holds is read from it. `rules_version` and `model_version` are parameters, both empty by
    default: empty means the newest rules and this container's own model.
    """
    inputs = [
        ColSpec(DataType.string, "card_id"),
        ColSpec(DataType.string, "merchant_id"),
        ColSpec(DataType.double, "amount"),
        ColSpec(DataType.boolean, "card_present"),
        ColSpec(DataType.long, "event_time_millis"),
        # Optional: a request that carries no logged features needs it, to read them from the feature server.
        ColSpec(DataType.string, "txn_id", required=False),
    ]
    for name in features:
        kind = DataType.string if name in _TEXT_FEATURES else DataType.double
        inputs.append(ColSpec(kind, name, required=False))
    outputs = [
        ColSpec(DataType.double, "model_score"),
        ColSpec(DataType.double, "rule_score"),
        ColSpec(DataType.string, "rule"),
        ColSpec(DataType.double, "risk"),
        ColSpec(DataType.string, "rules_version"),
        ColSpec(DataType.string, "features"),
    ]
    outputs += [
        ColSpec(DataType.string, f"driver_{n}") for n in range(1, serving.DRIVERS + 1)
    ]
    return ModelSignature(
        inputs=Schema(inputs),
        outputs=Schema(outputs),
        params=ParamSchema(
            [
                ParamSpec("rules_version", DataType.string, ""),
                ParamSpec("model_version", DataType.string, ""),
            ]
        ),
    )


def _dump(fitted, path: Path) -> None:
    """Writes a fitted object with the standard library's pickle.

    joblib's pickler is the pure-Python one, which `dill` replaces when it is imported, as it is in
    Airflow. dill writes a `slice` in the encoder as a dill type, which the model server cannot load
    because it has no dill. The standard library's `pickle.dump` uses the C pickler, which dill leaves alone.

    Args:
        fitted: The encoder or the calibrator.
        path: The file to write.
    """
    with open(path, "wb") as handle:
        pickle.dump(fitted, handle)


def log_bundle(
    encoder,
    booster: xgb.Booster,
    calibrator,
    settings: dict,
    columns: Columns,
) -> None:
    """Logs the parts of the model under `bundle/`, the `scorer` for evaluation and the served `model`.

    Args:
        encoder: The fitted encoder.
        booster: The trained booster.
        calibrator: The fitted calibrator.
        settings: The best trial's settings.
        columns: The column lists the model uses.
    """
    parts = {
        "feature_service": config.FEATURE_SERVICE,
        "features": columns.features,
        "references": dataset.references(),
        "encoder_input": columns.encoder_input,
        "selected": columns.selected,
        "settings": settings,
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        _dump(encoder, path / "encoder.pkl")
        _dump(calibrator, path / "calibrator.pkl")
        booster.save_model(str(path / "booster.json"))
        shutil.copy(config.RULES_FILE, path / "rules.yaml")
        (path / "config.json").write_text(json.dumps(parts, indent=2))
        mlflow.log_artifacts(str(path), "bundle")
        mlflow.sklearn.log_model(
            Scorer(booster, calibrator, columns.selected),
            "scorer",
            serialization_format="cloudpickle",
        )
        artifacts = {name: str(path / file) for name, file in _FILES.items()}
        mlflow.pyfunc.log_model(
            "model",
            python_model=str(_MODEL_FILE),
            artifacts=artifacts,
            signature=_signature(columns.features),
            pip_requirements=_PIP_REQUIREMENTS,
        )


def load_parts(run_id: str) -> Parts:
    """Loads the encoder and the settings that a run logged under `bundle/`."""
    folder = Path(mlflow.artifacts.download_artifacts(f"runs:/{run_id}/bundle"))
    saved = json.loads((folder / "config.json").read_text())
    with open(folder / "encoder.pkl", "rb") as handle:
        return Parts(pickle.load(handle), saved)
