"""The booster and calibrator as one scikit-learn style object, for `mlflow.models.evaluate`.

The evaluator needs a model that predicts class labels and probabilities from numbers, and the SHAP
evaluator explains a callable. The input is the encoded, selected columns, so every column is
numeric. The scores come from the functions that the served model uses.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from ccfraud.serving import model as serving

# The evaluator's class predictions use this probability. The gate reads the scores, not the classes.
_CLASS_CUT = 0.5


class Scorer:
    """Calibrated fraud scores for encoded feature rows."""

    def __init__(
        self,
        booster: xgb.Booster,
        calibrator: IsotonicRegression,
        columns: list[str],
    ):
        self.booster = booster
        self.calibrator = calibrator
        self.columns = columns
        self.classes_ = np.array([0, 1])

    def frame(self, x) -> pd.DataFrame:
        """Returns the input as a frame with the model's columns. SHAP passes a plain array."""
        if isinstance(x, pd.DataFrame):
            return x[self.columns]
        return pd.DataFrame(np.asarray(x), columns=self.columns)

    def __call__(self, x) -> np.ndarray:
        """Returns the calibrated fraud probability of each row."""
        raw = serving.probability(self.booster, self.frame(x))
        return self.calibrator.predict(raw)

    def predict_proba(self, x, validate_features: bool = False) -> np.ndarray:
        """Returns the probability of each class, as scikit-learn does.

        Args:
            x: The encoded rows.
            validate_features: Accepted for scikit-learn's interface and ignored.
        """
        score = self(x)
        return np.column_stack([1 - score, score])

    def score(self, x, y, sample_weight=None) -> float:
        """Returns the accuracy of the class predictions, as scikit-learn classifiers do.

        Args:
            x: The encoded rows.
            y: The labels.
            sample_weight: Accepted for scikit-learn's interface and ignored.
        """
        return float((self.predict(x) == np.asarray(y)).mean())

    def predict(self, x, validate_features: bool = False) -> np.ndarray:
        """Returns 1 for each row whose probability is at or above `_CLASS_CUT` and 0 for the others.

        Args:
            x: The encoded rows.
            validate_features: Accepted for scikit-learn's interface and ignored.
        """
        return (self(x) >= _CLASS_CUT).astype(int)
