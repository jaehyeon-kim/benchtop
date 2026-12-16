"""The isotonic calibrator, so that investigators see a probability.

The calibrator is fitted on out-of-fold scores: each is the score of a model that had not seen the
row, as the registered model will score the week after its cutoff. The cards are ranked by their
score, so calibration changes what a score means and not who is in the top k.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def fit_calibrator(raw: np.ndarray, label: pd.Series) -> IsotonicRegression:
    """Fits an isotonic regression from the booster's probabilities to the observed fraud rate.

    Args:
        raw: The booster's probabilities.
        label: The labels.
    """
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    return calibrator.fit(raw, label)


def identity() -> IsotonicRegression:
    """Returns a calibrator that leaves a probability as it is, for a model that is only ranked."""
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    return calibrator.fit([0.0, 1.0], [0.0, 1.0])
