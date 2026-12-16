import numpy as np
from ccfraud.training import calibrate


def test_the_identity_calibrator_returns_the_scores_it_is_given():
    raw = np.array([0.1, 0.5, 0.9])
    assert calibrate.identity().predict(raw).tolist() == raw.tolist()
