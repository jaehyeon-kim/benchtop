"""The model-dependent transformations: the one-hot encoder and the choice of features by mutual information.

Both are fitted on the training split only, so nothing about the later splits reaches them.
"""

from typing import NamedTuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OneHotEncoder

_CATEGORICAL = ["category"]
# A category seen in under this share of the training rows is encoded as `infrequent`, and so is a
# category the encoder never saw.
_MIN_FREQUENCY = 0.08
# A feature whose mutual information with the label is below this is dropped. The logged values do
# not separate the features that carry the simulation's fraud from the others: `debt_end_prev_month`
# is drawn at random for each card and scores 0.008 to 0.013, while `distance_km` (0.003 to 0.005),
# `amount` and the first model's merchant risks (0 to 0.0002) carry a signal and score lower. A cut
# of 0.005 therefore dropped 22 of 34 features and cost a lot: on the cutoff-49 gate block the model
# scored AP 0.066 and CP@k 0.129 against AP 0.195 and CP@k 0.371 with every feature. Measured with
# `train.train` at cutoff 49 (one run for each cut, so the figures carry the noise of the search): a cut
# of 0.002 kept 22 features, gate AP 0.166, CP@k 0.229; 0.001 kept 28, AP 0.367, CP@k 0.714; and 0
# kept all 34, AP 0.324, CP@k 0.614. The cut is the lowest of these that still drops features with no
# information at all.
_MI_CUT = 0.001


class Selection(NamedTuple):
    """The columns kept and dropped by their mutual information, each largest information first."""

    kept: list[str]
    dropped: list[str]


def fit_encoder(train: pd.DataFrame, columns: list[str]) -> ColumnTransformer:
    """Fits the one-hot encoder of the categorical column on the training split.

    Numeric columns pass through unchanged, and missing values stay missing for XGBoost to route.

    Args:
        train: The training block.
        columns: The columns the encoder takes.
    """
    encoder = ColumnTransformer(
        [
            (
                "onehot",
                OneHotEncoder(
                    min_frequency=_MIN_FREQUENCY,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                _CATEGORICAL,
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    encoder.set_output(transform="pandas")
    return encoder.fit(train[columns])


def mutual_information(encoded: pd.DataFrame, label: pd.Series) -> pd.Series:
    """Returns the mutual information of each encoded column with the label, largest first.

    Missing values are replaced by -1 for this estimate only, because the estimator needs numbers.

    Args:
        encoded: The encoded columns.
        label: The labels.
    """
    scores = mutual_info_classif(encoded.fillna(-1), label, random_state=0)
    return pd.Series(scores, index=encoded.columns).sort_values(ascending=False)


def select(information: pd.Series, cut: float = _MI_CUT) -> Selection:
    """Returns the columns at or above the cut and the dropped ones, each largest information first.

    Args:
        information: The mutual information of each column.
        cut: The lowest information a column may have to be kept.
    """
    above = information >= cut
    return Selection(list(information.index[above]), list(information.index[~above]))
