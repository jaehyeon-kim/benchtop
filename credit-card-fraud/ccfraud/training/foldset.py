"""The prequential folds of a training run: each fold's encoded blocks and the labels known then."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from ccfraud.core import config
from ccfraud.serving import model as serving
from ccfraud.training import blocks, dataset, preprocess, tune


@dataclass(frozen=True)
class Encoded:
    """A block of rows as a fitted encoder and feature selection make them."""

    encoder: ColumnTransformer
    x: pd.DataFrame
    full: pd.DataFrame
    kept: list[str]
    dropped: list[str]
    information: pd.Series


@dataclass(frozen=True)
class Fold:
    """A prequential fold's data, the encoder that was fitted on its training block and its true training labels.

    The data's training labels are shuffled for a run that must fail the gate. The true labels are
    what the champion's settings are fitted on, so the gate compares against a real model.
    """

    data: tune.FoldData
    fitted: Encoded
    true_y_train: pd.Series


def encode_block(train: pd.DataFrame, label: pd.Series, columns: list[str]) -> Encoded:
    """Fits the encoder and the feature selection on a training block and encodes it."""
    encoder = preprocess.fit_encoder(serving.derive(train), columns)
    encoded = serving.encode(serving.derive(train), encoder, columns, None)
    information = preprocess.mutual_information(encoded, label)
    chosen = preprocess.select(information)
    return Encoded(
        encoder, encoded[chosen.kept], encoded, chosen.kept, chosen.dropped, information
    )


def apply_encoding(
    rows: pd.DataFrame, fitted: Encoded, columns: list[str]
) -> pd.DataFrame:
    """Encodes rows with an encoder and selection that a training block fitted."""
    return serving.encode(serving.derive(rows), fitted.encoder, columns, fitted.kept)


def encode_all(rows: pd.DataFrame, fitted: Encoded, columns: list[str]) -> pd.DataFrame:
    """Encodes rows with the fitted encoder and keeps every column, the dropped ones too."""
    return serving.encode(serving.derive(rows), fitted.encoder, columns, None)


def shuffled(label: pd.Series) -> pd.Series:
    """Returns the labels in a random order, which makes a model that must fail the gate."""
    return pd.Series(
        np.random.default_rng(tune.SEED).permutation(label.to_numpy()),
        index=label.index,
    )


def fold_data(
    tset: dataset.TrainingSet, fold: blocks.Fold, columns: list[str], worse: bool
) -> Fold:
    """Builds one prequential fold: its encoded blocks and the labels known then.

    The training block's labels are the feedback known when the validation block starts, and the
    validation block's are the feedback known at the cutoff.

    Args:
        tset: The training set.
        fold: The block boundaries of the fold.
        columns: The encoder's input columns.
        worse: Whether to shuffle the training labels.
    """
    start = config.START_MS + fold.valid_start_day * config.DAY_MS
    train = tset.days(0, fold.train_end_day)
    valid = tset.days(fold.valid_start_day, fold.valid_end_day)
    y_train = tset.labels(train, start)
    fitted = encode_block(train, y_train, columns)
    data = tune.FoldData(
        x_train=fitted.x,
        y_train=shuffled(y_train) if worse else y_train,
        x_valid=apply_encoding(valid, fitted, columns),
        y_valid=tset.labels(valid),
        cards=valid[["day", "card_id"]],
    )
    return Fold(data, fitted, y_train)
