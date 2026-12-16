import numpy as np
import pandas as pd
from ccfraud.training import preprocess


def frame(categories: list[str], amounts) -> pd.DataFrame:
    return pd.DataFrame({"category": categories, "amount": list(amounts)})


def test_the_encoder_is_fitted_on_the_training_split_only():
    train = frame(["Food"] * 60 + ["Fuel"] * 38 + ["Rare"] * 2, range(100))
    encoder = preprocess.fit_encoder(train, ["category", "amount"])
    # A category that only a later split holds is unseen: it must land in the infrequent column.
    later = frame(["Casino"], [5])
    out = encoder.transform(later[["category", "amount"]])
    assert out["category_infrequent_sklearn"].iloc[0] == 1
    assert "category_Casino" not in out.columns


def test_a_rare_training_category_is_encoded_as_infrequent():
    train = frame(["Food"] * 60 + ["Fuel"] * 38 + ["Rare"] * 2, range(100))
    encoder = preprocess.fit_encoder(train, ["category", "amount"])
    out = encoder.transform(frame(["Rare"], [1])[["category", "amount"]])
    assert out["category_infrequent_sklearn"].iloc[0] == 1


def test_features_below_the_cut_are_dropped():
    rng = np.random.default_rng(0)
    # About 3 in 100 are fraud, as in the training set.
    label = pd.Series((rng.random(6000) < 0.03).astype(int))
    encoded = pd.DataFrame(
        {
            "signal": label * 5.0 + rng.normal(0, 0.3, 6000),
            "noise": rng.normal(size=6000),
        }
    )
    information = preprocess.mutual_information(encoded, label)
    kept, dropped = preprocess.select(information, cut=0.01)
    assert kept == ["signal"]
    assert dropped == ["noise"]
