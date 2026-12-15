"""A model's input columns come in the order it was trained on, whichever views provide them."""

import pytest

from airq.training import dataset


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_the_columns_of_the_views_are_the_columns_the_model_trained_on(name):
    feature_set = dataset.FEATURE_SETS[name]
    assert dataset.columns_for(feature_set.views) == list(feature_set.columns)


def test_the_weekend_flag_comes_after_the_weather():
    assert dataset.columns_for(("weather_v1", "calendar_v2"))[-1] == "is_weekend"
