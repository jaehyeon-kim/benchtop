import importlib.util

import pandas as pd
import pytest
from ccfraud.training import evaluate


def test_an_explanation_without_shap_fails_instead_of_logging_nothing(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="shap"):
        evaluate.explain("models:/m-1", pd.DataFrame({"a": [1]}), pd.Series([1]))
