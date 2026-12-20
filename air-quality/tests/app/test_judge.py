"""The judge goes to Ollama only for a local model, and takes MLflow's form of the model name."""

import pytest

from airq.app import judge


@pytest.mark.parametrize(
    ("model", "local"),
    [("ollama:qwen3.5:9b-q4_K_M", True), ("anthropic:claude-sonnet-4-5", False)],
)
def test_only_a_local_judge_goes_to_ollama_with_thinking_off(monkeypatch, model, local):
    made = {}
    monkeypatch.setattr(judge, "make_judge", lambda **kwargs: made.update(kwargs))
    monkeypatch.setattr(judge, "judge_examples", lambda: "")
    judge.judge(model)
    provider, _, name = model.partition(":")
    assert made["model"] == f"{provider}:/{name}"
    assert (made["base_url"] is not None) == local
    assert ("reasoning_effort" in made["inference_params"]) == local
    assert made["inference_params"]["max_tokens"] == 2000


def test_mlflow_name_accepts_both_forms():
    assert judge.mlflow_name("ollama:qwen3:4b-instruct") == "ollama:/qwen3:4b-instruct"
    assert judge.mlflow_name("ollama:/qwen3:4b-instruct") == "ollama:/qwen3:4b-instruct"
