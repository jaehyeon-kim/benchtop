"""`set-model` stores only the model settings and keys that the shell sets, in one Airflow Variable."""

import json

from airq.stores import airflow


class _Reply:
    def __init__(self, status_code: int):
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_set_model_stores_only_the_settings_this_shell_sets(monkeypatch):
    sent = []

    def fake_patch(url, json, **kwargs):
        sent.append(("patch", url, json))
        return _Reply(404)

    def fake_post(url, json, **kwargs):
        sent.append(("post", url, json))
        return _Reply(200)

    for name in airflow.model_env.NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AIRQ_MODEL", "anthropic:claude-sonnet-4-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(airflow.requests, "patch", fake_patch)
    monkeypatch.setattr(airflow.requests, "post", fake_post)
    monkeypatch.setattr(airflow, "headers", dict)
    assert airflow.set_model() == ["AIRQ_MODEL", "ANTHROPIC_API_KEY"]
    # A Variable that does not exist yet answers 404 to the update, so it is created.
    assert [call[0] for call in sent] == ["patch", "post"]
    body = sent[1][2]
    assert body["key"] == "airq_model_secret"
    assert json.loads(body["value"]) == {
        "AIRQ_MODEL": "anthropic:claude-sonnet-4-5",
        "ANTHROPIC_API_KEY": "test-key",
    }
