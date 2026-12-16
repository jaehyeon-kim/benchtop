"""Tests for the Airflow client's wait for a DAG that Airflow has not listed yet."""

import pytest
from ccfraud.stores import airflow


class _Reply:
    def __init__(self, status_code: int):
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def _patch(monkeypatch, codes: list[int]) -> list[int]:
    calls = []

    def fake_patch(*args, **kwargs):
        calls.append(1)
        return _Reply(codes[min(len(calls), len(codes)) - 1])

    monkeypatch.setattr(airflow.requests, "patch", fake_patch)
    monkeypatch.setattr(airflow, "_headers", dict)
    monkeypatch.setattr(airflow.time, "sleep", lambda _: None)
    return calls


def test_unpause_waits_until_the_dag_is_listed(monkeypatch):
    calls = _patch(monkeypatch, [404, 404, 200])
    airflow._unpause("ccfraud_features", wait_seconds=60)
    assert len(calls) == 3


def test_unpause_names_the_upload_when_the_dag_never_appears(monkeypatch):
    _patch(monkeypatch, [404])
    with pytest.raises(LookupError, match="upload-dags"):
        airflow._unpause("ccfraud_features", wait_seconds=0)


def test_unpause_raises_other_errors_at_once(monkeypatch):
    calls = _patch(monkeypatch, [500])
    with pytest.raises(RuntimeError):
        airflow._unpause("ccfraud_features", wait_seconds=60)
    assert len(calls) == 1
