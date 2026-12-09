import pytest

from airq.stores import airflow, model_registry


@pytest.fixture
def registry(monkeypatch):
    """Replaces the MLflow aliases and Airflow's asset event with a dict and a list."""
    aliases = {"champion": 1, "challenger": 3}
    events = []
    monkeypatch.setattr(model_registry, "versions", lambda: dict(aliases))
    monkeypatch.setattr(
        model_registry,
        "set_alias",
        lambda role, version: aliases.update({role: version}),
    )
    monkeypatch.setattr(
        airflow, "update_asset", lambda *args: events.append(args) or True
    )
    return aliases, events


def test_promote_swaps_the_champion_and_the_challenger(registry):
    """Verify that promotion makes the challenger the champion and the champion the challenger."""
    aliases, events = registry
    model_registry.promote()
    assert aliases == {"champion": 3, "challenger": 1}
    assert len(events) == 1


def test_promote_without_a_challenger_stops(registry):
    """Verify that promotion refuses, and changes nothing, when there is no challenger."""
    aliases, events = registry
    del aliases["challenger"]
    with pytest.raises(LookupError, match="challenger"):
        model_registry.promote()
    assert aliases == {"champion": 1}
    assert events == []
