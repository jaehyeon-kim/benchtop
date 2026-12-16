from types import SimpleNamespace

import pytest
from ccfraud.training import registry


class FakeClient:
    def __init__(self):
        self.aliases = {}
        self.tags = {}

    def set_model_version_tag(self, name, version, key, value):
        self.tags[(version, key)] = value

    def update_model_version(self, name, version, description):
        pass

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version


@pytest.fixture
def fake(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(registry, "client", lambda: fake)
    monkeypatch.setattr(
        registry,
        "alias_version",
        lambda alias: (
            SimpleNamespace(
                version=fake.aliases[alias],
                tags={
                    "validation_status": fake.tags.get(
                        (fake.aliases[alias], "validation_status")
                    )
                },
            )
            if alias in fake.aliases
            else None
        ),
    )
    return fake


def version(number: str):
    return SimpleNamespace(version=number)


def test_the_first_version_that_passes_becomes_the_champion_too(fake):
    registry.finish_registration(version("1"), True, "", "card")
    assert fake.aliases == {"challenger": "1", "champion": "1"}


def test_a_later_version_that_passes_waits_as_the_challenger(fake):
    registry.finish_registration(version("1"), True, "", "card")
    registry.finish_registration(version("2"), True, "", "card")
    assert fake.aliases == {"challenger": "2", "champion": "1"}
    assert fake.tags[("2", "validation_status")] == "passed"


def test_a_version_that_fails_never_becomes_the_champion(fake):
    registry.finish_registration(version("1"), True, "", "card")
    registry.finish_registration(
        version("2"), False, "PR-AUC too low", "card", promote=True
    )
    assert fake.aliases["champion"] == "1"
    assert fake.tags[("2", "validation_status")] == "failed"


def test_promoting_moves_the_champion_to_a_challenger_that_passed(fake):
    registry.finish_registration(version("1"), True, "", "card")
    registry.finish_registration(version("2"), True, "", "card")
    registry.promote_challenger()
    assert fake.aliases["champion"] == "2"


def test_a_skipped_retrain_gives_the_aliases_back_to_its_passing_version(fake):
    fake.search_model_versions = lambda query: [
        SimpleNamespace(version="3", tags={"validation_status": "passed"}),
        SimpleNamespace(version="4", tags={"validation_status": "failed"}),
    ]
    registry.restore_aliases("run")
    assert fake.aliases == {"challenger": "3", "champion": "3"}


def test_a_skipped_retrain_makes_its_version_the_challenger_and_leaves_the_champion(
    fake,
):
    registry.finish_registration(version("1"), True, "", "card")
    fake.search_model_versions = lambda query: [
        SimpleNamespace(version="3", tags={"validation_status": "passed"})
    ]
    registry.restore_aliases("run")
    assert fake.aliases == {"challenger": "3", "champion": "1"}


def test_a_rerun_of_an_earlier_cutoff_changes_no_alias(fake):
    registry.finish_registration(version("5"), True, "", "card")
    fake.search_model_versions = lambda query: [
        SimpleNamespace(version="3", tags={"validation_status": "passed"})
    ]
    registry.restore_aliases("run")
    assert fake.aliases == {"challenger": "5", "champion": "5"}


def test_a_version_that_fails_gets_no_alias_so_it_cannot_be_promoted(fake):
    registry.finish_registration(version("1"), True, "", "card")
    registry.finish_registration(version("2"), False, "no", "card")
    assert fake.aliases == {"challenger": "1", "champion": "1"}
