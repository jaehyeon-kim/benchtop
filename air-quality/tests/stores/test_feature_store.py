import re

from feast.diff.registry_diff import (
    FeastObjectDiff,
    FeastObjectType,
    RegistryDiff,
    TransitionType,
)

from airq.stores import feature_store

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def diff(
    name: str, kind: FeastObjectType, transition: TransitionType
) -> FeastObjectDiff:
    return FeastObjectDiff(name, kind, None, None, [], transition)


class FakeStore:
    """Answers `plan` with a diff whose items come in the order Feast's sets happen to give."""

    def plan(self, _contents):
        registry_diff = RegistryDiff()
        for item in (
            diff("weather_v1", FeastObjectType.FEATURE_VIEW, TransitionType.CREATE),
            diff("station", FeastObjectType.ENTITY, TransitionType.CREATE),
            diff("airq", FeastObjectType.PROJECT, TransitionType.CREATE),
            diff("lead", FeastObjectType.ENTITY, TransitionType.CREATE),
        ):
            registry_diff.add_feast_object_diff(item)
        return registry_diff, None, None


def test_plan_prints_the_project_first_then_each_kind_by_name(monkeypatch):
    """Verify that plan prints the same order however Feast orders its diff."""
    monkeypatch.setattr(feature_store, "get_store", FakeStore)
    monkeypatch.setattr(feature_store, "repo_contents", lambda _version: None)
    lines = ANSI.sub("", feature_store.plan("v1")).splitlines()
    assert lines == [
        "Created project airq",
        "Created entity lead",
        "Created entity station",
        "Created feature view weather_v1",
        "Unchanged: ",
    ]
