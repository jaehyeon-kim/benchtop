"""Clearing the streaming values: only the `card_windows` view, taken from the registry."""

from ccfraud.stores import feature_store


class FakeStore:
    config = "the repo config"

    def get_feature_view(self, name: str) -> str:
        return f"{name} from the registry"


def test_the_card_windows_values_are_deleted_through_the_view_the_registry_resolved(
    monkeypatch,
):
    deleted = []

    class FakeRedis:
        def delete_table(self, config, view):
            deleted.append((config, view))

    monkeypatch.setattr(feature_store, "get_store", FakeStore)
    monkeypatch.setattr(feature_store, "RedisOnlineStore", FakeRedis)
    feature_store.clear_card_windows()
    assert deleted == [("the repo config", "card_windows from the registry")]
