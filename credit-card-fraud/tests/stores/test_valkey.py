"""The raw-transaction store, against a small in-memory stand-in for Valkey."""

import json

from ccfraud.feature import request_time
from ccfraud.stores import valkey


class FakeValkey:
    """Holds sorted sets and expiry times, and runs a pipeline as direct calls."""

    def __init__(self) -> None:
        self.sets: dict[str, dict[str, float]] = {}
        self.ttl: dict[str, int] = {}

    def pipeline(self):
        return self

    def execute(self):
        return []

    def zadd(self, key, mapping):
        self.sets.setdefault(key, {}).update(mapping)

    def zremrangebyscore(self, key, low, high):
        members = self.sets.get(key, {})
        for member in [m for m, s in members.items() if s <= high]:
            del members[member]

    def expire(self, key, seconds):
        self.ttl[key] = seconds

    def zrangebyscore(self, key, low, high):
        members = self.sets.get(key, {})
        return [
            m
            for m, s in sorted(members.items(), key=lambda i: i[1])
            if low <= s <= high
        ]


def txn(txn_id: str, at: int, amount: float = 1.0) -> dict:
    return {
        "txn_id": txn_id, "card_id": "C1", "event_time_millis": at, "amount": amount,
        "lat": 51.5, "lon": -0.1,
    }  # fmt: skip


def test_a_card_has_its_own_key_with_the_prefix_and_a_ttl_of_the_longest_window_and_a_day():
    conn = FakeValkey()
    valkey.add(conn, txn("a", 1000))
    assert list(conn.sets) == ["ccfraud:check:C1"]
    assert conn.ttl["ccfraud:check:C1"] == 8 * 24 * 3600
    assert valkey.TTL_SECONDS > request_time.LONGEST_MS / 1000


def test_a_transaction_older_than_the_longest_window_is_dropped_when_a_newer_one_is_added():
    conn = FakeValkey()
    valkey.add(conn, txn("old", 0))
    valkey.add(conn, txn("new", request_time.LONGEST_MS + 5000))
    stored = [json.loads(m)["txn_id"] for m in conn.sets["ccfraud:check:C1"]]
    assert stored == ["new"]


def test_features_read_the_history_then_store_the_transaction():
    conn = FakeValkey()
    first = valkey.features(conn, txn("a", 1000, 5.0))
    second = valkey.features(conn, txn("b", 61_000, 7.0))
    assert first["count_10m"] == 1
    assert (second["count_10m"], second["sum_10m"]) == (2, 12.0)
    assert second["time_since_last_trans"] == 60


def test_a_transaction_is_not_counted_against_itself_when_it_is_scored_twice():
    conn = FakeValkey()
    valkey.features(conn, txn("a", 1000, 5.0))
    again = valkey.features(conn, txn("a", 1000, 5.0))
    assert again["count_10m"] == 1


def test_without_store_the_transaction_is_not_kept():
    conn = FakeValkey()
    valkey.features(conn, txn("a", 1000), store=False)
    assert conn.sets == {}
