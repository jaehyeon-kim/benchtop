"""Valkey as the store of each card's recent raw transactions, for the shift-right path.

This is the store of the shift-right comparison in Streaming features: `ccfraud.feature.verify` computes
the window features at request time from it and compares them with Flink's. The scoring client does not
use it, because the served model reads the features from `feast-serve`. Each card has one sorted set
under a key prefix, `ccfraud:check:<card_id>` for the check. The score of a member is the
transaction's event time in milliseconds, so a window is one range read. Feast keeps its online
values in the same Valkey under other keys.
"""

import json

import redis

from ccfraud.core import config
from ccfraud.feature import request_time

# The check in `ccfraud.feature.verify` stores the transactions of its cards under this prefix.
CHECK_PREFIX = "ccfraud:check:"
_PREFIX = CHECK_PREFIX
# A card's set expires this long after its last write. It is the longest window plus a day, so a
# card that stops transacting loses its history, and a card that continues never has a gap.
TTL_SECONDS = 8 * 24 * 3600
STORED = ("txn_id", "event_time_millis", "amount", "lat", "lon")


def client() -> redis.Redis:
    """Returns a client of the odctl Valkey, as your machine reaches it, with replies as text."""
    return redis.Redis(
        host=config.VALKEY_HOST,
        port=config.VALKEY_PORT,
        username=config.VALKEY_USER,
        password=config.VALKEY_PASSWORD,
        decode_responses=True,
    )


def key(card_id: str, prefix: str = _PREFIX) -> str:
    """Returns the key of a card's set of raw transactions.

    Args:
        card_id: The card.
        prefix: The key's prefix.
    """
    return f"{prefix}{card_id}"


def add(conn: redis.Redis, txn: dict, prefix: str = _PREFIX) -> None:
    """Stores a transaction, drops the card's transactions older than the longest window, and sets the TTL.

    The member holds the transaction's fields as JSON. A transaction stored twice, with the same
    fields, is one member.

    Args:
        conn: The Valkey connection.
        txn: The transaction, as a dict.
        prefix: The key's prefix.
    """
    card_key = key(txn["card_id"], prefix)
    member = json.dumps({name: txn[name] for name in STORED}, sort_keys=True)
    pipe = conn.pipeline()
    pipe.zadd(card_key, {member: txn["event_time_millis"]})
    pipe.zremrangebyscore(
        card_key, "-inf", txn["event_time_millis"] - request_time.LONGEST_MS - 1
    )
    pipe.expire(card_key, TTL_SECONDS)
    pipe.execute()


def _history(
    conn: redis.Redis, card_id: str, until_ms: int, prefix: str = _PREFIX
) -> list[dict]:
    """Returns the card's stored transactions up to a time, oldest first, one range read."""
    members = conn.zrangebyscore(
        key(card_id, prefix), until_ms - request_time.LONGEST_MS, until_ms
    )
    return [json.loads(member) for member in members]


def features(
    conn: redis.Redis, txn: dict, store: bool = True, prefix: str = _PREFIX
) -> dict[str, float]:
    """Returns the features of a transaction from the card's stored ones, and stores it.

    Args:
        conn: The Valkey client.
        txn: The transaction, with `card_id` and the keys in `STORED`.
        store: Whether to add the transaction after reading, as a scoring client does.
        prefix: The key prefix of the card's set.
    """
    prior = []
    for row in _history(conn, txn["card_id"], txn["event_time_millis"], prefix):
        if row["txn_id"] != txn["txn_id"]:
            prior.append(row)
    out = request_time.aggregates(prior, txn)
    if store:
        add(conn, txn, prefix)
    return out
