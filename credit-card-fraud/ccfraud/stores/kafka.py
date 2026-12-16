"""The transactions topic: creating it, how many messages it holds, and deleting it.

These run Kafka's own tools inside the broker container, with the address the containers use.
"""

import json
import subprocess
import time

from ccfraud.core import config

_KAFKA_CONTAINER = "kafka"
_BIN = "/opt/kafka/bin"
_BOOTSTRAP = "broker-1:19092"


def _run(tool: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "exec", _KAFKA_CONTAINER, f"{_BIN}/{tool}", "--bootstrap-server", _BOOTSTRAP, *args],
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip


def _offsets(topic: str, time_option: str) -> int:
    reply = _run("kafka-get-offsets.sh", "--topic", topic, "--time", time_option)
    if reply.returncode != 0:
        raise RuntimeError(
            f"reading the offsets of {topic} failed: {reply.stderr.strip()[-300:]}"
        )
    # Each line is `topic:partition:offset`.
    return sum(int(line.rsplit(":", 1)[1]) for line in reply.stdout.split())


def _topics() -> list[str]:
    """Returns the names of the topics on the broker.

    Raises:
        RuntimeError: When Kafka's tool fails, such as when the broker is down.
    """
    reply = _run("kafka-topics.sh", "--list")
    if reply.returncode != 0:
        raise RuntimeError(f"listing the topics failed: {reply.stderr.strip()[-300:]}")
    return reply.stdout.split()


def create_topic(topic: str = config.TRANSACTIONS_TOPIC) -> None:
    """Creates the topic with one partition and no limit on how long or how much it keeps.

    The broker deletes messages after a day by default, and the Flink job replays the topic from its
    first message, so a topic that expires leaves the job and `load` with nothing to read.

    Raises:
        RuntimeError: When Kafka's tool fails.
    """
    reply = _run(
        "kafka-topics.sh", "--create", "--if-not-exists", "--topic", topic,
        "--partitions", "1", "--config", "retention.ms=-1", "--config", "retention.bytes=-1",
    )  # fmt: skip
    if reply.returncode != 0:
        raise RuntimeError(f"creating {topic} failed: {reply.stderr.strip()[-300:]}")


def message_count(topic: str = config.TRANSACTIONS_TOPIC) -> int:
    """Returns how many messages the topic holds, or 0 when it does not exist.

    Raises:
        RuntimeError: When Kafka's tool fails for any other reason than a missing topic, so that a
            broker that cannot be reached is not read as an empty topic.
    """
    if topic not in _topics():
        return 0
    return _offsets(topic, "-1") - _offsets(topic, "-2")


def produce(topic: str, messages: list[dict]) -> None:
    """Writes messages to a topic, one JSON object each, in the order given, creating the topic.

    The topic has one partition, so the order given is the order a consumer reads.

    Args:
        topic: The topic's name.
        messages: The messages, each a dict.

    Raises:
        RuntimeError: When Kafka's console producer fails.
    """
    _run(
        "kafka-topics.sh",
        "--create",
        "--if-not-exists",
        "--topic",
        topic,
        "--partitions",
        "1",
    )
    reply = subprocess.run(
        ["docker", "exec", "-i", _KAFKA_CONTAINER, f"{_BIN}/kafka-console-producer.sh",
         "--bootstrap-server", _BOOTSTRAP, "--topic", topic],
        input="".join(json.dumps(message) + "\n" for message in messages),
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip
    if reply.returncode != 0:
        raise RuntimeError(f"writing {topic} failed: {reply.stderr.strip()[-300:]}")


def delete_topic(topic: str = config.TRANSACTIONS_TOPIC) -> None:
    """Deletes the topic and waits until it is gone, so a new topic of the same name can be made.

    Raises:
        TimeoutError: When the topic is still listed after 30 seconds.
    """
    _run("kafka-topics.sh", "--delete", "--if-exists", "--topic", topic)
    deadline = time.monotonic() + 30
    while topic in _topics():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{topic} was not deleted within 30 seconds")
        time.sleep(1)
