"""The topic's message count: 0 only for a missing topic, never for a tool that failed."""

import subprocess

import pytest
from ccfraud.stores import kafka


def fake_run(listing: str, offsets: str, failing: bool = False):
    """Returns a stand-in for the broker tools: a topic list and the offsets of any topic."""

    def run(tool: str, *args: str):
        text = listing if tool == "kafka-topics.sh" else offsets
        return subprocess.CompletedProcess(args, 1 if failing else 0, text, "no broker")

    return run


def test_a_missing_topic_has_no_messages(monkeypatch):
    monkeypatch.setattr(kafka, "_run", fake_run("other\n", ""))
    assert kafka.message_count("ccfraud.transactions") == 0


def test_a_topic_holds_its_end_offset_minus_its_start_offset(monkeypatch):
    run = fake_run("ccfraud.transactions\n", "ccfraud.transactions:0:30\n")

    def two_offsets(tool: str, *args: str):
        reply = run(tool, *args)
        if tool == "kafka-get-offsets.sh" and args[-1] == "-2":
            reply.stdout = "ccfraud.transactions:0:10\n"
        return reply

    monkeypatch.setattr(kafka, "_run", two_offsets)
    assert kafka.message_count("ccfraud.transactions") == 20


def test_a_broker_that_cannot_be_reached_is_an_error_and_not_an_empty_topic(
    monkeypatch,
):
    monkeypatch.setattr(kafka, "_run", fake_run("", "", failing=True))
    with pytest.raises(RuntimeError, match="listing the topics failed"):
        kafka.message_count()
