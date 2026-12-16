import pytest
from ccfraud import replay


def test_the_replay_waits_until_the_topic_is_read(monkeypatch):
    answers = iter([False, False, True])
    monkeypatch.setattr(replay, "_topic_is_read", lambda: next(answers))
    monkeypatch.setattr(replay.time, "sleep", lambda seconds: None)
    replay._wait_for_the_topic(limit_seconds=300)
    assert next(answers, "used up") == "used up"


def test_the_replay_stops_when_the_topic_is_not_read_in_time(monkeypatch):
    monkeypatch.setattr(replay, "_topic_is_read", lambda: False)
    monkeypatch.setattr(replay.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit):
        replay._wait_for_the_topic(limit_seconds=60)
