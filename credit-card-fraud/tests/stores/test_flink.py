from ccfraud.stores import flink


class Reply:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_the_push_errors_are_the_sum_of_the_feast_push_writers_send_error_counter(
    monkeypatch,
):
    monkeypatch.setattr(
        flink,
        "jobs",
        lambda: [{"jid": "j", "name": "ccfraud-features", "state": "RUNNING"}],
    )
    answers = {
        "/jobs/j": {
            "vertices": [
                {"id": "v1", "name": "Source"},
                {"id": "v2", "name": "x -> feast_push[23]: Writer"},
            ]
        },
        "/jobs/j/vertices/v2/metrics": [
            {"id": "0.feast_push[23]__Writer.numRecordsSendErrors"},
            {"id": "0.feast_push[23]__Writer.numRecordsOut"},
        ],
        "/jobs/j/vertices/v2/subtasks/metrics": [{"sum": 3.0}],
    }

    def get(url, params=None, timeout=None):
        return Reply(answers[url.removeprefix(flink.config.FLINK_REST)])

    monkeypatch.setattr(flink.requests, "get", get)
    assert flink.push_errors() == 3


def test_only_this_projects_jobs_that_have_not_ended_are_picked():
    jobs = [
        {"jid": "1", "name": "ccfraud-features", "state": "RUNNING"},
        {"jid": "2", "name": "ccfraud-features", "state": "CANCELED"},
        {"jid": "3", "name": "game-top-teams", "state": "RUNNING"},
        {"jid": "4", "name": "ccfraud-features", "state": "FAILED"},
        {"jid": "5", "name": "ccfraud-features", "state": "RESTARTING"},
    ]
    assert flink.running(jobs) == ["1", "5"]
