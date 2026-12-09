"""Users' feedback on the assistant's answers, and the rejected questions it adds to the dataset.

python -m airq.app.feedback send TRACE_ID [--bad]   # a thumbs up, or a thumbs down with --bad;
                                                    # TRACE_ID `last` is the newest answer
python -m airq.app.feedback rejected   # list the questions whose answer got a thumbs down
python -m airq.app.feedback merge      # add them to the dataset airq-assistant-questions
"""

import argparse
import json
from datetime import date

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType

from airq.app import assistant, evaluation
from airq.core import config

FEEDBACK_NAME = "user_feedback"


def send(trace_id: str, good: bool, user: str = "app-user") -> None:
    """Records a thumbs up (True) or a thumbs down (False) on a trace, as human feedback."""
    mlflow.log_feedback(
        trace_id=trace_id,
        name=FEEDBACK_NAME,
        value=good,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=user),
    )


def rejected() -> list[dict[str, str]]:
    """Returns the question, date and trace id of every answer that got a thumbs down."""
    experiment = mlflow.get_experiment_by_name(config.ASSISTANT_EXPERIMENT)
    # MLflow filters on the feedback itself, so the search does not depend on how many traces the
    # experiment holds. Without `max_results` it returns every match.
    found = []
    for trace in mlflow.search_traces(
        locations=[experiment.experiment_id],
        filter_string=f"feedback.{FEEDBACK_NAME} = 'false'",
        return_type="list",
    ):
        inputs = json.loads(trace.data.request)
        found.append(
            {
                "question": inputs["question"],
                "today": inputs["today"],
                "trace_id": trace.info.trace_id,
            }
        )
    return found


def merge() -> int:
    """Adds the rejected questions to the dataset, and returns how many there were.

    Each record gets its kind, tool and days from `evaluation.classify`, the same code that
    reads any question, so the expected value comes from the tables like the other records'.
    A question the data cannot answer becomes `unanswerable`, and a correct answer declines.
    """
    records = [
        evaluation.classify(item["question"], date.fromisoformat(item["today"]))
        for item in rejected()
    ]
    if records:
        evaluation.get_dataset().merge_records(records)
    return len(records)


def main() -> None:
    """Parses the command line and runs one feedback command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["send", "rejected", "merge"])
    parser.add_argument(
        "trace_id",
        nargs="?",
        help="the trace to give feedback on, for send; `last` is the newest answer",
    )
    parser.add_argument(
        "--bad", action="store_true", help="send a thumbs down, not a thumbs up"
    )
    args = parser.parse_args()
    assistant.setup()
    if args.command == "send":
        if not args.trace_id:
            parser.error("send needs a trace id")
        trace_id = assistant.resolve(args.trace_id)
        send(trace_id, good=not args.bad)
        print(f"sent a thumbs {'down' if args.bad else 'up'} on {trace_id}")
    elif args.command == "rejected":
        for item in rejected():
            print(item["today"], item["question"], item["trace_id"])
    else:
        count = merge()
        print(
            f"merged {count} rejected question{'' if count == 1 else 's'} into {config.DATASET_NAME}"
        )


if __name__ == "__main__":
    main()
