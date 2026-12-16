"""The simulation's command: ten weeks of transactions to Kafka, and the other tables to Iceberg.

python -m ccfraud.feature.load --reset   # cancel the Flink job, create the tables and the topic again, then simulate
python -m ccfraud.feature.load           # stops, because the data is already there
"""

import argparse
import logging
import sys

from desflow import InMemoryEgress

from ccfraud.core import config
from ccfraud.feature import simulation
from ccfraud.stores import flink, iceberg, kafka

_logger = logging.getLogger(__name__)

# desflow's sinks log a batch they cannot write and go on, so the load listens for these errors.
_SINK_LOGGER = "desflow.connectors.egress"
_LOST_ROWS = ("Iceberg Writer: batch not written", "Iceberg Writer: could not write")


class _SinkErrors(logging.Handler):
    """Keeps the errors that desflow's sinks log when they lose rows during a run."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keeps the message of a log record that reports lost rows.

        Args:
            record: A record that a desflow sink logged.
        """
        message = record.getMessage()
        if message.startswith(_LOST_ROWS):
            self.messages.append(message)


def load(seed: int = config.DEFAULT_SEED, reset: bool = False) -> dict[str, int]:
    """Simulates the card network and writes it to Kafka and Iceberg.

    The simulation is deterministic, so a second run would write the same transactions again. The
    load therefore stops when the topic or any table of the namespace holds rows, unless `reset` is
    set. A reset cancels the Flink job, which reads the topic and writes two of the tables, then
    deletes the topic and the tables.

    Args:
        seed: The seed of the simulation.
        reset: Whether to delete the earlier data first.

    Returns:
        The number of messages in the topic and of rows in each simulation table afterwards.

    Raises:
        FileExistsError: When the topic or a table holds rows and `reset` is not set.
        RuntimeError: When a sink logs that it lost rows, such as a table commit that failed, or
            the topic does not hold as many messages as the simulation made transactions.
    """
    catalog = iceberg.get_catalog()
    if reset:
        flink.cancel()
        kafka.delete_topic()
    else:
        held = iceberg.held_rows(catalog)
        if kafka.message_count():
            held["topic messages"] = kafka.message_count()
        if held:
            raise FileExistsError(
                f"the data is already there ({held}): run with --reset to simulate again"
            )
    iceberg.reset(catalog)
    kafka.create_topic()
    counter = InMemoryEgress()
    app = simulation.build(seed, simulation.default_sinks(counter))
    errors = _SinkErrors()
    sink_logger = logging.getLogger(_SINK_LOGGER)
    sink_logger.addHandler(errors)
    try:
        simulation.run(app)
    finally:
        sink_logger.removeHandler(errors)
    if errors.messages:
        raise RuntimeError(
            f"The load is incomplete: {len(errors.messages)} sink errors, the first: "
            f"{errors.messages[0]}"
        )
    simulated = counter.table("events").num_rows
    counts = {"transactions": kafka.message_count()}
    # desflow's Kafka sink skips a record it cannot send and can send one twice after a broker error.
    if counts["transactions"] != simulated:
        raise RuntimeError(
            f"{simulated} transactions were simulated and {config.TRANSACTIONS_TOPIC} holds "
            f"{counts['transactions']}: run again with --reset"
        )
    for table in iceberg.TABLES:
        counts[table] = iceberg.row_count(table, catalog)
    return counts


def main() -> None:
    """Parses the command line and runs the load."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--seed", type=int, default=config.DEFAULT_SEED, help="the seed (default 42)"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="delete the topic and the tables first, then simulate",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        print(load(args.seed, args.reset))
    except FileExistsError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
