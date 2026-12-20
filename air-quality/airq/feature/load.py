"""The feature pipeline's command: a backfill or a daily run of the station simulation.

python -m airq.feature.load --reset --n-days 730 --seed 42   # choose the end date, backfill
python -m airq.feature.load                                  # add the days up to the end date
python -m airq.feature.load --until yesterday                # follow the clock instead
"""

import argparse
import logging
from collections import Counter
from datetime import date, timedelta

from airq.core import config
from airq.core.days import chosen_end, last_day, midnight, parse_until
from airq.feature import simulation
from airq.stores import iceberg

# desflow's Iceberg sink logs a batch it cannot write and goes on, so the load listens for these errors
SINK_LOGGER = "desflow.connectors.egress"
# The messages that mean rows were lost. A catalog that answers late is also logged as an error,
# but the sink builds it again at the next write and loses nothing, so it is not counted.
_LOST_ROWS = ("Iceberg Writer: batch not written", "Iceberg Writer: could not write")


class SinkErrors(logging.Handler):
    """Keeps the errors that desflow's sinks log when they lose rows during a run."""

    def __init__(self) -> None:
        """Listens to records of level ERROR and above."""
        super().__init__(logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keeps the record's message when it says rows were lost.

        Args:
            record: The log record.
        """
        message = record.getMessage()
        if message.startswith(_LOST_ROWS):
            self.messages.append(message)


def _simulate(
    seed: int, end: date, first_day: date, run_days: list[date]
) -> dict[str, int]:
    """Runs the simulation of the days and returns the rows published to each table.

    Raises:
        RuntimeError: When a sink logs that it lost rows, such as a table commit that failed.
    """
    written: Counter[str] = Counter()
    app = simulation.build(seed, end, first_day, run_days, simulation.sink(), written)
    errors = SinkErrors()
    sink_logger = logging.getLogger(SINK_LOGGER)
    sink_logger.addHandler(errors)
    try:
        app.run(until=simulation.run_seconds(len(run_days)))
    finally:
        sink_logger.removeHandler(errors)
    if errors.messages:
        raise RuntimeError(
            f"The load is incomplete: {len(errors.messages)} sink errors, the first: "
            f"{errors.messages[0]}"
        )
    return dict(written)


def load(
    n_days: int = 1,
    until: date | None = None,
    seed: int = config.DEFAULT_SEED,
    reset: bool = False,
    end: date | None = None,
) -> dict[str, int]:
    """Simulates `n_days` days ending on `until` and writes them to the Iceberg tables.

    With `reset` the tables are created again, with the seed, the first hour and the run's end
    date stored as table properties. Otherwise the stored settings are read back, so the run
    generates the values the earlier runs wrote, and each table is upserted on its keys.

    Args:
        n_days: How many days to simulate.
        until: The last day to simulate: the end date by default, which is `end` with `reset`.
        seed: The seed of the world. Ignored unless `reset` is set.
        reset: Whether to create the tables again.
        end: The run's end date that `reset` stores, `chosen_end()` by default. Ignored without
            `reset`.

    Returns:
        The number of rows published to each table.

    Raises:
        ValueError: When a day is before the first day of the stored history, or `n_days` is below 1.
        LookupError: When the tables do not exist and `reset` is not set.
        RuntimeError: When a sink logs that it lost rows, such as a table commit that failed.
    """
    if n_days < 1:
        raise ValueError("n_days must be at least 1")
    stored_end = (end or chosen_end()) if reset else None
    last = until or stored_end or last_day()
    run_days = [last - timedelta(days=offset) for offset in range(n_days - 1, -1, -1)]
    catalog = iceberg.get_catalog()
    if stored_end:
        iceberg.reset(seed, midnight(run_days[0]), stored_end, catalog)
    stored = iceberg.stored_settings(catalog)
    first_day = stored.first_hour.date()
    if run_days[0] < first_day:
        raise ValueError(
            f"{run_days[0]} is before the first day of the history, {first_day}"
        )
    return _simulate(stored.seed, stored.end_date, first_day, run_days)


def main() -> None:
    """Parses the command line and runs the load."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--n-days", type=int, default=1, help="how many days to simulate (default 1)"
    )
    parser.add_argument(
        "--until",
        default="",
        help="the last day: YYYY-MM-DD or `yesterday` (default the end date); with --reset, the end date",
    )
    parser.add_argument(
        "--lag",
        type=int,
        default=0,
        help="end this many days before the last day, to leave days for a later run (default 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_SEED,
        help="the seed, used with --reset only",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="create the tables again and store the seed, the first hour and the end date",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    end = (
        (parse_until(args.until) if args.until else chosen_end())
        if args.reset
        else None
    )
    until = (end or parse_until(args.until)) - timedelta(days=args.lag)
    print(load(args.n_days, until, args.seed, args.reset, end))


if __name__ == "__main__":
    main()
