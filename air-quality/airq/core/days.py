"""Dates and times in UTC, the one time zone the whole project uses."""

from datetime import UTC, date, datetime, timedelta

from airq.core import config


def midnight(day: date) -> datetime:
    """Returns the start of a UTC day.

    Args:
        day: The day.

    Returns:
        Midnight of that day, with the UTC time zone.
    """
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def yesterday() -> date:
    """Returns yesterday's UTC date by the clock.

    Returns:
        The date before today's UTC date.
    """
    return datetime.now(UTC).date() - timedelta(days=1)


def last_tuesday() -> date:
    """Returns the most recent Tuesday before today's UTC date.

    Returns:
        A Tuesday from one to seven days before today.
    """
    today = datetime.now(UTC).date()
    return today - timedelta(days=(today.weekday() - 1) % 7 or 7)


def chosen_end() -> date:
    """Returns the end date a new run chooses: `config.END_DATE`, or the most recent Tuesday.

    `load --reset` stores it with the data, and every later step reads it back with `last_day()`.

    Returns:
        The day `AIRQ_END_DATE` names, yesterday for `yesterday`, or `last_tuesday()` when it is empty.

    Raises:
        ValueError: When `config.END_DATE` is none of the three forms.
    """
    if not config.END_DATE:
        return last_tuesday()
    if config.END_DATE == "yesterday":
        return yesterday()
    return date.fromisoformat(config.END_DATE)


def last_day() -> date:
    """Returns the run's last day of data, the default end of every pipeline.

    It is the end date that `load --reset` chose and stored on the tables, so every step of a run
    uses the same day, whenever it runs.

    Returns:
        The stored end date.

    Raises:
        LookupError: When the tables do not exist, so `load --reset` has not run.
    """
    from airq.stores import iceberg

    return iceberg.stored_settings().end_date


def today() -> date:
    """Returns the project's today, the day after its last measured day.

    Returns:
        The day after `last_day()`.
    """
    return last_day() + timedelta(days=1)


def parse_until(text: str) -> date:
    """Reads the end day of a load: empty for `last_day()`, `yesterday`, or YYYY-MM-DD.

    Args:
        text: The text of the command line or the DAG parameter.

    Returns:
        The end day.

    Raises:
        ValueError: When the text is none of the three forms.
    """
    if not text:
        return last_day()
    if text == "yesterday":
        return yesterday()
    return date.fromisoformat(text)
