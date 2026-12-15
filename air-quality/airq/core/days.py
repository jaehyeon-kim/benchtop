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


def last_day() -> date:
    """Returns the last day the project treats as measured, the default end of every pipeline.

    It is the fixed `config.END_DATE`, so the data and every figure computed from it are the same
    on every run. `AIRQ_END_DATE=yesterday` follows the clock instead.

    Returns:
        The last measured day.

    Raises:
        ValueError: When `config.END_DATE` is neither `yesterday` nor YYYY-MM-DD.
    """
    if config.END_DATE == "yesterday":
        return yesterday()
    return date.fromisoformat(config.END_DATE)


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
