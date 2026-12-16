"""Weekly blocks, the delay block and the prequential folds, as the Handbook's Chapter 5 sets them out.

A model that will score week `W` is trained at the start of week `W`, a cutoff of `7 * W` days. The
transactions of week `W - 1`, the delay block, are not used: their feedback is still incomplete.
The training blocks are weeks 0 to `W - 2`. Prequential validation holds out the newest block with
feedback, week `W - 2`, and trains on the weeks before its own delay block. Each further fold moves one
block into the past, so a fold's validation block is always the block after its delay block.
"""

from dataclasses import dataclass

# Prequential folds, newest first. Three folds give a spread without making the study slow.
_MAX_FOLDS = 3
_WEEK_DAYS = 7


@dataclass(frozen=True)
class Fold:
    """One prequential fold: the days a model is trained on, and the days it is scored on.

    Attributes:
        train_end_day: The model trains on transactions before this day, counted from the start.
        valid_start_day: The first day of the validation block. The days between the training and the
            validation blocks are the delay block.
        valid_end_day: The day after the validation block.
    """

    train_end_day: int
    valid_start_day: int
    valid_end_day: int


def week_of(cutoff_day: int) -> int:
    """Returns the week a model trained at a cutoff will score, counted from 0.

    Raises:
        ValueError: When the cutoff is not the start of a week.
    """
    if cutoff_day % _WEEK_DAYS:
        raise ValueError(f"day {cutoff_day} is not the start of a week")
    return cutoff_day // _WEEK_DAYS


def final_end_day(cutoff_day: int) -> int:
    """Returns the day before which the final model trains: the delay block, week `W - 1`, is left out."""
    return (week_of(cutoff_day) - 1) * _WEEK_DAYS


def folds(cutoff_day: int, count: int = _MAX_FOLDS) -> list[Fold]:
    """Returns the prequential folds for a cutoff, the newest first, as many as the weeks allow.

    The newest fold validates on week `W - 2`, trains on the weeks up to `W - 4` and skips week `W - 3`
    as its delay block. A fold needs one training block, so a cutoff before week 4 has none.

    Args:
        cutoff_day: The start of the week the model will score.
        count: The most folds to return.

    Raises:
        ValueError: When the weeks before the cutoff leave no fold.
    """
    week = week_of(cutoff_day)
    out = []
    for step in range(count):
        valid = week - 2 - step
        if valid < 2:
            break
        out.append(
            Fold(
                train_end_day=(valid - 1) * _WEEK_DAYS,
                valid_start_day=valid * _WEEK_DAYS,
                valid_end_day=(valid + 1) * _WEEK_DAYS,
            )
        )
    if not out:
        raise ValueError(
            f"week {week} leaves no prequential fold: the first cutoff is day 28"
        )
    return out
