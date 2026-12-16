import pytest
from ccfraud.training import blocks


def test_the_final_model_trains_on_the_weeks_before_the_delay_block():
    # A model that scores week 4 trains on weeks 0 to 2, which end at day 21. Week 3 is the delay block.
    assert blocks.week_of(28) == 4
    assert blocks.final_end_day(28) == 21


def test_a_cutoff_that_is_not_the_start_of_a_week_is_refused():
    with pytest.raises(ValueError):
        blocks.week_of(30)


def test_the_newest_fold_validates_on_the_newest_block_with_feedback_and_skips_its_delay_block():
    newest = blocks.folds(28)[0]
    # Validation week 2 (days 14 to 20), delay week 1 (days 7 to 13), training week 0.
    assert (newest.train_end_day, newest.valid_start_day, newest.valid_end_day) == (
        7,
        14,
        21,
    )


def test_each_older_fold_moves_one_block_into_the_past_and_a_fold_needs_a_training_block():
    assert [fold.valid_start_day for fold in blocks.folds(49)] == [35, 28, 21]
    assert len(blocks.folds(42)) == 3
    assert [fold.valid_start_day for fold in blocks.folds(35)] == [21, 14]


def test_a_cutoff_with_no_room_for_a_fold_is_refused():
    with pytest.raises(ValueError):
        blocks.folds(21)
