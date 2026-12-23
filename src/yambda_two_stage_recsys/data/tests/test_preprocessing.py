from collections.abc import Callable

import polars as pl
import pytest

from yambda_two_stage_recsys.data.preprocessing import (
    DAY,
    GAP,
    LAST_TIMESTAMP,
    Split,
    split_test,
    split_validation,
)

TEST_START = LAST_TIMESTAMP - DAY
VAL_END = TEST_START - GAP
VAL_START = VAL_END - DAY
TRAIN_END_WITH_VAL = VAL_START - GAP
TRAIN_END_WITHOUT_VAL = TEST_START - GAP  # same moment as VAL_END

COLD_ITEM = 99
COLD_VAL_ITEM = 98


@pytest.fixture
def rows() -> Callable:
    def _rows(lf: pl.LazyFrame) -> list[tuple[int, int]]:
        """Sorted (uid, timestamp) pairs of a split."""
        df = lf.collect().sort("uid", "timestamp")
        return list(zip(df["uid"].to_list(), df["timestamp"].to_list()))

    return _rows


@pytest.fixture
def listens() -> pl.LazyFrame:
    """One frame with an event on every split boundary, plus users and items missing from train.

    - user 1: an event on each side of every boundary
    - user 2: listens only in the validation window (part of train when there is no validation)
    - user 3: listens only in the test window
    - COLD_ITEM: a track that appears only in test
    - COLD_VAL_ITEM: a track that appears only in the validation window
    """
    data = [
        (1, TRAIN_END_WITH_VAL - 1, 10),  # last second of train (with validation)
        (1, TRAIN_END_WITH_VAL, 11),  # train/validation gap
        (1, VAL_START, 12),  # first second of validation
        (1, VAL_START + 1, COLD_VAL_ITEM),  # validation track never seen in train
        (1, VAL_END - 1, 13),  # last second of validation
        (1, VAL_END, 14),  # validation/test gap
        (1, TEST_START - 1, 15),  # still in the gap
        (1, TEST_START, 16),  # first second of test
        (1, TEST_START + 1, COLD_ITEM),  # test track never seen in train
        (2, VAL_START, 20),
        (3, TEST_START, 30),
    ]
    uid, timestamp, item_id = zip(*data)
    return pl.LazyFrame(
        {"uid": uid, "timestamp": timestamp, "item_id": item_id},
        schema={"uid": pl.UInt32, "timestamp": pl.UInt32, "item_id": pl.UInt32},
    )


@pytest.fixture
def test_split_result(listens: pl.LazyFrame) -> Split:
    """(train, test): train ends GAP before the test window."""
    return split_test(listens)


@pytest.fixture
def validation_split_result(listens: pl.LazyFrame) -> Split:
    """(train, validation): train ends GAP before the validation window."""
    return split_validation(listens)


def test_test_split_boundaries(test_split_result: Split, rows: Callable):
    train, test = test_split_result
    assert rows(train) == [
        (1, TRAIN_END_WITH_VAL - 1),
        (1, TRAIN_END_WITH_VAL),
        (1, VAL_START),
        (1, VAL_START + 1),
        (1, VAL_END - 1),
        (2, VAL_START),
    ]
    assert rows(test) == [(1, TEST_START), (1, TEST_START + 1)]


def test_test_drops_users_not_in_train(test_split_result: Split):
    _, test = test_split_result
    assert 3 not in test.collect()["uid"].to_list()


def test_test_keeps_items_not_in_train(test_split_result: Split):
    train, test = test_split_result
    assert COLD_ITEM not in train.collect()["item_id"].to_list()
    assert COLD_ITEM in test.collect()["item_id"].to_list()


def test_validation_split_boundaries(validation_split_result: Split, rows: Callable):
    train, validation = validation_split_result
    assert rows(train) == [(1, TRAIN_END_WITH_VAL - 1)]
    assert rows(validation) == [(1, VAL_START), (1, VAL_START + 1), (1, VAL_END - 1)]


def test_validation_drops_users_not_in_train(validation_split_result: Split):
    _, validation = validation_split_result
    assert 2 not in validation.collect()["uid"].to_list()


def test_validation_keeps_items_not_in_train(validation_split_result: Split):
    train, validation = validation_split_result
    assert COLD_VAL_ITEM not in train.collect()["item_id"].to_list()
    assert COLD_VAL_ITEM in validation.collect()["item_id"].to_list()
