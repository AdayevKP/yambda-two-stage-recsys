from collections.abc import Callable

import polars as pl
import pytest

from yambda_two_stage_recsys.data.preprocessing import (
    DAY,
    GAP,
    LAST_TIMESTAMP,
    SplittedData,
    split_data,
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


@pytest.fixture(params=[False, True], ids=["without_val", "with_val"])
def split(request: pytest.FixtureRequest, listens: pl.LazyFrame) -> SplittedData:
    return split_data(listens, validation_split=request.param)


@pytest.fixture
def split_without_val(listens: pl.LazyFrame) -> SplittedData:
    return split_data(listens, validation_split=False)


@pytest.fixture
def split_with_val(listens: pl.LazyFrame) -> SplittedData:
    return split_data(listens, validation_split=True)


def test_without_validation_has_no_validation_split(split_without_val: SplittedData):
    assert split_without_val.validation is None


def test_train_boundaries_without_validation(split_without_val: SplittedData, rows: Callable):
    assert rows(split_without_val.train) == [
        (1, TRAIN_END_WITH_VAL - 1),
        (1, TRAIN_END_WITH_VAL),
        (1, VAL_START),
        (1, VAL_START + 1),
        (1, VAL_END - 1),
        (2, VAL_START),
    ]
    assert rows(split_without_val.test) == [(1, TEST_START), (1, TEST_START + 1)]


def test_train_and_validation_boundaries_with_validation(split_with_val: SplittedData, rows: Callable):
    assert split_with_val.validation is not None
    assert rows(split_with_val.train) == [(1, TRAIN_END_WITH_VAL - 1)]
    assert rows(split_with_val.validation) == [(1, VAL_START), (1, VAL_START + 1), (1, VAL_END - 1)]
    assert rows(split_with_val.test) == [(1, TEST_START), (1, TEST_START + 1)]


def test_validation_drops_users_not_in_train(split_with_val: SplittedData):
    assert split_with_val.validation is not None
    assert 2 not in split_with_val.validation.collect()["uid"].to_list()


def test_validation_keeps_items_not_in_train(split_with_val: SplittedData):
    assert split_with_val.validation is not None
    assert COLD_VAL_ITEM not in split_with_val.train.collect()["item_id"].to_list()
    assert COLD_VAL_ITEM in split_with_val.validation.collect()["item_id"].to_list()


def test_test_boundaries(split: SplittedData, rows: Callable):
    assert rows(split.test) == [(1, TEST_START), (1, TEST_START + 1)]


def test_test_drops_users_not_in_train(split: SplittedData):
    assert 3 not in split.test.collect()["uid"].to_list()


def test_test_keeps_items_not_in_train(split: SplittedData):
    assert COLD_ITEM in split.test.collect()["item_id"].to_list()
