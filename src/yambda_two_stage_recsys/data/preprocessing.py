"""
frame schema:
    uid	u32
    timestamp u32
    item_id	u32
    is_organic u8
    played_ratio_pct u16
    track_length_seconds u32

Split based on docs/evaluation_protocol.md
"""

import dataclasses as dc

import polars as pl

LAST_TIMESTAMP = 26000000
HOUR = 60 * 60
DAY = HOUR * 24
GAP = 30 * 60

LISTENS_PATH = "../data/raw/flat/50m/listens.parquet"

TEST_START = LAST_TIMESTAMP - DAY
VALIDATION_END = TEST_START - GAP
VALIDATION_START = VALIDATION_END - DAY


type Split = tuple[pl.LazyFrame, pl.LazyFrame]


def _split(lazy_lf: pl.LazyFrame, bound: int, gap: int, end: int | None = None) -> Split:
    right = lazy_lf.filter(pl.col("timestamp") >= bound)
    if end is not None:
        right = right.filter(pl.col("timestamp") < end)

    left = lazy_lf.filter(pl.col("timestamp") < bound - gap)
    right = right.join(left.select("uid").unique(), on="uid", how="semi")

    return left, right


def split_validation(listens_lf: pl.LazyFrame) -> Split:
    return _split(listens_lf, bound=VALIDATION_START, gap=GAP, end=VALIDATION_END)


def split_test(listens_lf: pl.LazyFrame) -> Split:
    return _split(listens_lf, bound=TEST_START, gap=GAP)


def load_data() -> Split:
    listens_lf = pl.scan_parquet(LISTENS_PATH)
    filtered_50 = listens_lf.filter(pl.col("played_ratio_pct") >= 50)

    return split_validation(filtered_50)
