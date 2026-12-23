import dataclasses as dc

import polars as pl

LAST_TIMESTAMP = 26000000
HOUR = 60 * 60
DAY = HOUR * 24
GAP = 30 * 60

LISTENS_PATH = "../data/raw/flat/50m/listens.parquet"


@dc.dataclass
class SplittedData:
    train: pl.LazyFrame
    test: pl.LazyFrame
    validation: pl.LazyFrame | None


def split_data(listens_lf: pl.LazyFrame, validation_split: bool) -> SplittedData:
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
    test_start = LAST_TIMESTAMP - DAY
    test = listens_lf.filter(pl.col("timestamp") >= test_start)

    if validation_split:
        val_end = test_start - GAP
        val_start = val_end - DAY
        val = listens_lf.filter((pl.col("timestamp") >= val_start) & (pl.col("timestamp") < val_end))
        train_end = val_start - GAP
    else:
        val = None
        train_end = test_start - GAP

    train = listens_lf.filter(pl.col("timestamp") < train_end)

    test = test.join(train.select("uid").unique(), on="uid", how="semi")
    if val is not None:
        val = val.join(train.select("uid").unique(), on="uid", how="semi")

    return SplittedData(train=train, test=test, validation=val)


def load_data() -> SplittedData:
    listens_lf = pl.scan_parquet(LISTENS_PATH)
    filtered_50 = listens_lf.filter(pl.col("played_ratio_pct") >= 50)

    return split_data(filtered_50, validation_split=True)
