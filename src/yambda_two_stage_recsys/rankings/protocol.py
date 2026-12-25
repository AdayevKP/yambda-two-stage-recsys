from typing import Protocol

import polars as pl


class Recommender(Protocol):
    name: str

    def fit(self, train: pl.LazyFrame) -> None: ...

    def recommend(self, user_ids: pl.Series, k: int) -> pl.DataFrame:
        """return: uid | item_id | rank: k distinct tracks per user, rank 1-based."""
        ...
