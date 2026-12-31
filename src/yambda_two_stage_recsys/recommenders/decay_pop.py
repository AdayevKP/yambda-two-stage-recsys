import dataclasses as dc

import polars as pl


@dc.dataclass
class DecayPop:
    decay_period: float = dc.field(doc="Decay period in seconds")
    decay_factor: float = 0.9

    top_n: int = 100
    top_n_items: pl.DataFrame = dc.field(default_factory=pl.DataFrame)
    name = "DecayPop"

    def fit(self, train: pl.LazyFrame) -> None:
        top_n_items = train.group_by("item_id")

        if self.decay_period > 0:
            max_timestamp = train.select(pl.col("timestamp").max()).collect().item()
            top_n_items = top_n_items.agg(
                (self.decay_factor ** ((max_timestamp - pl.col("timestamp")) / self.decay_period)).sum().alias("score")
            )
        else:
            top_n_items = top_n_items.agg(pl.len().alias("score"))

        self.top_n_items = top_n_items.sort(["score", "item_id"], descending=[True, False]).head(self.top_n).collect()

    def recommend(self, user_ids: pl.Series, k: int) -> pl.DataFrame:
        """return: uid | item_id | rank: k distinct tracks per user, rank 1-based."""

        if k > self.top_n:
            raise ValueError(f"couldn't recommend {k} items, which is more than top-{self.top_n}")

        top = self.top_n_items.head(k).with_row_index("rank", offset=1).select("item_id", "rank").lazy()

        return user_ids.to_frame("uid").lazy().join(top, how="cross").collect()
