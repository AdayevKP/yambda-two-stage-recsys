import dataclasses as dc

import polars as pl

from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop


@dc.dataclass
class PersonalDecayPop:
    decay_period: float = dc.field(doc="Decay period in seconds")
    global_decay_period: float = dc.field(doc="Decay period in seconds for global popularity fallback")
    decay_factor: float = 0.9

    top_n: int = 100
    top_n_items: pl.DataFrame = dc.field(default_factory=pl.DataFrame)
    name = "PersonalDecayPop"

    def __post_init__(self):
        # fallback for users with less than k listen history
        self._global_decay_pop = DecayPop(
            decay_period=self.global_decay_period, decay_factor=self.decay_factor, top_n=self.top_n
        )

    def fit(self, train: pl.LazyFrame) -> None:
        max_timestamps = train.group_by("uid").agg(pl.col("timestamp").max().alias("max_timestamp"))
        self.top_n_items = (
            train.join(max_timestamps, how="left", on="uid")
            .group_by("uid", "item_id")
            .agg(
                (self.decay_factor ** ((pl.col("max_timestamp") - pl.col("timestamp")) / self.decay_period))
                .sum()
                .alias("score")
            )
            .sort(["uid", "score", "item_id"], descending=[False, True, False])
            .with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("uid").alias("rank"))
            .filter(pl.col("rank") <= self.top_n)
            .collect()
        )

        self._global_decay_pop.fit(train)

    def recommend(self, user_ids: pl.Series, k: int) -> pl.DataFrame:
        """return: uid | item_id | rank: k distinct tracks per user, rank 1-based."""

        if k > self.top_n:
            raise ValueError(f"couldn't recommend {k} items, which is more than top-{self.top_n}")

        top = self.top_n_items.lazy().filter(pl.col("rank") <= k).select("uid", "item_id", "rank")
        personal = user_ids.to_frame("uid").lazy().join(top, how="left", on="uid").collect()

        # search for users with fewer than k distinct tracks
        fallback_users = (
            personal.group_by("uid")
            .agg(pl.col("rank").max().alias("max_rank"))
            .filter(pl.col("max_rank").fill_null(0) < k)  # missing from train users end up in fallback recs
            .select("uid")
            .to_series()
        )

        fallback = (
            self._global_decay_pop.recommend(fallback_users, k)
            .join(personal, on=["uid", "item_id"], how="anti")  # drop tracks the user already has
            .select("uid", "item_id", pl.col("rank") + k)
        )

        # union and re-rank
        return (
            pl.union([personal.drop_nulls("item_id"), fallback])
            .sort(["uid", "rank"])
            .with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("uid").alias("rank"))
            .filter(pl.col("rank") <= k)
        )
