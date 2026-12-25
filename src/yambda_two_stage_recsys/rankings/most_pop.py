import dataclasses as dc

import polars as pl


@dc.dataclass
class MostPop:
    top_n: int = 100
    top_n_items: pl.DataFrame = dc.field(default_factory=pl.DataFrame)
    name = "MostPop"

    def fit(self, train: pl.LazyFrame) -> None:
        self.top_n_items = (
            train.group_by("item_id")
            .agg(pl.len().alias("listens"))
            .sort(["listens", "item_id"], descending=[True, False])
            .head(self.top_n)
            .collect()
        )

    def recommend(self, user_ids: pl.Series, k: int) -> pl.DataFrame:
        """return: uid | item_id | rank: k distinct tracks per user, rank 1-based."""

        if k > self.top_n:
            raise ValueError(f"couldn't recommend {k} items, which is more than top-{self.top_n}")

        top = self.top_n_items.head(k).with_row_index("rank", offset=1).select("item_id", "rank").lazy()

        return user_ids.to_frame("uid").lazy().join(top, how="cross").collect()
