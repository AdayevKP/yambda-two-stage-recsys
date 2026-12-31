import dataclasses as dc

import polars as pl

from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop


@dc.dataclass
class MostPop:
    top_n: int = 100
    name = "MostPop"

    def __post_init__(self):
        self._decay_pop = DecayPop(decay_period=float("inf"), decay_factor=1, top_n=self.top_n)

    def fit(self, train: pl.LazyFrame) -> None:
        self._decay_pop.fit(train)

    def recommend(self, user_ids: pl.Series, k: int) -> pl.DataFrame:
        """return: uid | item_id | rank: k distinct tracks per user, rank 1-based."""
        return self._decay_pop.recommend(user_ids, k)
