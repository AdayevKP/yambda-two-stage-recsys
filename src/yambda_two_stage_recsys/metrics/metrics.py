"""
Based on metrics from docs/evaluation_protocol.md
"""

from collections.abc import Callable

import polars as pl

_REGISTERED_METRICS = []


def _metric(func: Callable):
    _REGISTERED_METRICS.append(func)
    return func


def _users_targets_count(target: pl.LazyFrame) -> pl.LazyFrame:
    return target.group_by(pl.col("uid")).agg(
        pl.len().alias("n_u")
    )


def _users_ranking_rel(ranked: pl.LazyFrame, target: pl.LazyFrame, k: int) -> pl.LazyFrame:
    return (
        ranked
        .filter(pl.col("rank") < k)
        .join(
            target.select("uid", "item_id")
            .unique()
            .with_columns(pl.lit(1).alias("rel")),
            on=["uid", "item_id"],
            how="left",
        )
        .with_columns(pl.col("rel").fill_null(0))
    )


@_metric
def coverage(
    ranked: pl.LazyFrame, _: pl.LazyFrame, k: int, items_num: int
) -> float:
    """
    Frames are
       uid | item_id | rank
    """
    ranked_items_count = (
        ranked.filter(pl.col("rank") < k)
        .select(pl.col("item_id").n_unique())
        .collect()
        .item()
    )
    return ranked_items_count / items_num


@_metric
def recall(ranked: pl.LazyFrame, target: pl.LazyFrame, k: int, _: int) -> float:
    """
    Frames are
       uid | item_id | rank
    """
    users_targets_count = _users_targets_count(target)

    return (
        _users_ranking_rel(ranked, target, k)
        .group_by("uid")
        .agg(pl.col("rel").sum().alias("hits_count"))
        .join(users_targets_count, on="uid", how="inner")
        .select((pl.col("hits_count") / pl.min_horizontal("n_u", k)).mean())
        .collect()
        .item()
    )


@_metric
def NDCG(
    ranked: pl.LazyFrame, target: pl.LazyFrame, k: int, _: int
) -> float:
    users_targets_count = (
        _users_targets_count(target)
        .with_columns(
            pl.int_ranges(1, pl.min_horizontal("n_u", k) + 1)
            .list.eval(1 / (pl.element() + 1).log(2))
            .list.sum()
            .alias("IDCG(u)")
        )
    )

    return (
        _users_ranking_rel(ranked, target, k)
        .group_by("uid")
        .agg(
            (pl.col("rel") / (pl.col("rank") + 2).log(2)).sum().alias("DCG(u)"),
        )
        .join(users_targets_count, on="uid", how="inner")
        .select((pl.col("DCG(u)") / pl.col("IDCG(u)")).mean())
        .collect()
        .item()
    )
