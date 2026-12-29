"""
Based on metrics from docs/evaluation_protocol.md
"""

from collections.abc import Callable

import polars as pl

_REGISTERED_METRICS: dict[str, Callable] = {}


def _metric(name):
    if name in _REGISTERED_METRICS:
        raise ValueError(f"Metric with name: {name} already registered")

    def decorator(func: Callable) -> Callable:
        _REGISTERED_METRICS[name] = func
        return func

    return decorator


def get_metric(metric: str) -> Callable[..., float]:
    try:
        return _REGISTERED_METRICS[metric]
    except KeyError:
        raise ValueError(f"Metric with name: {metric} is not registered")


def get_all_metrics() -> list[str]:
    return list(_REGISTERED_METRICS.keys())


def validate_ranked(ranked: pl.LazyFrame) -> None:
    has_duplicates = ranked.select(pl.struct("uid", "item_id").is_duplicated().any()).collect().item()

    if has_duplicates:
        raise ValueError("ranked should be deduplicated")


@_metric("coverage")
def coverage(k: int, ranked: pl.LazyFrame, items_num: int) -> float:
    """
    Frames are
       ranked: uid | item_id | rank (1-based: the top item has rank 1)
       target: uid | item_id
    """
    ranked_items_count = ranked.filter(pl.col("rank") <= k).select(pl.col("item_id").n_unique()).collect().item()
    return ranked_items_count / items_num


def _user_targets_count(target: pl.LazyFrame) -> pl.LazyFrame:
    return target.group_by("uid").agg(pl.len().alias("n_u"))


def _items_hits(ranked: pl.LazyFrame, target: pl.LazyFrame, k: int) -> pl.LazyFrame:
    rel = ranked.filter(pl.col("rank") <= k).with_columns(pl.lit(1).alias("rel"))

    return (
        target.select("uid", "item_id")
        .unique()
        .join(
            rel,
            how="left",
            on=["uid", "item_id"],
        )
        .with_columns(pl.col("rel").fill_null(0))
    )


@_metric("recall")
def recall(k: int, ranked: pl.LazyFrame, target: pl.LazyFrame) -> float:
    """
    Frames are
       ranked: uid | item_id | rank (1-based: the top item has rank 1)
       target: uid | item_id
    """
    n_u = _user_targets_count(target)
    rel = _items_hits(ranked, target, k)

    return (
        rel.group_by(pl.col("uid"))
        .agg(pl.col("rel").sum().alias("hits_count"))
        .join(n_u, on="uid", how="left")
        .select((pl.col("hits_count") / pl.min_horizontal("n_u", k)).mean())
        .collect()
        .item()
    )


@_metric("dcg")
def dcg(k: int, ranked: pl.LazyFrame, target: pl.LazyFrame) -> float:
    rel = _items_hits(ranked, target, k)
    return (
        rel.group_by(pl.col("uid"))
        .agg((pl.col("rel") / (pl.col("rank") + 1).log(2)).sum().alias("DCG(u)"))
        .select(pl.col("DCG(u)").mean())
        .collect()
        .item()
    )


@_metric("ndcg")
def ndcg(k: int, ranked: pl.LazyFrame, target: pl.LazyFrame) -> float:
    """
    Frames are
       ranked: uid | item_id | rank (1-based: the top item has rank 1)
       target: uid | item_id
    """
    n_u = _user_targets_count(target)

    idcg_table = (
        pl.LazyFrame()
        .select(pl.int_range(1, k + 1).alias("min(n_u,k)"))
        .with_columns((1 / (pl.col("min(n_u,k)") + 1).log(2)).cum_sum().alias("IDCG(u)"))
    )

    idcg = (
        n_u.with_columns(pl.min_horizontal("n_u", k).alias("min(n_u,k)"))
        .join(idcg_table, on="min(n_u,k)", how="left")
        .drop("min(n_u,k)")
    )

    rel = _items_hits(ranked, target, k)
    return (
        rel.group_by(pl.col("uid"))
        .agg((pl.col("rel") / (pl.col("rank") + 1).log(2)).sum().alias("DCG(u)"))
        .join(idcg, on="uid", how="left")
        .select((pl.col("DCG(u)") / pl.col("IDCG(u)")).mean())
        .collect()
        .item()
    )
