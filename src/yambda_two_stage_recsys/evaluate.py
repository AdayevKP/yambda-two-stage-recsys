import polars as pl

from yambda_two_stage_recsys.metrics import coverage, dcg, ndcg, recall
from yambda_two_stage_recsys.metrics.metrics import validate_ranked
from yambda_two_stage_recsys.rankings.protocol import Recommender


def evaluate(model: Recommender, train: pl.LazyFrame, holdout: pl.LazyFrame, ks: list[int]) -> dict[str, str | float]:
    users = holdout.select(pl.col("uid").unique()).collect().to_series()

    model.fit(train)

    # pre collect data, so metrics won't recalculate it
    ranked = model.recommend(users, max(ks)).collect().lazy()
    target = holdout.select("uid", "item_id").collect().lazy()

    catalog_size = train.select(pl.col("item_id").n_unique()).collect().item()

    evaluated: dict[str, str | float] = {"Model name": model.name}

    validate_ranked(ranked)
    for k in ks:
        evaluated[f"ndcg@{k}"] = ndcg(k, ranked, target)
        evaluated[f"dcg@{k}"] = dcg(k, ranked, target)
        evaluated[f"coverage@{k}"] = coverage(k, ranked, catalog_size)
        evaluated[f"recall@{k}"] = recall(k, ranked, target)

    return evaluated
