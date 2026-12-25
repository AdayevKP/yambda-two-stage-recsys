import polars as pl

from yambda_two_stage_recsys.metrics import coverage, dcg, ndcg, recall
from yambda_two_stage_recsys.metrics.metrics import validate_ranked
from yambda_two_stage_recsys.rankings.protocol import Recommender


def evaluate(model: Recommender, train: pl.LazyFrame, holdout: pl.LazyFrame, ks: list[int]) -> dict[str, float]:
    users = holdout.select(pl.col("uid").unique()).collect().to_series()

    model.fit(train)

    ranked = model.recommend(users, max(ks)).lazy()
    # pre collect data, so metrics won't recalculate it
    target = holdout.select("uid", "item_id").collect().lazy()

    catalog_size = train.select(pl.col("item_id").n_unique()).collect().item()

    validate_ranked(ranked)

    evaluated: dict[str, float] = {}
    for k in ks:
        evaluated[f"ndcg@{k}"] = ndcg(k, ranked, target)
        evaluated[f"dcg@{k}"] = dcg(k, ranked, target)
        evaluated[f"coverage@{k}"] = coverage(k, ranked, catalog_size)
        evaluated[f"recall@{k}"] = recall(k, ranked, target)

    return evaluated


def compare(
    result: dict[str, float],
    reference: dict[str, float],
    result_name: str,
    reference_name: str,
    precision: int,
) -> dict[str, list[str]]:
    """Print both results and the difference of `result` relative to `reference` in percent."""
    if result.keys() != reference.keys():
        raise ValueError(f"Metrics differ: {sorted(result.keys() ^ reference.keys())}")

    columns = {"Model": [reference_name, result_name, "Difference, %"]}
    for name, expected in reference.items():
        actual = result[name]
        if expected != 0:
            # "z" turns "-0.00" into "+0.00"
            difference = f"{(actual - expected) / expected * 100:+z.{precision}f}%"
        else:
            difference = "n/a"
        columns[name] = [f"{expected:.{precision}f}", f"{actual:.{precision}f}", difference]

    return columns
