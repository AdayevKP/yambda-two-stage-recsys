import polars as pl

from yambda_two_stage_recsys.data.preprocessing import load_data, split_test
from yambda_two_stage_recsys.metrics import coverage, dcg, ndcg, recall
from yambda_two_stage_recsys.rankings.protocol import Recommender


def evaluate(model: Recommender, data_path: str, ks: list[int]) -> dict[str, str | float]:
    data = load_data(data_path)

    train, test = split_test(data)
    users = test.select(pl.col("uid").unique()).collect().to_series()

    model.fit(train)
    ranked = model.recommend(users, max(ks))

    target = test.select("uid", "item_id")
    catalog_size = train.select(pl.col("item_id").n_unique()).collect().item()

    evaluated: dict[str, str | float] = {"Model name": model.name}
    for k in ks:
        evaluated[f"ndcg@{k}"] = ndcg(k, ranked, target)
        evaluated[f"dcg@{k}"] = dcg(k, ranked, target)
        evaluated[f"coverage@{k}"] = coverage(k, ranked, catalog_size)
        evaluated[f"recall@{k}"] = recall(k, ranked, target)

    return evaluated
