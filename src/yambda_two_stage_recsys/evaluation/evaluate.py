import json
from pathlib import Path

import polars as pl

from yambda_two_stage_recsys.metrics import get_all_metrics
from yambda_two_stage_recsys.metrics.metrics import (
    coverage,
    dcg,
    ndcg,
    recall,
    validate_ranked,
)
from yambda_two_stage_recsys.recommenders.protocol import Recommender


def evaluate(
    model: Recommender,
    train: pl.LazyFrame,
    holdout: pl.LazyFrame,
    ks: list[int],
    metrics: list[str] | None = None,
) -> dict[str, float]:
    users = holdout.select(pl.col("uid").unique()).collect().to_series()

    model.fit(train)

    ranked = model.recommend(users, max(ks)).lazy()
    # pre collect data, so metrics won't recalculate it
    target = holdout.select("uid", "item_id").collect().lazy()

    validate_ranked(ranked)

    evaluated: dict[str, float] = {}

    metrics = metrics or get_all_metrics()
    # only coverage needs it, so don't scan train for other metrics
    catalog_size = train.select(pl.col("item_id").n_unique()).collect().item() if "coverage" in metrics else 0

    for k in ks:
        for metric_name in metrics:
            match metric_name:
                case "coverage":
                    value = coverage(k, ranked, catalog_size)
                case "recall":
                    value = recall(k, ranked, target)
                case "dcg":
                    value = dcg(k, ranked, target)
                case "ndcg":
                    value = ndcg(k, ranked, target)
                case _:
                    raise ValueError(f"Unknown metric: {metric_name}")

            evaluated[f"{metric_name}@{k}"] = value

    return evaluated


def compare(
    result: dict[str, float],
    reference: dict[str, float],
    result_name: str,
    reference_name: str,
    precision: int,
) -> dict[str, list[str]]:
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
        columns[name] = [
            f"{expected:.{precision}f}",
            f"{actual:.{precision}f}",
            difference,
        ]

    return columns


def load_results(path: Path) -> dict[str, float]:
    """Flatten {"ndcg": {"10": ...}} into {"ndcg@10": ...}."""
    metrics = json.loads(path.read_text())
    return {f"{metric}@{k}": value for metric, by_k in metrics.items() for k, value in by_k.items()}


def save_results(metrics: dict[str, float], path: Path) -> None:
    """Save {"ndcg@10": ...} as {"ndcg": {"10": ...}}, the inverse of `load_results`."""
    nested: dict[str, dict[str, float]] = {}
    for name, value in metrics.items():
        metric, k = name.split("@")
        nested.setdefault(metric, {})[k] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nested, indent=2) + "\n")


def evaluate_against_benchmark(
    model: Recommender,
    train: pl.LazyFrame,
    test: pl.LazyFrame,
    results_path: Path,
    benchmark_results_path: Path,
    precision: int,
) -> pl.DataFrame:
    """Evaluate the model on test, save its metrics and return a table comparing them with the benchmark's."""
    metrics = evaluate(model, train, test, ks=[10, 50, 100])
    save_results(metrics, results_path)

    return pl.DataFrame(
        compare(
            metrics,
            load_results(benchmark_results_path),
            result_name=f"{model.name}(Mine)",
            reference_name=f"{model.name}(yambda)",
            precision=precision,
        )
    )
