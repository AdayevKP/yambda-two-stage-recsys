import json
import os
import platform
from pathlib import Path

import click
import polars as pl

from yambda_two_stage_recsys.benchmark.latency import benchmark_recommend
from yambda_two_stage_recsys.data.preprocessing import load_data, split_test
from yambda_two_stage_recsys.print_tools import print_table
from yambda_two_stage_recsys.recommenders.most_pop import MostPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_PATH = Path("results/latency_mostpop.json")
BATCH_SIZES = [1, 64, 1024]
K = 100


def machine_name() -> str:
    cpu, cpu_count = platform.processor(), os.cpu_count()
    return f"CPU: {cpu}, CPU count: {cpu_count}"


@click.command()
@click.option(
    "--warmup", type=click.IntRange(min=0), default=5, show_default=True, help="Untimed calls per batch size."
)
@click.option("--runs", type=click.IntRange(min=1), default=50, show_default=True, help="Timed calls per batch size.")
@click.option("--seed", type=int, default=0, show_default=True, help="Seed for sampling batches of users.")
@click.option("--machine", default=None, help="Hardware description saved with the results")
def main(warmup: int, runs: int, seed: int, machine: str | None) -> None:
    train, test = split_test(load_data(LISTENS_PATH))
    users = test.select(pl.col("uid").unique().sort()).collect().to_series()

    model = MostPop(K)
    model.fit(train)
    benchmark = benchmark_recommend(model, users, BATCH_SIZES, k=K, warmup=warmup, runs=runs, seed=seed)

    result = {
        "model": model.name,
        "machine": machine or machine_name(),
        "k": K,
        "warmup": warmup,
        "runs": runs,
        "seed": seed,
        "latency": benchmark.to_dicts(),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(result, indent=2) + "\n")

    print_table(benchmark, precision=3)


if __name__ == "__main__":
    main()
