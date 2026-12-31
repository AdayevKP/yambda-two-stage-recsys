import time

import numpy as np
import polars as pl

from yambda_two_stage_recsys.recommenders.protocol import Recommender


def benchmark_recommend(
    model: Recommender,
    user_ids: pl.Series,
    batch_sizes: list[int],
    k: int = 100,
    warmup: int = 5,
    runs: int = 50,
    seed: int = 0,
) -> pl.DataFrame:
    """
    Time fitted model's `model.recommend` on random batches of distinct users.

    return: batch_size | p50_ms | p95_ms | users_per_s
    """
    if runs < 1:
        raise ValueError("runs should be at least 1")

    rng = np.random.default_rng(seed)
    rows = []

    for batch_size in batch_sizes:
        if not 1 <= batch_size <= len(user_ids):
            raise ValueError(f"batch size should be between 1 and {len(user_ids)} (number of users), got {batch_size}")

        seconds = []
        for run in range(warmup + runs):
            batch = user_ids.gather(rng.choice(len(user_ids), size=batch_size, replace=False))

            start = time.perf_counter()
            model.recommend(batch, k)
            elapsed = time.perf_counter() - start

            if run >= warmup:
                seconds.append(elapsed)

        p50, p95 = np.percentile(seconds, [50, 95])
        rows.append(
            {
                "batch_size": batch_size,
                "p50_ms": float(p50) * 1000,
                "p95_ms": float(p95) * 1000,
                "users_per_s": batch_size * runs / sum(seconds),
            }
        )

    return pl.DataFrame(rows)
