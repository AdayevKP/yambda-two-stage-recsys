# Evaluation

## MostPop benchmark

Yambda results description [here](evaluation_protocol.md#measurements-from-benchmark-code) <br>
Mine results could be replicated by running

```bash
uv run src/evaluation/evaluate_most_pop.py --precision 7
```

#### Yambda-50M dataset results comparison
| Model           | ndcg@10     | ndcg@50     | ndcg@100    | dcg@10      | dcg@50      | dcg@100     | recall@10   | recall@50   | recall@100  | coverage@10 | coverage@50 | coverage@100 |
|-----------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|--------------|
| MostPop(yambda) | 0.0172409   | 0.0180040   | 0.0216346   | 0.0743891   | 0.1506917   | 0.2008662   | 0.0158546   | 0.0222292   | 0.0327494   | 0.0000159   | 0.0000795   | 0.0001589    |
| MostPop(Mine)   | 0.0172409   | 0.0180040   | 0.0216346   | 0.0743891   | 0.1506917   | 0.2008662   | 0.0158546   | 0.0222292   | 0.0327494   | 0.0000159   | 0.0000795   | 0.0001589    |
| Difference, %   | -0.0000113% | +0.0000086% | +0.0000026% | -0.0000007% | +0.0000066% | +0.0000063% | -0.0000059% | -0.0000030% | +0.0000038% | +0.0000000% | +0.0000000% | +0.0000000%  |

Results are matched perfectly up to 7 decimal points, hence I conclude that I replicated benchmark setup and metrics right
and I could evaluate recommenders against them.

Differences are floating-point noise: their metrics run in 32-bit PyTorch tensors, mine in 64-bit Polars.

## Latency

Time of one `recommend(users, k=100)` call on random batches of test users, 5 warm-up and 50 timed calls per batch size.<br>
Could be replicated by running

```bash
uv run python scripts/benchmark_most_pop.py
```

#### Yambda-50M, Apple M1 Pro (10-core CPU), 16 GB RAM, macOS 26.x, CPU only
| batch_size | p50_ms | p95_ms | users_per_s |
|------------|--------|--------|-------------|
| 1          | 0.257  | 0.418  | 3671.937    |
| 64         | 0.253  | 0.338  | 242733.711  |
| 1024       | 0.283  | 0.614  | 2854971.964 |
