# Evaluation

## MostPop benchmark

Yambda results description [here](evaluation_protocol.md#measurements-from-benchmark-code) <br>
Mine results could be replicated by running

```bash
uv run scripts/evaluate_most_pop.py --precision 7
```

#### Yambda-50M dataset results comparison

| Model           | ndcg@10     | ndcg@50     | ndcg@100    | dcg@10      | dcg@50      | dcg@100     | recall@10   | recall@50   | recall@100  | coverage@10 | coverage@50 | coverage@100 |
| --------------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ------------ |
| MostPop(yambda) | 0.0172409   | 0.0180040   | 0.0216346   | 0.0743891   | 0.1506917   | 0.2008662   | 0.0158546   | 0.0222292   | 0.0327494   | 0.0000159   | 0.0000795   | 0.0001589    |
| MostPop(Mine)   | 0.0172409   | 0.0180040   | 0.0216346   | 0.0743891   | 0.1506917   | 0.2008662   | 0.0158546   | 0.0222292   | 0.0327494   | 0.0000159   | 0.0000795   | 0.0001589    |
| Difference, %   | -0.0000113% | +0.0000086% | +0.0000026% | -0.0000007% | +0.0000066% | +0.0000063% | -0.0000059% | -0.0000030% | +0.0000038% | +0.0000000% | +0.0000000% | +0.0000000%  |

Results are matched perfectly up to 7 decimal points, hence I conclude that I replicated benchmark setup and metrics right
and I could evaluate recommenders against them.

Differences are floating-point noise: their metrics run in 32-bit PyTorch tensors, mine in 64-bit Polars.

## DecayPop benchmark

Yambda results description [here](evaluation_protocol.md#decay-pop), decay pop scoring formula [here](evaluation_protocol.md#decay-pop-1) <br>
Decay window is 3 hours: both the benchmark and my tuning select it by ndcg@10 on validation

```bash
uv run scripts/evaluate_decay_windows.py
uv run scripts/select_decay_window.py --metric ndcg@10
```

ndcg@10 on validation by decay window size.

| decay_window_hours | ndcg@10     |
| ------------------ | ----------- |
| 0.50000            | 0.01997     |
| 1.00000            | 0.02292     |
| 2.00000            | 0.02494     |
| 3.00000            | **0.02525** |
| 6.00000            | 0.02413     |
| 12.00000           | 0.02419     |
| 24.00000           | 0.02421     |

<img src="../results/decaypop_windows_ndcg_at_10.png" width="50%">

Mine results could be replicated by running

```bash
uv run scripts/evaluate_decay_pop.py --decay-window-hours 3 --precision 7
```

#### Yambda-50M dataset results comparison

| Model            | ndcg@10     | ndcg@50     | ndcg@100    | dcg@10      | dcg@50      | dcg@100     | recall@10   | recall@50   | recall@100  | coverage@10 | coverage@50 | coverage@100 |
| ---------------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ------------ |
| DecayPop(yambda) | 0.0250233   | 0.0262162   | 0.0315941   | 0.1040237   | 0.1961059   | 0.2614379   | 0.0249846   | 0.0341044   | 0.0491429   | 0.0000159   | 0.0000795   | 0.0001589    |
| DecayPop(Mine)   | 0.0250233   | 0.0262162   | 0.0315941   | 0.1040237   | 0.1961058   | 0.2614379   | 0.0249846   | 0.0341044   | 0.0491429   | 0.0000159   | 0.0000795   | 0.0001589    |
| Difference, %    | +0.0000086% | -0.0000006% | +0.0000152% | +0.0000103% | -0.0000100% | +0.0000028% | +0.0000060% | +0.0000015% | -0.0000069% | +0.0000000% | +0.0000000% | +0.0000000%  |

Differences are floating-point noise, same as for MostPop.

## Recommenders comparison

My implementations only, evaluated on the test day. DecayPop uses a 3 hours decay window, tuned on validation.

#### Yambda-50M dataset

| Model         | ndcg@10     | ndcg@50     | ndcg@100    | dcg@10      | dcg@50      | dcg@100     | recall@10   | recall@50   | recall@100  | coverage@10 | coverage@50 | coverage@100 |
| ------------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ------------ |
| MostPop       | 0.01724     | 0.01800     | 0.02163     | 0.07439     | 0.15069     | 0.20087     | 0.01585     | 0.02223     | 0.03275     | 0.00002     | 0.00008     | 0.00016      |
| DecayPop (3h) | **0.02502** | **0.02622** | **0.03159** | **0.10402** | **0.19611** | **0.26144** | **0.02498** | **0.03410** | **0.04914** | 0.00002     | 0.00008     | 0.00016      |

DecayPop is better than MostPop on every ranking metric: ndcg and recall.
Coverage is the same because both recommend one top-k list to all users.

## Latency

Time of one `recommend(users, k=100)` call on random batches of test users, 5 warm-up and 50 timed calls per batch size.<br>
Could be replicated by running

```bash
uv run python scripts/benchmark_most_pop.py
```

#### Yambda-50M, Apple M1 Pro (10-core CPU), 16 GB RAM, macOS 26.x, CPU only

| batch_size | p50_ms | p95_ms | users_per_s |
| ---------- | ------ | ------ | ----------- |
| 1          | 0.257  | 0.418  | 3671.937    |
| 64         | 0.253  | 0.338  | 242733.711  |
| 1024       | 0.283  | 0.614  | 2854971.964 |
