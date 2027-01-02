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

Yambda results description [here](evaluation_protocol.md#decay-pop), decay pop scoring formula [here](recommenders.md#decay-pop) <br>
Decay window is 3 hours: both the benchmark and my tuning select it by ndcg@10 (see [note](#metric-selection-for-decaypop-algorithms)) on validation

```bash
uv run scripts/evaluate_decay_windows.py
uv run scripts/select_decay_window.py --evaluation-path results/decaypop_windows_evaluation.json --metric ndcg@10
```

ndcg@10 on validation by decay window size.

| decay_window_hours | ndcg@10     |
| ------------------ | ----------- |
| 0.5                | 0.01997     |
| 1.0                | 0.02292     |
| 2.0                | 0.02494     |
| 3.0                | **0.02525** |
| 6.0                | 0.02413     |
| 12.0               | 0.02419     |
| 24.0               | 0.02421     |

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

## Personal DecayPop recommender

EDA for personal recommender [re_listens_eda.ipynb](../notebooks/re_listens_eda.ipynb)

Algorithm [description](./recommenders.md#personal-decaypop) <br>
For fallback global DecayPop, decay window = 3h was used, because in previous section shown that it is an optimal window for DecayPop

```bash
uv run scripts/evaluate_decay_windows.py --personalized --fallback-decay-window-hours 3 --decay-windows-hours={0.5,1,2,3,6,12,24,48,72}
uv run scripts/select_decay_window.py --evaluation-path results/personal_decaypop_windows_evaluation.json --metric ndcg@10
```

| decay_window_hours | ndcg@10     |
| ------------------ | ----------- |
| 0.50000            | 0.15998     |
| 1.00000            | 0.16895     |
| 2.00000            | 0.18281     |
| 3.00000            | 0.19174     |
| 6.00000            | 0.20424     |
| 12.00000           | **0.21308** |
| 24.00000           | 0.21288     |
| 48.00000           | 0.20076     |
| 72.00000           | 0.18988     |

Best decay window by ndcg@10 (see [note](#metric-selection-for-decaypop-algorithms)): 12 hours

<img src="../results/personal_decaypop_windows_ndcg_at_10.png" width="50%">

#### Results for all metrics

Decay window 12h from previous section

```bash
uv run scripts/evaluate_personal_decay_pop.py --decay-window-hours 12 --precision 7 --fallback-decay-window-hours 3
```

Metrics are in the [comparison table](#recommenders-comparison).

## Recommenders comparison

My implementations only, evaluated on the test day.

- DecayPop uses a 3 hours decay window, tuned on validation: [setup](#decaypop-benchmark).
- PersonalDecayPop uses a 12 hours decay window, tuned on validation and 3h decay window for fallback global DecayPop: [setup](#personal-decaypop-recommender).

#### Yambda-50M dataset

| Model                               | ndcg@10     | ndcg@50     | ndcg@100    | dcg@10      | dcg@50      | dcg@100     | recall@10   | recall@50   | recall@100  | coverage@10 | coverage@50 | coverage@100 |
| ----------------------------------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ------------ |
| MostPop                             | 0.01724     | 0.01800     | 0.02163     | 0.07439     | 0.15069     | 0.20087     | 0.01585     | 0.02223     | 0.03275     | 0.00002     | 0.00008     | 0.00016      |
| DecayPop (3h)                       | 0.02502     | 0.02622     | 0.03159     | 0.10402     | 0.19611     | 0.26144     | 0.02498     | 0.03410     | 0.04914     | 0.00002     | 0.00008     | 0.00016      |
| PersonalDecayPop (12h, fallback 3h) | **0.21329** | **0.19774** | **0.21179** | **0.87505** | **1.39794** | **1.63748** | **0.20478** | **0.21599** | **0.25835** | **0.04055** | **0.12050** | **0.18249**  |

DecayPop is better than MostPop on every ranking metric: ndcg and recall.
Coverage is the same because both recommend one top-k list to all users.

PersonalDecayPop beats MostPop and DecayPop by all metrics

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

## Notes

### Metric selection for DecayPop algorithms

For decay pop algorithms ndcg@10 were used because as can be seen from [formulas](./evaluation_protocol.md#metrics)
that there are only (among used) NDCG and DCG metrics, that accounts for order of items. Decay pop algorithms
put more popular items higher and so only ndcg@k could tell whether order better or worse, so different parameters
could be differentiated through this metric. k=10 because on average users listen to 25 song per day (finding from [re_listens_eda.ipynb](../notebooks/re_listens_eda.ipynb))
May it will be beneficial to use k=25 but for comparison with yambda benchmark I've chosen k=10.
