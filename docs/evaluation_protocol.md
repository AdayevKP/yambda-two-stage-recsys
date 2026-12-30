# Evaluation protocol for Yambda

Based on the [paper](https://arxiv.org/abs/2505.22238) and [benchmarks code](https://huggingface.co/datasets/yandex/yambda/tree/main/benchmarks)

## Train test split

Train: 300 days <br>
Gap: 30 minutes (between train, validation and test) <br>
Test: 1 last day <br>
Validation: 1 day (in the final model that day goes to the training) <br>

Last timestamp: 26000000 seconds. All values calculated relatively to it <br>
Test start timestamp: Last timestamp - 1 day seconds <br>

Intervals are opened from the right, e.g: [train_start_ts, train_end_ts)

## Targets

For "listen" metrics, tracks listened $<50\%$ are filtered out before the split<br>

`is_organic` - is never used in benchmark<br>

From the [source code](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/yambda/processing/timesplit.py#L6): "It (split) retains only those users and items in the validation and test sets that exist in the training set."
But in all benchmark experiments `drop_non_train_items=False` - Whether to drop items that are not in the training set.<br>

- items absent from training are _not removed_ from the test set (1)
- keep in test set only those Users _that appears_ in the training set (2)

Already heard Items are not filtered out from recommendations.

## Metrics

Metrics' exact formulas derived from the [benchmarks code](https://huggingface.co/datasets/yandex/yambda/tree/main/benchmarks).
Paper itself mentioned only formula for the $\mathrm{Coverage}@k$

Note: ranking performed only for items and users after $<50\%$ listened cutoff<br>
$U$ all ranked users <br>
$U'$ all users in target <br>
$I$ all ranked items (distinct items in filtered train data)<br>
$r_{u,i}$: the item at position $i$ in user $u$'s ranked list<br>
$T_u$: user $u$'s target items.<br>
$`{\mathrm{rel}_{u,i} = \mathbb{1}\left[\, r_{u,i} \in T_u \,\right]}`$ (repeated items are not counted)<br>
$n_u$ - length of a user's targets list (in yambda, repeated items are counted) <br>

### Recall

For users with no targets $n_u = \infty$ (but it seems that it never actually happened because upstream code filters aggregates over users in test/val: [code example](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/models/bpr_als/main.py#L189), so it must be just a safeguard)<br>
$`{\mathrm{Recall@}k = \frac{1}{|U'|} \sum_{u \in U'} \frac{\sum_{i=1}^{k} \mathrm{rel}_{u,i}}{\min(n_u,\, k)}}`$

### Coverage

$`{\mathrm{Coverage@}k = \frac{\left|\, \bigcup_{u \in U} \{\, r_{u,1}, \dots, r_{u,k} \,\}\, \right|}{|I|}}`$

### NDCG

$`{\mathrm{DCG@}k(u) = \sum_{i=1}^{k} \frac{\mathrm{rel}_{u,i}}{\log_2(i+1)}}`$<br>
$`{\mathrm{IDCG@}k(u) = \sum_{i=1}^{\min(n_u,\, k)} \frac{1}{\log_2(i+1)}}`$<br>

$`{\mathrm{NDCG@}k = \frac{1}{|U'|} \sum_{u \in U'} \begin{cases} \dfrac{\mathrm{DCG@}k(u)}{\mathrm{IDCG@}k(u)}, & \mathrm{IDCG@}k(u) > 0 \\[2ex] 0, & \mathrm{IDCG@}k(u) = 0 \;(\text{i.e. } n_u = 0) \end{cases}}`$

### Note

Repeated items are counted in $n_u$. But all rankings in benchmarks are returning
list of a top k _unique_ items, embeddings of a users and items in ranking required to be unique ([code link](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/yambda/evaluation/ranking.py#L27)).
If a user played one track five times: n_u = 5, no recommender can achieve $Recall=1$ for that user

### Measurements from the original paper

MostPop: Recommendations based on overall item popularity (the raw number of training rows for that item after the 50% filter)

| Dataset     | Model   | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | Coverage@10 | Coverage@100 |
| ----------- | ------- | ------: | -------: | --------: | ---------: | ----------: | -----------: |
| Yambda-50M  | MostPop |  0.0186 |   0.0249 |    0.0064 |     0.0321 |      0.0000 |       0.0002 |
| Yambda-500M | MostPop |  0.0173 |   0.0237 |    0.0060 |     0.0309 |      0.0000 |       0.0001 |
| Yambda-5B   | MostPop |  0.0175 |   0.0239 |    0.0062 |     0.0313 |      0.0000 |       0.0000 |

### Measurements from benchmark code

It seems that after paper publishing, code for metrics was changed: https://huggingface.co/datasets/yandex/yambda/discussions/21/files <br>
So I ran latest benchmark code


#### Most Pop
```bash
cd models/popularity
python main.py --device cpu --size 50m --interaction listens --hours 0
```

`--hours 0` - corresponding to MostPop

#### Decay Pop
Validation metric for tuning optimal decay window is ```ndcg@10``` .
Best decay window from benchmark script is 3 hours
```bash
cd /yambda/models/popularity
python main.py --device cpu --size 50m --interaction listens --validation_metric ndcg@10
```

| Dataset    | Model            | ndcg@10 | ndcg@50 | ndcg@100 | dcg@10  | dcg@50  | dcg@100 | recall@10 | recall@50 | recall@100 | coverage@10 | coverage@50 | coverage@100 |
| ---------- | ---------------- | ------- | ------- | -------- | ------- | ------- | ------- | --------- | --------- | ---------- | ----------- | ----------- | ------------ |
| Yambda-50M | MostPop(yambda)  | 0.01724 | 0.01800 | 0.02163  | 0.07439 | 0.15069 | 0.20087 | 0.01585   | 0.02223   | 0.03275    | 0.00002     | 0.00008     | 0.00016      |
| Yambda-50M | DecayPop(yambda) | 0.02502 | 0.02622 | 0.03159  | 0.10402 | 0.19611 | 0.26144 | 0.02498   | 0.03410   | 0.04914    | 0.00002     | 0.00008     | 0.00016      |

Full precision results:
- [yambda_mostpop.json](../results/yambda_mostpop.json)
- [yambda_decaypop.json](../results/yambda_decaypop.json)

## Recommenders
### MostPop
Top k most listened items among all users

### Decay Pop
Based on the [yambda implementation](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/models/popularity/main.py#L99)
which is a interpretation of a [A Re-visit of the Popularity Baseline in Recommender Systems paper](https://arxiv.org/abs/2005.13829) paper's DecayPop 

Item $i$ score calculates as follows:

$$\text{score}(i) = \sum_{e \in E_i} {d}^{\frac{t_{max} - t_e}{w}}$$

$E_i$ - all item training events <br>
$d$ - decay factor $<1$ (benchmark uses $d=0.9$) <br>
$w$ - decay period, tuned hyperparameter (benchmark uses values from 30 minutes to 24 hours) <br>
$t_e$ - event time <br>
$t_{max}$ - latest available timestamp in the training set <br>