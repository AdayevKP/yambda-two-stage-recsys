# Recommenders

## MostPop
Top k most listened items among all users

## Decay Pop
Based on the [yambda implementation](https://huggingface.co/datasets/yandex/yambda/blob/main/benchmarks/models/popularity/main.py#L99)
which is a interpretation of a [A Re-visit of the Popularity Baseline in Recommender Systems paper](https://arxiv.org/abs/2005.13829) paper's DecayPop 

Item $i$ score calculates as follows:

$$\text{score}(i) = \sum_{e \in E_i} {d}^{\frac{t_{max} - t_e}{w}}$$

$E_i$ - all item training events <br>
$d$ - decay factor $<1$ (benchmark uses $d=0.9$) <br>
$w$ - decay period, tuned hyperparameter (benchmark uses values from 30 minutes to 24 hours) <br>
$t_e$ - event time <br>
$t_{max}$ - latest available timestamp in the training set <br>

## Personal DecayPop

Recommends tracks the user has already listened to. Each listen adds to the track's score, and recent listens add more.
It is the personal version of [DecayPop](#decay-pop): scores are calculated for each user separately
instead of across all users.

Implementation: [personal_decay_pop.py](../src/yambda_two_stage_recsys/recommenders/personal_decay_pop.py)

### Scoring

Score of item $i$ for user $u$:

$$\text{score}(u, i) = \sum_{e \in E_{u,i}} {d}^{\frac{t_{max}(u) - t_e}{w}}$$

$E_{u,i}$ - all training listens of item $i$ by user $u$ <br>
$d$ - decay factor $<1$, $d=0.9$ as in DecayPop <br>
$w$ - personal decay period, tuned hyperparameter <br>
$t_e$ - listen time <br>
$t_{max}(u)$ - time of the user's last listen in the training set <br>

Items are ranked by score for each user, ties are ordered by `item_id`.

$t_{max}(u)$ does not affect the ranking: changing it multiplies all scores of a user by the same constant.
For the same reason, scores of different users are not comparable.

### Fallback

Some users have fewer than $k$ distinct tracks in the training set, or are not in it at all.
Their lists are filled up to $k$ with global DecayPop:

1. Personal tracks go first, in their own order.
2. Global DecayPop top-$k$ follows, without the tracks the user already has.
3. The list is cut to $k$.

Users without any training listens get the global DecayPop top-$k$.
