import polars as pl
import pytest

from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop
from yambda_two_stage_recsys.recommenders.most_pop import MostPop
from yambda_two_stage_recsys.recommenders.personal_decay_pop import PersonalDecayPop
from yambda_two_stage_recsys.recommenders.protocol import Recommender

# Readable track names -> integer item ids
A, B, C = range(1, 4)

PERIOD = 10


@pytest.fixture
def train() -> pl.LazyFrame:
    """A is the most listened but the oldest, C is the least listened but the newest."""
    rows = [(1, A, 0), (2, A, 0), (3, A, 0), (1, B, 20), (2, B, 30), (1, C, 40)]
    return pl.LazyFrame(rows, schema=["uid", "item_id", "timestamp"], orient="row")


def recommended_items(model: Recommender, k: int) -> list[int]:
    """Items for one user, ordered by rank."""
    return model.recommend(pl.Series([1]), k).sort("rank")["item_id"].to_list()


def test_most_pop_ranks_by_listens_count(train):
    model = MostPop(top_n=3)
    model.fit(train)

    assert recommended_items(model, k=3) == [A, B, C]


def test_decay_pop_ranks_recent_items_higher(train):
    model = DecayPop(decay_period=PERIOD, decay_factor=0.5, top_n=3)
    model.fit(train)

    assert recommended_items(model, k=3) == [C, B, A]


def test_decay_pop_scores(train):
    model = DecayPop(decay_period=PERIOD, decay_factor=0.5, top_n=3)
    model.fit(train)

    scores = dict(model.top_n_items.select("item_id", "score").iter_rows())

    # the last timestamp is 40, a listen loses half of its weight every 10 seconds
    assert scores == pytest.approx({A: 3 * 0.5**4, B: 0.5**2 + 0.5**1, C: 1.0})


def test_decay_pop_with_inf_period_counts_listens(train):
    model = DecayPop(decay_period=float("inf"), top_n=3)
    model.fit(train)

    assert model.top_n_items.rows() == [(A, 3), (B, 2), (C, 1)]


@pytest.mark.parametrize(
    "model",
    [
        MostPop(top_n=3),
        DecayPop(decay_period=PERIOD, top_n=3),
        PersonalDecayPop(decay_period=PERIOD, global_decay_period=PERIOD, top_n=3),
    ],
    ids=lambda m: m.name,
)
def test_ties_are_ordered_by_item_id(model):
    train = pl.LazyFrame({"uid": [1, 1, 1], "item_id": [C, A, B], "timestamp": [0, 0, 0]})
    model.fit(train)

    assert recommended_items(model, k=3) == [A, B, C]


@pytest.mark.parametrize("model", [MostPop(top_n=3), DecayPop(decay_period=PERIOD, top_n=3)], ids=lambda m: m.name)
def test_every_user_gets_the_same_top_k(model, train):
    model.fit(train)

    # user 99 is not in train
    recommended = model.recommend(pl.Series([1, 99]), k=2)

    assert set(recommended.columns) == {"uid", "item_id", "rank"}
    by_user = {uid: frame.sort("rank") for (uid,), frame in recommended.group_by("uid")}
    assert by_user.keys() == {1, 99}
    assert by_user[1]["rank"].to_list() == by_user[99]["rank"].to_list() == [1, 2]
    assert by_user[1]["item_id"].to_list() == by_user[99]["item_id"].to_list() == recommended_items(model, k=2)


@pytest.mark.parametrize(
    "model",
    [
        MostPop(top_n=2),
        DecayPop(decay_period=PERIOD, top_n=2),
        PersonalDecayPop(decay_period=PERIOD, global_decay_period=PERIOD, top_n=2),
    ],
    ids=lambda m: m.name,
)
def test_k_larger_than_top_n_raises(model, train):
    model.fit(train)

    with pytest.raises(ValueError, match="top-2"):
        model.recommend(pl.Series([1]), k=3)


def test_personal_decay_pop_fills_short_histories_with_global_top():
    train = pl.LazyFrame(
        {"uid": [1, 1, 1, 2, 3, 3], "item_id": [1, 2, 3, 1, 4, 1], "timestamp": [0, 20, 40, 5, 41, 42]}
    )
    model = PersonalDecayPop(decay_period=PERIOD, global_decay_period=PERIOD, top_n=3)
    model.fit(train)

    recommended = model.recommend(pl.Series([1, 2, 99]), k=3).sort("uid", "rank")

    assert recommended.columns == ["uid", "item_id", "rank"]
    assert recommended.rows() == [
        # full history: personal only
        (1, 3, 1),
        (1, 2, 2),
        (1, 1, 3),
        # one personal track, then global
        (2, 1, 1),
        (2, 4, 2),
        (2, 3, 3),
        # not in train: global top
        (99, 1, 1),
        (99, 4, 2),
        (99, 3, 3),
    ]


def test_personal_decay_pop_fallback_uses_global_decay_period(train):
    model = PersonalDecayPop(decay_period=PERIOD, global_decay_period=float("inf"), decay_factor=0.5, top_n=3)
    model.fit(train)

    # user 99 is not in train; without decay the global top is ordered by listens count
    recommended = model.recommend(pl.Series([99]), k=3).sort("rank")

    assert recommended["item_id"].to_list() == [A, B, C]
