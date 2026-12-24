import math
import random
from collections.abc import Callable
from typing import Protocol

import polars as pl
import pytest

from yambda_two_stage_recsys.metrics.metrics import (
    NDCG,
    coverage,
    recall,
    validate_ranked,
)

# Readable track names -> integer item ids
A, B, C, D, X, Y, Z = range(1, 8)
# Filler tracks that are never targets
FILLER = list(range(100, 200))


class Metric(Protocol):
    """recall and NDCG: called with keyword arguments in these tests."""

    def __call__(self, k: int, ranked: pl.LazyFrame, target: pl.LazyFrame) -> float: ...


def idcg(m: int) -> float:
    """Ideal DCG with m relevant items at the top."""
    return sum(1 / math.log2(i + 1) for i in range(1, m + 1))


@pytest.fixture
def make_ranked() -> Callable[[dict[int, list[int]]], pl.LazyFrame]:
    """{uid: [item at rank 0, item at rank 1, ...]} -> uid | item_id | rank"""

    def _make(lists: dict[int, list[int]]) -> pl.LazyFrame:
        rows = [(uid, item, rank) for uid, items in lists.items() for rank, item in enumerate(items)]
        return pl.LazyFrame(rows, schema=["uid", "item_id", "rank"], orient="row")

    return _make


@pytest.fixture
def make_target() -> Callable[[dict[int, list[int]]], pl.LazyFrame]:
    """{uid: [target items, repeats allowed]} -> uid | item_id"""

    def _make(targets: dict[int, list[int]]) -> pl.LazyFrame:
        rows = [(uid, item) for uid, items in targets.items() for item in items]
        return pl.LazyFrame(rows, schema=["uid", "item_id"], orient="row")

    return _make


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (recall, 2 / 3),
        # DCG = 1/log2(3) + 1/log2(5); IDCG = 1 + 1/log2(3) + 1/log2(4)
        (NDCG, (1 / math.log2(3) + 1 / math.log2(5)) / idcg(3)),
    ],
    ids=["recall", "ndcg"],
)
def test_hits_in_the_middle_of_the_list(metric: Metric, expected: float, make_ranked, make_target):
    ranked = make_ranked({1: [X, A, Y, C, Z]})
    target = make_target({1: [A, B, C]})

    assert metric(k=5, ranked=ranked, target=target) == pytest.approx(expected)


def test_ndcg_baseline_value(make_ranked, make_target):
    ranked = make_ranked({1: [X, A, Y, C, Z]})
    target = make_target({1: [A, B, C]})

    # hits at positions 2 (A) and 4 (C); ideal list has 3 hits at positions 1-3
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / idcg(3)

    assert NDCG(k=5, ranked=ranked, target=target) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        # one hit; n_u = 5 because repeats count, so the denominator is min(5, 10) = 5
        (recall, 1 / 5),
        (NDCG, 1 / idcg(5)),
    ],
    ids=["recall", "ndcg"],
)
def test_repeated_target_counts_once_as_hit_but_fully_in_n_u(metric: Metric, expected: float, make_ranked, make_target):
    ranked = make_ranked({1: [A, *FILLER[:9]]})
    target = make_target({1: [A, A, A, A, A]})

    assert metric(k=10, ranked=ranked, target=target) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [recall, NDCG], ids=["recall", "ndcg"])
def test_perfect_ranking_scores_one(metric: Metric, make_ranked, make_target):
    ranked = make_ranked({1: [A, B, C, X, Y]})
    target = make_target({1: [A, B, C]})

    assert metric(k=5, ranked=ranked, target=target) == pytest.approx(1.0)


@pytest.mark.parametrize("metric", [recall, NDCG], ids=["recall", "ndcg"])
def test_items_beyond_k_are_ignored(metric: Metric, make_ranked, make_target):
    ranked = make_ranked({1: [X, A]})  # the only hit is at rank 1
    target = make_target({1: [A]})

    assert metric(k=1, ranked=ranked, target=target) == 0.0


@pytest.mark.parametrize("metric", [recall, NDCG], ids=["recall", "ndcg"])
def test_user_with_no_hits_counts_as_zero_in_average(metric: Metric, make_ranked, make_target):
    hit_only = metric(k=5, ranked=make_ranked({1: [X, A, Y, C, Z]}), target=make_target({1: [A, B, C]}))

    ranked = make_ranked({1: [X, A, Y, C, Z], 2: [X, Y, Z, *FILLER[:2]]})
    target = make_target({1: [A, B, C], 2: [D]})

    assert metric(k=5, ranked=ranked, target=target) == pytest.approx(hit_only / 2)


@pytest.mark.parametrize("metric", [recall, NDCG], ids=["recall", "ndcg"])
def test_target_user_missing_from_ranked_counts_as_zero(metric: Metric, make_ranked, make_target):
    hit_only = metric(k=5, ranked=make_ranked({1: [X, A, Y, C, Z]}), target=make_target({1: [A, B, C]}))

    ranked = make_ranked({1: [X, A, Y, C, Z]})
    target = make_target({1: [A, B, C], 2: [D]})  # user 2 has targets but no recommendations

    assert metric(k=5, ranked=ranked, target=target) == pytest.approx(hit_only / 2)


@pytest.mark.parametrize("metric", [recall, NDCG], ids=["recall", "ndcg"])
def test_result_depends_on_rank_not_row_order(metric: Metric, make_ranked, make_target):
    ranked = make_ranked({1: [X, A, Y, C, Z], 2: [B, X, D, Y, Z]})
    target = make_target({1: [A, B, C], 2: [D, D]})

    rows = ranked.collect().rows()
    random.Random(0).shuffle(rows)
    shuffled = pl.LazyFrame(rows, schema=["uid", "item_id", "rank"], orient="row")

    assert metric(k=5, ranked=shuffled, target=target) == pytest.approx(metric(k=5, ranked=ranked, target=target))


def test_recall_denominator_is_capped_at_k(make_ranked, make_target):
    ranked = make_ranked({1: [A, B, C, D, X]})
    target = make_target({1: [A, B, C, D, X, Y, Z, *FILLER[:3]]})  # 10 targets, all 5 recommendations hit

    assert recall(k=5, ranked=ranked, target=target) == pytest.approx(1.0)


def test_coverage_counts_distinct_tracks_across_users(make_ranked):
    ranked = make_ranked({1: [A, B, C], 2: [B, C, D]})  # distinct: A, B, C, D

    assert coverage(k=3, ranked=ranked, items_num=10) == pytest.approx(4 / 10)


def test_coverage_only_looks_at_top_k(make_ranked):
    ranked = make_ranked({1: [A, B, C], 2: [B, D, X]})  # top-1: A, B

    assert coverage(k=1, ranked=ranked, items_num=10) == pytest.approx(2 / 10)


def test_validate_ranked_accepts_unique_pairs(make_ranked):
    # same item for different users is fine
    validate_ranked(make_ranked({1: [A, B, C], 2: [A, B, C]}))


def test_validate_ranked_raises_on_duplicate_pair(make_ranked):
    with pytest.raises(ValueError, match="deduplicated"):
        validate_ranked(make_ranked({1: [A, A, B]}))
