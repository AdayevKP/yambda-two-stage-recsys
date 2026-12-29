from pathlib import Path

import click
import polars as pl

from yambda_two_stage_recsys.data.preprocessing import (
    load_data,
    split_test,
    split_validation,
)
from yambda_two_stage_recsys.evaluation.evaluate import evaluate
from yambda_two_stage_recsys.metrics import get_all_metrics
from yambda_two_stage_recsys.print_tools import print_results, print_table
from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_DIR = Path("results")
YAMBDA_RESULTS_PATH = RESULTS_DIR / "yambda_mostpop.json"
MY_RESULTS_PATH = RESULTS_DIR / "mine_mostpop.json"
HOUR_SECONDS = 60 * 60


def tune_decay_window(
    train: pl.LazyFrame,
    holdout: pl.LazyFrame,
    selection_metric: str,
    decay_windows_hours: list[float],
    k: int,
) -> float:
    scores = {}
    for window in decay_windows_hours:
        model = DecayPop(decay_period=window * HOUR_SECONDS, top_n=k)
        metrics = evaluate(
            model, train, holdout, ks=[k], metrics=[selection_metric]
        )
        scores[window] = metrics[f"{selection_metric}@{k}"]

    best_window = max(scores, key=lambda h: scores[h])

    print_table(
        pl.DataFrame(
            {
                "decay_window_hours": list(scores.keys()),
                f"{selection_metric}@{k}": list(scores.values()),
            }
        ),
        precision=5,
    )
    return best_window


def parse_metric(
    ctx: click.Context, param: click.Parameter, value: str
) -> tuple[str, int]:
    """Parse "ndcg@10" into ("ndcg", 10)."""
    name, _, k = value.partition("@")
    if name not in get_all_metrics() or not k.isdecimal() or int(k) < 1:
        raise click.BadParameter(
            f"{value!r} should look like 'ndcg@10', "
            f"available metrics: {', '.join(get_all_metrics())}"
        )
    return name, int(k)


@click.command()
@click.option(
    "--decay-windows-hours",
    type=click.FloatRange(min=0, min_open=True),
    multiple=True,
    default=[0.5, 1, 2, 3, 6, 12, 24],
    show_default=True,
    help="Decay window to try, in hours. Repeat the option to pass several.",
)
@click.option(
    "--selection-metric",
    callback=parse_metric,
    default="ndcg@10",
    show_default=True,
    help="Validation metric used to choose the best decay window.",
)
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=7,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(
    decay_windows_hours: tuple[float, ...],
    selection_metric: tuple[str, int],
    precision: int,
) -> None:
    data = load_data(LISTENS_PATH)
    train, val = split_validation(data)

    metric_name, k = selection_metric
    best_window = tune_decay_window(
        train, val, metric_name, list(decay_windows_hours), k
    )
    print(f"Best decay window: {best_window} hours")

    # final model
    ks = [10, 100]
    train, test = split_test(data)
    model = DecayPop(decay_period=best_window * HOUR_SECONDS, top_n=max(ks))

    metrics = evaluate(model, train, test, ks=ks)

    print_results(metrics, precision=precision)


if __name__ == "__main__":
    main()
