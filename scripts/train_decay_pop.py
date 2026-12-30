from pathlib import Path

import click
import mlflow
import polars as pl

from yambda_two_stage_recsys.data.preprocessing import (
    load_data,
    split_validation,
)
from yambda_two_stage_recsys.evaluation.evaluate import evaluate
from yambda_two_stage_recsys.metrics import get_all_metrics
from yambda_two_stage_recsys.mlflow_tools import to_mlflow_metrics
from yambda_two_stage_recsys.print_tools import print_table
from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop
from yambda_two_stage_recsys.settings import MLFLOW_TRACKING_URI

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_DIR = Path("results")
HOUR_SECONDS = 60 * 60
MLFLOW_EXPERIMENT = "decay_pop"


def tune_decay_window(
    train: pl.LazyFrame,
    holdout: pl.LazyFrame,
    selection_metric: str,
    decay_windows_hours: list[float],
    k: int,
) -> tuple[float, dict[str, float]]:
    """
    Return the best window by `selection_metric`@`k` and all its metrics.
    Every metric is logged at each of KS. Each window is a nested MLflow run.
    """
    ks = [10, 50, 100]
    metrics_by_window: dict[float, dict[str, float]] = {}
    for window in decay_windows_hours:
        with mlflow.start_run(run_name=f"window_{window:g}h", nested=True):
            model = DecayPop(decay_period=window * HOUR_SECONDS, top_n=max(ks))
            mlflow.log_params(
                {
                    "decay_window_hours": window,
                    "decay_factor": model.decay_factor,
                    "top_n": model.top_n,
                }
            )
            metrics = evaluate(model, train, holdout, ks=ks)
            metrics_by_window[window] = metrics

            mlflow_metrics = to_mlflow_metrics(metrics)
            mlflow.log_metrics(mlflow_metrics)

        # logged to the parent run, so UI draws a line: metric value by window size
        mlflow.log_metrics(
            {f"{name}_by_minutes": value for name, value in mlflow_metrics.items()},
            step=int(60 * window),
        )

    scores = {
        window: metrics[f"{selection_metric}@{k}"]
        for window, metrics in metrics_by_window.items()
    }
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
    return best_window, metrics_by_window[best_window]


def parse_metric(
    _: click.Context, __: click.Parameter, value: str
) -> tuple[str, int]:
    """Parse "ndcg@10" into ("ndcg", 10)."""
    name, ___, k = value.partition("@")
    if name not in get_all_metrics() or not k.isdecimal() or int(k) < 1:
        raise click.BadParameter(
            f"{value!r} should look like 'ndcg@10', available metrics: {', '.join(get_all_metrics())}"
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
def main(
    decay_windows_hours: tuple[float, ...],
    selection_metric: tuple[str, int],
) -> None:
    data = load_data(LISTENS_PATH)
    train, val = split_validation(data)

    metric_name, k = selection_metric

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="tune_decay_window"):
        mlflow.log_params(
            {
                "model": DecayPop.name,
                "dataset": LISTENS_PATH,
                "selection_metric": f"{metric_name}@{k}",
                "decay_windows_hours": list(decay_windows_hours),
            }
        )
        best_window, best_window_metrics = tune_decay_window(
            train, val, metric_name, list(decay_windows_hours), k
        )
        mlflow.log_param("best_decay_window_hours", best_window)
        mlflow.log_metrics(to_mlflow_metrics(best_window_metrics))

    print(f"Best decay window: {best_window} hours")


if __name__ == "__main__":
    main()
