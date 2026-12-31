import json
from pathlib import Path

import click
import mlflow
import polars as pl

from yambda_two_stage_recsys.data.preprocessing import (
    load_data,
    split_validation,
)
from yambda_two_stage_recsys.evaluation.evaluate import evaluate
from yambda_two_stage_recsys.mlflow_tools import to_mlflow_metrics
from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop
from yambda_two_stage_recsys.settings import MLFLOW_TRACKING_URI

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_PATH = Path("results/decaypop_windows_evaluation.json")
HOUR_SECONDS = 60 * 60
MLFLOW_EXPERIMENT = "decay_pop"
KS = [10, 50, 100]


def evaluate_decay_windows(
    train: pl.LazyFrame, holdout: pl.LazyFrame, decay_windows_hours: list[float]
) -> list[dict[str, float]]:
    """
    Return a row per window: {"decay_window_hours": 3.0, "ndcg@10": ..., ...}, all metrics at each of KS.
    Each window is a nested MLflow run.
    """
    rows = []
    for window in decay_windows_hours:
        with mlflow.start_run(run_name=f"window_{window:g}h", nested=True):
            model = DecayPop(decay_period=window * HOUR_SECONDS, top_n=max(KS))
            mlflow.log_params(
                {
                    "decay_window_hours": window,
                    "decay_factor": model.decay_factor,
                    "top_n": model.top_n,
                }
            )
            metrics = evaluate(model, train, holdout, ks=KS)
            rows.append({"decay_window_hours": window, **metrics})

            mlflow_metrics = to_mlflow_metrics(metrics)
            mlflow.log_metrics(mlflow_metrics)

        # logged to the parent run, so UI draws in a one plot
        mlflow.log_metrics(mlflow_metrics)

    return rows


def find_best_windows(rows: list[dict[str, float]]) -> dict[str, float]:
    """
    Return the best window for each metric: {"ndcg@10": 3.0, ...}.
    Coverage is skipped: DecayPop recommends one list to all users, so it is the same for every window.
    """
    metrics = [name for name in rows[0] if name != "decay_window_hours" and not name.startswith("coverage@")]
    return {metric: max(rows, key=lambda row: row[metric])["decay_window_hours"] for metric in metrics}


@click.command(help="Evaluate DecayPop on validation for every decay window and save all metrics.")
@click.option(
    "--decay-windows-hours",
    type=click.FloatRange(min=0, min_open=True),
    multiple=True,
    default=[0.5, 1, 2, 3, 6, 12, 24],
    show_default=True,
    help="Decay window to evaluate, in hours. Repeat the option to pass several.",
)
def main(decay_windows_hours: tuple[float, ...]) -> None:
    train, val = split_validation(load_data(LISTENS_PATH))

    windows = sorted(set(decay_windows_hours))

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="tune_decay_window"):
        mlflow.log_params(
            {
                "model": DecayPop.name,
                "dataset": LISTENS_PATH,
                "decay_windows_hours": windows,
            }
        )
        rows = evaluate_decay_windows(train, val, windows)

        best_windows = to_mlflow_metrics(find_best_windows(rows))
        mlflow.log_params({f"best_window_hours_by_{metric}": window for metric, window in best_windows.items()})

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Metrics of {len(rows)} windows saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
