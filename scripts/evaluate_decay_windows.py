import json
from collections.abc import Callable
from functools import partial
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
from yambda_two_stage_recsys.recommenders.personal_decay_pop import PersonalDecayPop
from yambda_two_stage_recsys.settings import MLFLOW_TRACKING_URI

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_PATH = Path("results/decaypop_windows_evaluation.json")
PERSONAL_RESULTS_PATH = Path("results/personal_decaypop_windows_evaluation.json")
HOUR_SECONDS = 60 * 60
MLFLOW_EXPERIMENT = "decay_pop"
PERSONAL_MLFLOW_EXPERIMENT = "personal_decay_pop"
KS = [10, 50, 100]


type ModelFactory = Callable[[float], DecayPop | PersonalDecayPop]


def make_global_model(window_hours: float) -> DecayPop:
    return DecayPop(decay_period=window_hours * HOUR_SECONDS, top_n=max(KS))


def make_personal_model(window_hours: float, fallback_window_hours: float) -> PersonalDecayPop:
    return PersonalDecayPop(
        decay_period=window_hours * HOUR_SECONDS,
        global_decay_period=fallback_window_hours * HOUR_SECONDS,
        top_n=max(KS),
    )


def evaluate_decay_windows(
    train: pl.LazyFrame,
    holdout: pl.LazyFrame,
    decay_windows_hours: list[float],
    make_model: ModelFactory,
) -> list[dict[str, float]]:
    """
    Return a row per window: {"decay_window_hours": 3.0, "ndcg@10": ..., ...}, all metrics at each of KS.
    `make_model` creates a model from a window in hours. Each window is a nested MLflow run.
    """
    rows = []
    for window in decay_windows_hours:
        with mlflow.start_run(run_name=f"window_{window:g}h", nested=True):
            model = make_model(window)
            mlflow.log_params(
                {
                    "decay_window_hours": window,
                    "decay_factor": model.decay_factor,
                    "top_n": model.top_n,
                }
            )
            metrics = evaluate(model, train, holdout, ks=KS)
            rows.append({"decay_window_hours": window, **metrics})

            mlflow.log_metrics(to_mlflow_metrics(metrics, split="val"))

    return rows


def find_best_windows(rows: list[dict[str, float]], personalized: bool) -> dict[str, float]:
    """
    Return the best window for each metric: {"ndcg@10": 3.0, ...}.
    Coverage is skipped for global DecayPop: it recommends one list to all users, so it is the same for every window.
    """
    metrics = [
        name for name in rows[0] if name != "decay_window_hours" and (personalized or not name.startswith("coverage@"))
    ]
    return {metric: max(rows, key=lambda row: row[metric])["decay_window_hours"] for metric in metrics}


@click.command(help="Evaluate DecayPop or PersonalDecayPop on validation for every decay window and save all metrics.")
@click.option(
    "--decay-windows-hours",
    type=click.FloatRange(min=0, min_open=True),
    multiple=True,
    default=[0.5, 1, 2, 3, 6, 12, 24],
    show_default=True,
    help="Decay window to evaluate, in hours. Repeat the option to pass several.",
)
@click.option("--personalized", is_flag=True, help="Evaluate PersonalDecayPop instead of global DecayPop.")
@click.option(
    "--fallback-decay-window-hours",
    type=click.FloatRange(min=0, min_open=True),
    help="Decay window of the global fallback, in hours. Required with --personalized, not allowed without it.",
)
def main(decay_windows_hours: tuple[float, ...], personalized: bool, fallback_decay_window_hours: float | None) -> None:
    if personalized and fallback_decay_window_hours is None:
        raise click.UsageError("--fallback-decay-window-hours is required with --personalized")
    if not personalized and fallback_decay_window_hours is not None:
        raise click.UsageError("--fallback-decay-window-hours can only be used with --personalized")

    model_maker: ModelFactory = make_global_model
    if personalized and fallback_decay_window_hours is not None:
        model_maker = partial(make_personal_model, fallback_window_hours=fallback_decay_window_hours)

    results_path = PERSONAL_RESULTS_PATH if personalized else RESULTS_PATH

    train, val = split_validation(load_data(LISTENS_PATH))

    windows = sorted(set(decay_windows_hours))

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(PERSONAL_MLFLOW_EXPERIMENT if personalized else MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="tune_decay_window"):
        mlflow.log_params(
            {
                "model": PersonalDecayPop.name if personalized else DecayPop.name,
                "dataset": LISTENS_PATH,
                "decay_windows_hours": windows,
            }
        )
        if personalized:
            mlflow.log_param("fallback_decay_window_hours", fallback_decay_window_hours)

        rows = evaluate_decay_windows(train, val, windows, model_maker)

        best_windows = to_mlflow_metrics(find_best_windows(rows, personalized), split="val")
        mlflow.log_params({f"best_window_hours_by_{metric}": window for metric, window in best_windows.items()})

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Metrics of {len(rows)} windows saved to {results_path}")


if __name__ == "__main__":
    main()
