import json
from pathlib import Path

import click
import polars as pl
from matplotlib.figure import Figure

from yambda_two_stage_recsys.print_tools import print_table

RESULTS_DIR = Path("results")
WINDOWS_RESULTS_PATH = RESULTS_DIR / "decaypop_windows_evaluation.json"
WINDOW_COLUMN = "decay_window_hours"


def load_metric_by_window(path: Path, metric: str) -> pl.DataFrame:
    """return: decay_window_hours | metric, sorted by window."""
    if not path.exists():
        raise click.ClickException(f"{path} not found, run scripts/evaluate_decay_windows.py first")

    table = pl.DataFrame(json.loads(path.read_text()))
    metrics = [column for column in table.columns if column != WINDOW_COLUMN]
    if metric not in metrics:
        raise click.BadParameter(f"{metric!r} is not in {path}, available: {', '.join(metrics)}", param_hint="--metric")

    return table.select(WINDOW_COLUMN, metric).sort(WINDOW_COLUMN)


def find_best_window(table: pl.DataFrame, metric: str) -> float:
    return table.sort(metric, descending=True, maintain_order=True)[WINDOW_COLUMN][0]


def plot_metric_by_window(table: pl.DataFrame, metric: str, path: Path) -> None:
    windows = table[WINDOW_COLUMN].to_list()

    figure = Figure(figsize=(8, 5), layout="constrained")
    ax = figure.subplots()
    ax.plot(windows, table[metric].to_list(), marker="o")
    ax.set_xscale("log")
    ax.set_xticks(windows, labels=[f"{window:g}" for window in windows])
    ax.minorticks_off()
    ax.set_xlabel("Decay window, hours")
    ax.set_ylabel(f"{metric} on validation")
    ax.grid(alpha=0.3)
    figure.savefig(path, dpi=150)


@click.command(help="Find the best DecayPop decay window by a metric, using saved validation results.")
@click.option("--metric", required=True, help="Metric to select the window by, e.g. ndcg@10.")
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=5,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(metric: str, precision: int) -> None:
    table = load_metric_by_window(WINDOWS_RESULTS_PATH, metric)
    print_table(table, precision)
    print(f"Best decay window by {metric}: {find_best_window(table, metric):g} hours")

    chart_path = RESULTS_DIR / f"decaypop_windows_{metric.replace('@', '_at_')}.png"
    plot_metric_by_window(table, metric, chart_path)
    print(f"Chart saved to {chart_path}")


if __name__ == "__main__":
    main()
