from pathlib import Path

import click

from yambda_two_stage_recsys.data.preprocessing import load_data, split_test
from yambda_two_stage_recsys.evaluation.evaluate import (
    evaluate_against_benchmark,
)
from yambda_two_stage_recsys.print_tools import print_table
from yambda_two_stage_recsys.recommenders.decay_pop import DecayPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_DIR = Path("results")
YAMBDA_RESULTS_PATH = RESULTS_DIR / "yambda_decaypop.json"
HOUR_SECONDS = 60 * 60


@click.command()
@click.option(
    "--decay-window-hours",
    type=click.FloatRange(min=0, min_open=True),
    required=True,
    help="Decay window in hours, selected by scripts/select_decay_window.py.",
)
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=7,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(decay_window_hours: float, precision: int) -> None:
    model = DecayPop(decay_period=decay_window_hours * HOUR_SECONDS, top_n=100)
    my_results_path = RESULTS_DIR / f"mine_decaypop_{decay_window_hours:g}h.json"

    train, test = split_test(load_data(LISTENS_PATH))
    comparison = evaluate_against_benchmark(model, train, test, my_results_path, YAMBDA_RESULTS_PATH, precision)
    print_table(comparison, precision)


if __name__ == "__main__":
    main()
