from pathlib import Path

import click

from yambda_two_stage_recsys.data.preprocessing import load_data, split_test
from yambda_two_stage_recsys.evaluation.evaluate import evaluate, save_results
from yambda_two_stage_recsys.print_tools import print_results
from yambda_two_stage_recsys.recommenders.personal_decay_pop import PersonalDecayPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_DIR = Path("results")
HOUR_SECONDS = 60 * 60
KS = [10, 50, 100]


@click.command(help="Evaluate PersonalDecayPop on test and save its metrics.")
@click.option(
    "--decay-window-hours",
    type=click.FloatRange(min=0, min_open=True),
    required=True,
    help="Personal decay window in hours, selected by scripts/select_decay_window.py.",
)
@click.option(
    "--fallback-decay-window-hours",
    type=click.FloatRange(min=0, min_open=True),
    required=True,
    help="Decay window of the global fallback in hours, selected by scripts/select_decay_window.py.",
)
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=7,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(decay_window_hours: float, fallback_decay_window_hours: float, precision: int) -> None:
    model = PersonalDecayPop(
        decay_period=decay_window_hours * HOUR_SECONDS,
        global_decay_period=fallback_decay_window_hours * HOUR_SECONDS,
        top_n=max(KS),
    )
    results_path = (
        RESULTS_DIR / f"mine_personal_decaypop_{decay_window_hours:g}h_fallback_{fallback_decay_window_hours:g}h.json"
    )

    train, test = split_test(load_data(LISTENS_PATH))
    metrics = evaluate(model, train, test, ks=KS)
    save_results(metrics, results_path)

    print_results(metrics, precision)
    print(f"Metrics saved to {results_path}")


if __name__ == "__main__":
    main()
