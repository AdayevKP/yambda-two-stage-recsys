from pathlib import Path

import click

from yambda_two_stage_recsys.data.preprocessing import load_data, split_test
from yambda_two_stage_recsys.evaluation.evaluate import (
    evaluate_against_benchmark,
)
from yambda_two_stage_recsys.print_tools import print_table
from yambda_two_stage_recsys.recommenders.most_pop import MostPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_DIR = Path("results")
YAMBDA_RESULTS_PATH = RESULTS_DIR / "yambda_mostpop.json"
MY_RESULTS_PATH = RESULTS_DIR / "mine_mostpop.json"


@click.command()
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=7,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(precision: int) -> None:
    train, test = split_test(load_data(LISTENS_PATH))
    comparison = evaluate_against_benchmark(MostPop(100), train, test, MY_RESULTS_PATH, YAMBDA_RESULTS_PATH, precision)
    print_table(comparison, precision)


if __name__ == "__main__":
    main()
