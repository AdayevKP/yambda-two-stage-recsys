import click

from common.print_tools import print_results
from yambda_two_stage_recsys.evaluate import evaluate
from yambda_two_stage_recsys.rankings.most_pop import MostPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"


@click.command()
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=7,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(precision: int) -> None:
    model = MostPop(100)
    result = evaluate(model, LISTENS_PATH, ks=[10, 50, 100])
    print_results(result, precision=precision)


if __name__ == "__main__":
    main()
