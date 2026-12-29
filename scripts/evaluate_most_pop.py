import json
from pathlib import Path

import click
import polars as pl

from yambda_two_stage_recsys.data.preprocessing import load_data, split_test
from yambda_two_stage_recsys.evaluation.evaluate import compare, evaluate
from yambda_two_stage_recsys.print_tools import print_table
from yambda_two_stage_recsys.recommenders.most_pop import MostPop

LISTENS_PATH = "data/raw/flat/50m/listens.parquet"
RESULTS_DIR = Path("results")
YAMBDA_RESULTS_PATH = RESULTS_DIR / "yambda_mostpop.json"
MY_RESULTS_PATH = RESULTS_DIR / "mine_mostpop.json"


def load_results(path: Path) -> dict[str, float]:
    """Flatten {"ndcg": {"10": ...}} into {"ndcg@10": ...}."""
    metrics = json.loads(path.read_text())
    return {f"{metric}@{k}": value for metric, by_k in metrics.items() for k, value in by_k.items()}


def save_results(metrics: dict[str, float], path: Path) -> None:
    """Save {"ndcg@10": ...} as {"ndcg": {"10": ...}}, the inverse of `load_results`."""
    nested: dict[str, dict[str, float]] = {}
    for name, value in metrics.items():
        metric, k = name.split("@")
        nested.setdefault(metric, {})[k] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nested, indent=2) + "\n")


@click.command()
@click.option(
    "--precision",
    type=click.IntRange(min=0),
    default=7,
    show_default=True,
    help="Number of decimal places in the printed metrics.",
)
def main(precision: int) -> None:
    data = load_data(LISTENS_PATH)
    train, test = split_test(data)
    model = MostPop(100)

    metrics = evaluate(model, train, test, ks=[10, 50, 100])
    save_results(metrics, MY_RESULTS_PATH)

    print_table(
        pl.DataFrame(
            compare(
                metrics,
                load_results(YAMBDA_RESULTS_PATH),
                result_name=f"{model.name}(Mine)",
                reference_name=f"{model.name}(yambda)",
                precision=precision,
            )
        ),
        precision,
    )


if __name__ == "__main__":
    main()
