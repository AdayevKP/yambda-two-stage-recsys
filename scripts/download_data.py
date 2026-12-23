import click
from huggingface_hub import snapshot_download

DATASET_SIZES = ("50m", "500m", "5b")


@click.command(help="Download the Yambda dataset from Hugging Face.")
@click.option(
    "--size",
    type=click.Choice(DATASET_SIZES),
    default="50m",
    show_default=True,
    help="Dataset size to download.",
)
@click.option(
    "--local-dir",
    type=click.Path(file_okay=False),
    default="data/raw",
    show_default=True,
    help="Directory to save the data to.",
)
def main(size: str, local_dir: str) -> None:
    snapshot_download(
        repo_id="yandex/yambda",
        repo_type="dataset",
        allow_patterns=[
            f"flat/{size}/listens.parquet",
            f"flat/{size}/likes.parquet",
            f"flat/{size}/multi_event.parquet",
        ],
        local_dir=local_dir,
    )


if __name__ == "__main__":
    main()
