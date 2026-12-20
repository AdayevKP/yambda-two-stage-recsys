import argparse

from huggingface_hub import snapshot_download

DATASET_SIZES = ("50m", "500m", "5b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the Yambda dataset from Hugging Face.")
    parser.add_argument(
        "--size",
        choices=DATASET_SIZES,
        default="50m",
        help="Dataset size to download (default: %(default)s).",
    )
    parser.add_argument(
        "--local-dir",
        default="data/raw",
        help="Directory to save the data to (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    snapshot_download(
        repo_id="yandex/yambda",
        repo_type="dataset",
        allow_patterns=[
            f"flat/{args.size}/listens.parquet",
            f"flat/{args.size}/likes.parquet"
        ],
        local_dir=args.local_dir,
    )


if __name__ == "__main__":
    main()
