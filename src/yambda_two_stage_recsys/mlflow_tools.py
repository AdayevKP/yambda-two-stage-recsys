from typing import Literal

type Split = Literal["val", "test"]


def mlflow_metric_name(metric: str, k: int, split: Split) -> str:
    """MLflow doesn't allow "@" in metric names."""
    return f"{split}_{metric}_at_{k}"


def to_mlflow_metrics(metrics: dict[str, float], split: Split) -> dict[str, float]:
    """Rename {"ndcg@10": ...} from `evaluate` into {"val_ndcg_at_10": ...}, where "val" is the split."""
    renamed: dict[str, float] = {}
    for name, value in metrics.items():
        metric, k = name.split("@")
        renamed[mlflow_metric_name(metric, int(k), split)] = value
    return renamed
