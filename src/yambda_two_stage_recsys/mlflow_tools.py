def mlflow_metric_name(metric: str, k: int) -> str:
    """MLflow doesn't allow "@" in metric names."""
    return f"val_{metric}_at_{k}"


def to_mlflow_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Rename {"ndcg@10": ...} from `evaluate` into {"val_ndcg_at_10": ...}."""
    renamed: dict[str, float] = {}
    for name, value in metrics.items():
        metric, k = name.split("@")
        renamed[mlflow_metric_name(metric, int(k))] = value
    return renamed
