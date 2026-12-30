def mlflow_metric_name(metric: str, k: int) -> str:
    """MLflow doesn't allow "@" in metric names."""
    return f"val_{metric}_at_{k}"
