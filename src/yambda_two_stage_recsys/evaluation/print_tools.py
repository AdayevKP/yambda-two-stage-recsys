import polars as pl


def _print_table(table: pl.DataFrame, precision: int) -> None:
    with pl.Config(
        float_precision=precision,
        tbl_formatting="MARKDOWN",
        tbl_cols=-1,
        tbl_rows=-1,
        tbl_width_chars=1000,
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
    ):
        print(table)


def print_results(result: dict[str, float | str], precision: int) -> None:
    # columns = sorted(result, key=lambda name: name)
    _print_table(pl.DataFrame({name: [result[name]] for name in result}), precision)


def print_comparison(
    result: dict[str, float],
    reference: dict[str, float],
    result_name: str,
    reference_name: str,
    precision: int,
) -> None:
    """Print both results and the difference of `result` relative to `reference` in percent."""
    if result.keys() != reference.keys():
        raise ValueError(f"Metrics differ: {sorted(result.keys() ^ reference.keys())}")

    columns = {"Model": [reference_name, result_name, "Difference, %"]}
    for name, expected in reference.items():
        actual = result[name]
        if expected != 0:
            # "z" turns "-0.00" into "+0.00"
            difference = f"{(actual - expected) / expected * 100:+z.{precision}f}%"
        else:
            difference = "n/a"
        columns[name] = [f"{expected:.{precision}f}", f"{actual:.{precision}f}", difference]

    _print_table(pl.DataFrame(columns), precision)
