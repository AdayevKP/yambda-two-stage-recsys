from collections.abc import Mapping

import polars as pl


def print_table(table: pl.DataFrame, precision: int) -> None:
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


def print_results(result: Mapping[str, float | str], precision: int) -> None:
    # columns = sorted(result, key=lambda name: name)
    print_table(pl.DataFrame({name: [result[name]] for name in result}), precision)
