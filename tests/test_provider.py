import io

import pandas as pd

from allocation_fairness.provider import TableProvider


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()


def test_reads_parquet_and_csv(long_table):
    for raw in (to_parquet_bytes(long_table), long_table.to_csv(index=False).encode()):
        df = TableProvider(raw).get_data()
        assert list(df.columns) == list(long_table.columns) and len(df) == len(long_table)


def test_parquet_is_detected_by_content_and_keeps_values(long_table):
    df = TableProvider(to_parquet_bytes(long_table)).get_data()
    assert df["value"].tolist() == long_table["value"].tolist()
    assert df["entity"].tolist() == long_table["entity"].tolist()


def test_csv_keeps_values_and_types(long_table):
    df = TableProvider(long_table.to_csv(index=False).encode()).get_data()
    assert df["type"].tolist() == long_table["type"].tolist()
    assert df["value"].tolist() == long_table["value"].tolist()
