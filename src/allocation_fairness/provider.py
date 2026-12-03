import io
from typing import Any

from aisc_plugin_interface import BaseInputProvider


class TableProvider(BaseInputProvider):
    """Reads an uploaded table as a DataFrame; parquet or CSV, detected from the content."""

    def _read_data(self, file_content: bytes) -> Any:
        import pandas as pd

        if file_content[:4] == b"PAR1":
            return pd.read_parquet(io.BytesIO(file_content))
        return pd.read_csv(io.BytesIO(file_content))
