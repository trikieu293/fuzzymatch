"""Backends: data storage abstractions (pandas and DuckDB)."""

from .duckdb_backend import DuckDBBackend
from .pandas_backend import BlockingBackend, PandasBackend

__all__ = ["BlockingBackend", "DuckDBBackend", "PandasBackend"]
