"""DuckDB-backed candidate generation (v1.3 Phase B).

Pushes exact-key and sorted-neighborhood blocking into SQL so cross-file
joins scale past comfortable pandas memory. Pairs are returned with the
frames' original index labels, byte-compatible with the pandas blockers.
MinHashLSH is not pushed down (Python-side only, documented scope).
"""

from __future__ import annotations

import itertools
from typing import Any

import pandas as pd

_LIDX = "__fm_lidx"
_RIDX = "__fm_ridx"
_POS = "__fm_pos"
_ROWNUM = "__fm_rn"


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQL identifier, escaping embedded double quotes."""
    return '"' + str(name).replace('"', '""') + '"'


def _register(con: Any, df: pd.DataFrame, view: str, idx_col: str) -> None:
    frame = df.reset_index(names=idx_col).copy()
    frame[_POS] = range(len(frame))
    con.register(view, frame)


def _valid_key_sql(alias: str, col: str) -> str:
    q_col = _quote_ident(col)
    return (
        f"{alias}.{q_col} IS NOT NULL AND "
        f"LOWER(REGEXP_REPLACE(CAST({alias}.{q_col} AS VARCHAR), '^\\s+|\\s+$', '', 'g')) "
        f"NOT IN ('', 'nan', 'none')"
    )


def _eq_predicate(left: pd.DataFrame, right: pd.DataFrame, col: str) -> str:
    q_col = _quote_ident(col)
    l_dtype = left[col].dtype
    r_dtype = right[col].dtype
    if pd.api.types.is_bool_dtype(l_dtype) and pd.api.types.is_bool_dtype(r_dtype):
        return f"CAST(l.{q_col} AS BOOLEAN) = CAST(r.{q_col} AS BOOLEAN)"
    if (
        pd.api.types.is_numeric_dtype(l_dtype)
        and not pd.api.types.is_bool_dtype(l_dtype)
        and pd.api.types.is_numeric_dtype(r_dtype)
        and not pd.api.types.is_bool_dtype(r_dtype)
    ):
        return f"CAST(l.{q_col} AS DOUBLE) = CAST(r.{q_col} AS DOUBLE)"
    return f"CAST(l.{q_col} AS VARCHAR) = CAST(r.{q_col} AS VARCHAR)"


class DuckDBBackend:
    """SQL candidate generation over DuckDB-registered frames."""

    name = "duckdb"
    _seq = itertools.count(1)

    def __init__(self) -> None:
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
            raise ImportError(
                "DuckDBBackend requires the 'duckdb' package. "
                "Install with: pip install fuzzymatch[duckdb]"
            ) from exc
        self._con = duckdb.connect(config={"enable_external_access": False})

    def __enter__(self) -> DuckDBBackend:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _next_views(self) -> tuple[str, str, str]:
        tag = next(self._seq)
        return f"fm_left_{tag}", f"fm_right_{tag}", f"fm_sn_ord_{tag}"

    def _key_expr(self, fields: list[str]) -> str:
        return " || '|' || ".join(f"CAST({_quote_ident(f)} AS VARCHAR)" for f in fields)

    def block_exact(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
    ) -> list[tuple[Any, Any]]:
        """Cross join on exact equality of the composite key."""
        v_left, v_right, _ = self._next_views()
        _register(self._con, left, v_left, _LIDX)
        _register(self._con, right, v_right, _RIDX)
        try:
            on = " AND ".join(_eq_predicate(left, right, f) for f in fields)
            valid = " AND ".join(
                f"{_valid_key_sql('l', f)} AND {_valid_key_sql('r', f)}" for f in fields
            )
            rel = self._con.sql(
                f"""
                SELECT l.{_LIDX} AS li, r.{_RIDX} AS ri
                FROM {v_left} l JOIN {v_right} r ON {on}
                WHERE {valid}
                ORDER BY li, ri
                """
            )
            return [(li, ri) for li, ri in rel.fetchall()]
        finally:
            self._con.unregister(v_left)
            self._con.unregister(v_right)

    def _sn_pair_query(
        self,
        v_left: str,
        v_right: str,
        fields: list[str],
        window: int,
    ) -> str:
        key = self._key_expr(fields)
        where_l = " AND ".join(_valid_key_sql(v_left, f) for f in fields)
        where_r = " AND ".join(_valid_key_sql(v_right, f) for f in fields)
        return f"""
            WITH merged AS MATERIALIZED (
                SELECT {_LIDX} AS idx, 0 AS org, {key} AS k,
                       {_POS} AS pos FROM {v_left}
                WHERE {where_l}
                UNION ALL
                SELECT {_RIDX} AS idx, 1 AS org, {key} AS k,
                       {_POS} AS pos FROM {v_right}
                WHERE {where_r}
            ),
            ordered AS MATERIALIZED (
                SELECT idx, org,
                       ROW_NUMBER() OVER (
                            ORDER BY k, org, pos
                        ) AS {_ROWNUM}
                FROM merged
            ),
            forward AS (
                -- left-origin rows pairing right-origin rows ranked after them
                SELECT a.idx AS li, b.idx AS ri
                FROM ordered a JOIN ordered b
                  ON a.org = 0 AND b.org = 1
                 AND b.{_ROWNUM} > a.{_ROWNUM}
                 AND b.{_ROWNUM} <= a.{_ROWNUM} + {int(window)}
            ),
            backward AS (
                -- right-origin rows ranked before a left-origin row
                SELECT a.idx AS li, b.idx AS ri
                FROM ordered a JOIN ordered b
                  ON a.org = 0 AND b.org = 1
                 AND b.{_ROWNUM} < a.{_ROWNUM}
                 AND b.{_ROWNUM} >= a.{_ROWNUM} - {int(window)}
            )
            SELECT li, ri FROM (
                SELECT li, ri FROM forward
                UNION ALL
                SELECT li, ri FROM backward
            )
            ORDER BY li, ri
        """

    def block_sorted_neighborhood(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
        window: int,
    ) -> list[tuple[Any, Any]]:
        """Sorted-neighborhood via one merged ordering + directional joins.

        Mirrors SortedNeighborhood's cross-file semantics: records from both
        sides are merged into a single key-sorted sequence and paired only
        across origins within ``window`` neighbours (both directions).
        """
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        v_left, v_right, _ = self._next_views()
        _register(self._con, left, v_left, _LIDX)
        _register(self._con, right, v_right, _RIDX)
        try:
            rel = self._con.sql(self._sn_pair_query(v_left, v_right, fields, window))
            return [(li, ri) for li, ri in rel.fetchall()]
        finally:
            self._con.unregister(v_left)
            self._con.unregister(v_right)

    def count_block_exact(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
    ) -> int:
        """Exact-block pair count without materializing pairs."""
        v_left, v_right, _ = self._next_views()
        _register(self._con, left, v_left, _LIDX)
        _register(self._con, right, v_right, _RIDX)
        try:
            on = " AND ".join(_eq_predicate(left, right, f) for f in fields)
            valid = " AND ".join(
                f"{_valid_key_sql('l', f)} AND {_valid_key_sql('r', f)}" for f in fields
            )
            rows = self._con.execute(
                f"SELECT COUNT(*) FROM {v_left} l JOIN {v_right} r ON {on} WHERE {valid}"
            ).fetchall()
            assert rows
            return int(rows[0][0])
        finally:
            self._con.unregister(v_left)
            self._con.unregister(v_right)

    def count_sorted_neighborhood(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
        window: int,
    ) -> int:
        """Sorted-neighborhood pair count without materializing pairs."""
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        v_left, v_right, t_ord = self._next_views()
        _register(self._con, left, v_left, _LIDX)
        _register(self._con, right, v_right, _RIDX)
        try:
            # Forward and backward branches are disjoint (rank direction), so
            # counting them separately avoids the planner pathology seen when
            # wrapping their UNION ALL in an aggregate.
            key = self._key_expr(fields)
            where_l = " AND ".join(_valid_key_sql(v_left, f) for f in fields)
            where_r = " AND ".join(_valid_key_sql(v_right, f) for f in fields)
            base = f"""
                CREATE OR REPLACE TEMP TABLE {t_ord} AS
                SELECT idx, org, ROW_NUMBER() OVER (ORDER BY k, org, pos) AS {_ROWNUM}
                FROM (
                    SELECT {_LIDX} AS idx, 0 AS org, {key} AS k,
                            {_POS} AS pos FROM {v_left}
                    WHERE {where_l}
                    UNION ALL
                    SELECT {_RIDX} AS idx, 1 AS org, {key} AS k,
                            {_POS} AS pos FROM {v_right}
                    WHERE {where_r}
                )
            """
            self._con.execute(base)
            forward = self._con.execute(
                f"""
                SELECT COUNT(*) FROM {t_ord} a JOIN {t_ord} b
                  ON a.org = 0 AND b.org = 1
                 AND b.{_ROWNUM} > a.{_ROWNUM}
                 AND b.{_ROWNUM} <= a.{_ROWNUM} + {int(window)}
                """
            ).fetchall()
            backward = self._con.execute(
                f"""
                SELECT COUNT(*) FROM {t_ord} a JOIN {t_ord} b
                  ON a.org = 0 AND b.org = 1
                 AND b.{_ROWNUM} < a.{_ROWNUM}
                 AND b.{_ROWNUM} >= a.{_ROWNUM} - {int(window)}
                """
            ).fetchall()
            assert forward and backward
            return int(forward[0][0]) + int(backward[0][0])
        finally:
            self._con.execute(f"DROP TABLE IF EXISTS {t_ord}")
            self._con.unregister(v_left)
            self._con.unregister(v_right)

    def block_for_blocker(
        self, left: pd.DataFrame, right: pd.DataFrame, blocker: Any
    ) -> list[tuple[Any, Any]]:
        """Dispatch on blocker type; unsupported strategies are rejected."""
        from ..blocking import ExactBlock, SortedNeighborhood

        if isinstance(blocker, ExactBlock):
            return self.block_exact(left, right, blocker.fields)
        if isinstance(blocker, SortedNeighborhood):
            return self.block_sorted_neighborhood(left, right, blocker.fields, blocker.window)
        raise NotImplementedError(
            f"DuckDB backend does not support {type(blocker).__name__}; "
            "use blocking_backend='pandas' for this strategy."
        )

    def close(self) -> None:
        self._con.close()
