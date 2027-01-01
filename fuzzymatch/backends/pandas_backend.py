"""In-memory pandas backend (default for v1)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from ..blocking.exact import ExactBlock, _canonical_join_key, _is_valid_blocking_key
from ..blocking.sorted_neighborhood import SortedNeighborhood, _is_valid_blocking_record


@runtime_checkable
class BlockingBackend(Protocol):
    """Common protocol for blocking backends (pandas and DuckDB)."""

    name: str

    def block_exact(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
    ) -> list[tuple[Any, Any]]: ...

    def block_sorted_neighborhood(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
        window: int,
    ) -> list[tuple[Any, Any]]: ...

    def count_block_exact(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
    ) -> int: ...

    def count_sorted_neighborhood(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
        window: int,
    ) -> int: ...

    def block_for_blocker(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        blocker: Any,
    ) -> list[tuple[Any, Any]]: ...


class PandasBackend:
    """In-memory DataFrame backend using pandas directly.

    Suitable for datasets up to ~1M records; switch to DuckDB for larger.
    """

    name = "pandas"

    def create_candidate_index(self, pairs: list[tuple[int, int]]) -> pd.MultiIndex:
        return pd.MultiIndex.from_tuples(pairs, names=("left", "right"))

    def block_exact(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
    ) -> list[tuple[Any, Any]]:
        """Cross-file exact-key blocking."""
        return ExactBlock(fields).block(left, right).pairs

    def block_sorted_neighborhood(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
        window: int,
    ) -> list[tuple[Any, Any]]:
        """Cross-file sorted-neighborhood blocking."""
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        return SortedNeighborhood(fields, window=window).block(left, right).pairs

    def count_block_exact(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
    ) -> int:
        """Exact-block pair count via key histograms without pair materialization."""
        if not fields:
            raise ValueError("ExactBlock requires at least one field")
        left_mask = pd.Series(True, index=left.index)
        right_mask = pd.Series(True, index=right.index)
        for f in fields:
            left_mask &= _is_valid_blocking_key(left[f])
            right_mask &= _is_valid_blocking_key(right[f])
        lf = left[left_mask]
        rf = right[right_mask]
        if lf.empty or rf.empty:
            return 0
        numeric_cols = tuple(
            bool(
                pd.api.types.is_numeric_dtype(lf[f].dtype)
                and not pd.api.types.is_bool_dtype(lf[f].dtype)
                and pd.api.types.is_numeric_dtype(rf[f].dtype)
                and not pd.api.types.is_bool_dtype(rf[f].dtype)
            )
            for f in fields
        )
        left_counts: Counter[tuple[Any, ...]] = Counter(
            _canonical_join_key(vals, numeric_cols)
            for vals in zip(*(lf[f].tolist() for f in fields), strict=True)
        )
        right_counts: Counter[tuple[Any, ...]] = Counter(
            _canonical_join_key(vals, numeric_cols)
            for vals in zip(*(rf[f].tolist() for f in fields), strict=True)
        )
        return sum(cnt * right_counts.get(key, 0) for key, cnt in left_counts.items())

    def count_sorted_neighborhood(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        fields: list[str],
        window: int,
    ) -> int:
        """Sorted-neighborhood pair count via prefix sums in O(N log N) time."""
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if left.empty or right.empty:
            return 0
        sn = SortedNeighborhood(fields, window=window)
        valid_l = _is_valid_blocking_record(left, fields).to_numpy()
        valid_r = _is_valid_blocking_record(right, fields).to_numpy()
        keys_l = sn._key_series(left).tolist()
        keys_r = sn._key_series(right).tolist()

        records: list[tuple[str, int, int]] = [
            (str(k), 0, pos) for pos, k in enumerate(keys_l) if bool(valid_l[pos])
        ]
        records.extend((str(k), 1, pos) for pos, k in enumerate(keys_r) if bool(valid_r[pos]))
        if not records:
            return 0
        records.sort(key=lambda t: (t[0], t[1], t[2]))

        total = len(records)
        pref_r = [0] * (total + 1)
        for i, (_, org, _) in enumerate(records):
            pref_r[i + 1] = pref_r[i] + org

        count = 0
        for i, (_, org, _) in enumerate(records):
            if org == 0:
                lo = max(0, i - window)
                hi = min(total - 1, i + window)
                count += pref_r[hi + 1] - pref_r[lo]
        return count

    def block_for_blocker(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        blocker: Any,
    ) -> list[tuple[Any, Any]]:
        """Dispatch on blocker type using pandas implementations."""
        if isinstance(blocker, ExactBlock):
            return self.block_exact(left, right, blocker.fields)
        if isinstance(blocker, SortedNeighborhood):
            return self.block_sorted_neighborhood(left, right, blocker.fields, blocker.window)
        pairs: list[tuple[Any, Any]] = blocker.block(left, right).pairs
        return pairs
