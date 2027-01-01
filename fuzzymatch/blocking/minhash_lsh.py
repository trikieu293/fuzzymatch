"""MinHash LSH blocking for set/Jaccard similarity (wraps datasketch)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from datasketch import MinHash
from datasketch import MinHashLSH as DSL

from .base import CandidateIndex
from .exact import _is_valid_blocking_key


class MinHashLSH:
    """LSH blocking over character n-gram sets, using datasketch MinHashLSH.

    Produces candidate pairs whose Jaccard similarity (over character shingles)
    is approximately >= threshold.
    """

    def __init__(
        self,
        fields: list[str],
        threshold: float = 0.7,
        num_perm: int = 128,
        shingle_size: int = 3,
    ):
        if not fields:
            raise ValueError("MinHashLSH requires at least one field")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if num_perm < 1:
            raise ValueError(f"num_perm must be >= 1, got {num_perm}")
        if shingle_size < 1:
            raise ValueError(f"shingle_size must be >= 1, got {shingle_size}")
        self.fields = fields
        self.threshold = threshold
        self.num_perm = num_perm
        self.shingle_size = shingle_size

    def _shingles(self, text: str) -> list[str]:
        k = self.shingle_size
        if len(text) < k:
            return [text]
        return [text[i : i + k] for i in range(len(text) - k + 1)]

    def _minhash(self, text: str) -> MinHash:
        mh = MinHash(num_perm=self.num_perm)
        for sh in self._shingles(text):
            mh.update(sh.encode("utf-8"))
        return mh

    def _valid_texts(self, df: pd.DataFrame) -> list[tuple[int, Any, str]]:
        """Collect (pos, orig_idx, text) for rows with at least one valid field value."""
        if df.empty:
            return []
        valid_masks = [_is_valid_blocking_key(df[c]).to_numpy() for c in self.fields]
        col_values = [df[c].tolist() for c in self.fields]
        indices = list(df.index)
        out: list[tuple[int, Any, str]] = []
        for pos, idx in enumerate(indices):
            parts = [
                str(col_values[c_i][pos])
                for c_i in range(len(self.fields))
                if bool(valid_masks[c_i][pos])
            ]
            if parts:
                out.append((pos, idx, " ".join(parts)))
        return out

    def block(self, df_left: pd.DataFrame, df_right: pd.DataFrame | None = None) -> CandidateIndex:
        right = df_right if df_right is not None else df_left
        is_self_join = df_right is None
        left_rows = self._valid_texts(df_left)
        right_rows = left_rows if is_self_join else self._valid_texts(right)
        if not left_rows or not right_rows:
            return CandidateIndex([], df_left.index, right.index)

        lsh = DSL(threshold=self.threshold, num_perm=self.num_perm)
        left_idx_by_pos: dict[int, Any] = {}
        # Index left records using integer position string to support any index type
        for i, idx, text in left_rows:
            left_idx_by_pos[i] = idx
            mh = self._minhash(text)
            lsh.insert(str(i), mh)
        # Query right records
        pairs: list[tuple[Any, Any]] = []
        for j, ridx, text in right_rows:
            mh = self._minhash(text)
            for hit in lsh.query(mh):
                i = int(hit)
                if is_self_join and i >= j:
                    # Avoid duplicate pairs in self-join
                    continue
                pairs.append((left_idx_by_pos[i], ridx))
        return CandidateIndex(pairs, df_left.index, right.index)
