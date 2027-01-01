"""Exact blocking on field equality."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

from .base import CandidateIndex

_MISSING_BLOCKING_KEYS = {"", "nan", "none"}


def _is_valid_blocking_key(series: pd.Series) -> pd.Series:
    return series.notna() & ~series.astype(str).str.strip().str.lower().isin(_MISSING_BLOCKING_KEYS)


def _canonical_join_key(values: tuple[Any, ...], numeric_cols: tuple[bool, ...]) -> tuple[Any, ...]:
    """Normalize key tuples so mixed int/float numeric values hash identically."""
    out: list[Any] = []
    for val, is_num in zip(values, numeric_cols, strict=True):
        if is_num:
            out.append(float(val))
        else:
            out.append(val)
    return tuple(out)


class ExactBlock:
    """Block on exact equality of one or more fields (hash equi-join)."""

    def __init__(self, fields: list[str], *, max_block_size: int | None = None):
        if not fields:
            raise ValueError("ExactBlock requires at least one field")
        if max_block_size is not None and max_block_size < 1:
            raise ValueError(f"max_block_size must be >= 1, got {max_block_size}")
        self.fields = fields
        self.max_block_size = max_block_size

    def _valid_frames(
        self, df_left: pd.DataFrame, df_right: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
        is_self = df_right is None
        right = df_right if df_right is not None else df_left
        left_reset = df_left.assign(_orig_idx_l=list(df_left.index))
        left_mask = pd.Series(True, index=left_reset.index)
        for f in self.fields:
            left_mask &= _is_valid_blocking_key(left_reset[f])
        left_filtered = left_reset[left_mask]

        if is_self:
            right_filtered = left_filtered.rename(columns={"_orig_idx_l": "_orig_idx_r"})
        else:
            right_reset = right.assign(_orig_idx_r=list(right.index))
            right_mask = pd.Series(True, index=right_reset.index)
            for f in self.fields:
                right_mask &= _is_valid_blocking_key(right_reset[f])
            right_filtered = right_reset[right_mask]
        return right, left_filtered, right_filtered, is_self

    def _numeric_key_flags(self, left: pd.DataFrame, right: pd.DataFrame) -> tuple[bool, ...]:
        flags: list[bool] = []
        for f in self.fields:
            l_dt = left[f].dtype
            r_dt = right[f].dtype
            is_num = (
                pd.api.types.is_numeric_dtype(l_dt)
                and not pd.api.types.is_bool_dtype(l_dt)
                and pd.api.types.is_numeric_dtype(r_dt)
                and not pd.api.types.is_bool_dtype(r_dt)
            )
            flags.append(bool(is_num))
        return tuple(flags)

    def _block_bounded(
        self,
        df_left: pd.DataFrame,
        df_right: pd.DataFrame | None = None,
        budget_cap: int | None = None,
        exclude_pairs: set[tuple[Any, Any]] | None = None,
    ) -> CandidateIndex:
        """Emit exact-block pairs with pre-merge block-size and budget guards."""
        right, left_filtered, right_filtered, is_self = self._valid_frames(df_left, df_right)
        if (
            left_filtered.empty
            or right_filtered.empty
            or (budget_cap is not None and budget_cap <= 0)
        ):
            return CandidateIndex([], df_left.index, right.index)

        numeric_cols = self._numeric_key_flags(left_filtered, right_filtered)
        left_groups: dict[tuple[Any, ...], list[Any]] = defaultdict(list)
        for row_vals, idx in zip(
            zip(*(left_filtered[f].tolist() for f in self.fields), strict=True),
            left_filtered["_orig_idx_l"].tolist(),
            strict=True,
        ):
            left_groups[_canonical_join_key(row_vals, numeric_cols)].append(idx)

        if is_self:
            right_groups = left_groups
        else:
            right_groups = defaultdict(list)
            for row_vals, idx in zip(
                zip(*(right_filtered[f].tolist() for f in self.fields), strict=True),
                right_filtered["_orig_idx_r"].tolist(),
                strict=True,
            ):
                right_groups[_canonical_join_key(row_vals, numeric_cols)].append(idx)

        pairs: list[tuple[Any, Any]] = []
        max_bs = self.max_block_size
        for key, l_idxs in left_groups.items():
            r_idxs = right_groups.get(key)
            if not r_idxs:
                continue
            if max_bs is not None:
                block_pairs = (
                    len(l_idxs) * (len(l_idxs) - 1) if is_self else len(l_idxs) * len(r_idxs)
                )
                if block_pairs > max_bs:
                    continue
            for li in l_idxs:
                for ri in r_idxs:
                    if is_self and li == ri:
                        continue
                    pair = (li, ri)
                    if exclude_pairs is not None and pair in exclude_pairs:
                        continue
                    pairs.append(pair)
                    if budget_cap is not None and len(pairs) >= budget_cap:
                        return CandidateIndex(pairs, df_left.index, right.index)
        return CandidateIndex(pairs, df_left.index, right.index)

    def block(self, df_left: pd.DataFrame, df_right: pd.DataFrame | None = None) -> CandidateIndex:
        if self.max_block_size is not None:
            return self._block_bounded(df_left, df_right)
        right, left_filtered, right_filtered, is_self = self._valid_frames(df_left, df_right)
        numeric_cols = self._numeric_key_flags(left_filtered, right_filtered)
        casts: dict[str, Any] = {
            f: "float64"
            for f, is_num in zip(self.fields, numeric_cols, strict=True)
            if is_num and left_filtered[f].dtype != right_filtered[f].dtype
        }
        if casts:
            left_filtered = left_filtered.astype(casts)
            right_filtered = right_filtered.astype(casts)
        merged = left_filtered.merge(
            right_filtered,
            on=self.fields,
            suffixes=("_l", "_r"),
            how="inner",
        )
        pairs = list(zip(merged["_orig_idx_l"], merged["_orig_idx_r"], strict=True))
        if is_self:
            pairs = [
                (left_idx, right_idx) for left_idx, right_idx in pairs if left_idx != right_idx
            ]
        return CandidateIndex(pairs, df_left.index, right.index)
