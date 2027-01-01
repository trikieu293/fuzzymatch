"""Adversarial & invariant tests verifying P2 hardening and full backend coverage."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from fuzzymatch import (
    DuckDBBackend,
    ExactBlock,
    MatchResults,
    MinHashLSH,
    PandasBackend,
    SortedNeighborhood,
    drift_report,
)


def _make_results(df: pd.DataFrame) -> MatchResults:
    return MatchResults(
        matches=df,
        clusters=[],
        decisions=[],
        summary_stats={"candidate_pairs": len(df)},
        left_df=df,
        right_df=df,
    )


class TestMatchResultsExportHardening:
    def test_to_csv_sanitizes_formula_cells_and_headers_by_default(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "=hdr": ["=SUM(1,2)", "+cmd|' /C calc'!A0", "  =1+1", "safe\r\ntext", 42],
                "note": ["@evil", "-1+1", "\tlead", "\rlead", "ok"],
            }
        )
        res = _make_results(df)
        csv_path = tmp_path / "out.csv"
        res.to_csv(csv_path)
        raw = csv_path.read_text(encoding="utf-8")
        assert "'=hdr" in raw
        assert "'=SUM(1,2)" in raw
        assert "'+cmd|' /C calc'!A0" in raw
        assert "'  =1+1" in raw
        assert "'@evil" in raw
        assert "'-1+1" in raw
        assert "'\tlead" in raw
        assert "'\rlead" in raw or "'\n" in raw

        raw_path = tmp_path / "raw.csv"
        res.to_csv(raw_path, sanitize_formulas=False)
        assert "=SUM(1,2)" in raw_path.read_text(encoding="utf-8")
        assert "'=SUM(1,2)" not in raw_path.read_text(encoding="utf-8")

    def test_to_excel_sanitizes_forces_string_type_and_rejects_xlsm(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"=col": ["=1+1", "  @foo", "plain"]})
        res = _make_results(df)

        with pytest.raises(ValueError, match=r"\.xlsm"):
            res.to_excel(tmp_path / "bad.xlsm")

        xlsx_path = tmp_path / "safe.xlsx"
        res.to_excel(xlsx_path, sheet_name="Matches")
        wb = openpyxl.load_workbook(xlsx_path, data_only=False)
        ws = wb["Matches"]
        assert ws["A1"].value == "'=col"
        assert ws["A1"].data_type == "s"
        assert ws["A2"].value == "'=1+1"
        assert ws["A2"].data_type == "s"
        assert ws["A3"].value == "'  @foo"
        assert ws["A3"].data_type == "s"
        assert ws["A4"].value == "plain"
        assert ws["A4"].data_type == "s"
        wb.close()

        raw_xlsx = tmp_path / "raw.xlsx"
        res.to_excel(raw_xlsx, sanitize_formulas=False)
        wb_raw = openpyxl.load_workbook(raw_xlsx, data_only=False)
        ws_raw = wb_raw["Sheet1"]
        assert ws_raw["A2"].value == "=1+1"
        assert ws_raw["A2"].data_type == "s"
        wb_raw.close()


class TestDriftReportValidation:
    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_samples(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            drift_report([0.1, bad_val, 0.9], [0.2, 0.5, 0.8], min_observations=1)
        with pytest.raises(ValueError, match="finite"):
            drift_report([0.1, 0.5, 0.9], [0.2, bad_val, 0.8], min_observations=1)

    @pytest.mark.parametrize("bad_thresh", [-0.1, np.nan, np.inf])
    def test_rejects_invalid_psi_warning(self, bad_thresh: float) -> None:
        with pytest.raises(ValueError, match="psi_warning"):
            drift_report([0.1, 0.5], [0.2, 0.6], psi_warning=bad_thresh, min_observations=1)

    def test_rejects_invalid_min_observations(self) -> None:
        with pytest.raises(ValueError, match="min_observations"):
            drift_report([0.1, 0.5], [0.2, 0.6], min_observations=0)


class TestExactBlockAndPandasBackendHardening:
    def test_exact_block_mixed_int_float_no_warning_and_duckdb_parity(self) -> None:
        left = pd.DataFrame({"k": pd.Series([1, 2, 3], dtype="int64", index=[10, 20, 30])})
        right = pd.DataFrame(
            {"k": pd.Series([1.0, 1.5, 2.0], dtype="float64", index=[100, 200, 300])}
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pandas_pairs = sorted(ExactBlock(["k"]).block(left, right).pairs)
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        with DuckDBBackend() as db:
            duck_pairs = sorted(db.block_exact(left, right, ["k"]))
        assert pandas_pairs == duck_pairs == [(10, 100), (20, 300)]

    def test_pandas_backend_validation_empty_and_dispatch(self) -> None:
        pb = PandasBackend()
        left = pd.DataFrame({"k": ["a", "b"], "name": ["alpha", "beta"]})
        right = pd.DataFrame({"k": ["a", "c"], "name": ["alpha", "gamma"]})
        empty = pd.DataFrame({"k": pd.Series(dtype=str), "name": pd.Series(dtype=str)})

        with pytest.raises(ValueError, match="window must be >= 1"):
            pb.block_sorted_neighborhood(left, right, ["name"], window=0)
        with pytest.raises(ValueError, match="window must be >= 1"):
            pb.count_sorted_neighborhood(left, right, ["name"], window=0)
        with pytest.raises(ValueError, match="at least one field"):
            pb.count_block_exact(left, right, [])

        assert pb.count_block_exact(empty, right, ["k"]) == 0
        assert pb.count_block_exact(left, empty, ["k"]) == 0
        assert pb.count_sorted_neighborhood(empty, empty, ["name"], window=2) == 0
        all_null = pd.DataFrame({"k": [None], "name": [None]})
        assert pb.count_sorted_neighborhood(all_null, all_null, ["name"], window=2) == 0

        # Dispatch coverage: ExactBlock, SortedNeighborhood, fallback blocker, create_candidate_index
        assert pb.block_for_blocker(left, right, ExactBlock(["k"])) == [(0, 0)]
        assert len(pb.block_for_blocker(left, right, SortedNeighborhood(["name"], window=2))) > 0
        fallback = MinHashLSH(["name"], threshold=0.5)
        assert (0, 0) in pb.block_for_blocker(left, right, fallback)
        mi = pb.create_candidate_index([(0, 0), (1, 1)])
        assert isinstance(mi, pd.MultiIndex)
        assert len(mi) == 2
