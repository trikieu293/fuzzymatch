"""P0 metamorphic and differential property-based invariants for fuzzymatch core."""

from __future__ import annotations

import datetime
import math
import uuid
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fuzzymatch as fm
from fuzzymatch.backends.duckdb_backend import DuckDBBackend
from fuzzymatch.blocking import ExactBlock, SortedNeighborhood
from fuzzymatch.classification.fs_classifier import FSClassifier
from fuzzymatch.cli import load_tabular_file, write_output_file
from fuzzymatch.scoring.date import DateWindowScorer
from fuzzymatch.scoring.numeric import NumericProximityScorer


class TestMatcherJoinIndexInvariance:
    """Matcher.join must map index labels accurately and select best match per left row."""

    @settings(max_examples=30, deadline=None)
    @given(
        idx_mode=st.sampled_from(["shuffled_int", "sliced_int", "string_uuid"]),
        reverse_right=st.booleans(),
    )
    def test_join_invariant_under_index_relabeling_and_permutation(
        self, idx_mode: str, reverse_right: bool
    ) -> None:
        left_rows = [
            {"grp": "G", "name": "Alpha Systems", "l_code": "L1"},
            {"grp": "G", "name": "Beta Logistics", "l_code": "L2"},
        ]
        right_rows = [
            {"grp": "G", "name": "Alpha Systems", "r_code": "R_ALPHA"},
            {"grp": "G", "name": "Alpha Sy", "r_code": "R_ALPHA_WEAK"},
            {"grp": "G", "name": "Beta Logistics", "r_code": "R_BETA"},
        ]
        if reverse_right:
            right_rows = list(reversed(right_rows))

        if idx_mode == "shuffled_int":
            l_idx = pd.Index([1, 0])
            r_idx = pd.Index([2, 0, 1])
        elif idx_mode == "sliced_int":
            l_idx = pd.Index([10, 25])
            r_idx = pd.Index([100, 200, 300])
        else:
            l_idx = pd.Index([f"L-{uuid.uuid5(uuid.NAMESPACE_DNS, str(i))}" for i in range(2)])
            r_idx = pd.Index([f"R-{uuid.uuid5(uuid.NAMESPACE_DNS, str(i))}" for i in range(3)])

        df_l = pd.DataFrame(left_rows, index=l_idx)
        df_r = pd.DataFrame(right_rows, index=r_idx)
        # Supervised labels aligned to exact-block candidate order so scores separate cleanly
        cand_pairs = ExactBlock(["grp"]).block(df_l, df_r).pairs
        lbl_by_l = dict(zip(df_l.index, df_l["l_code"], strict=True))
        lbl_by_r = dict(zip(df_r.index, df_r["r_code"], strict=True))
        labels = pd.Series(
            [
                1 if (lbl_by_l[li], lbl_by_r[ri]) in {("L1", "R_ALPHA"), ("L2", "R_BETA")} else 0
                for li, ri in cand_pairs
            ]
        )

        matcher = fm.Matcher(
            link_type="fuzzy_join",
            blocking=ExactBlock(["grp"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
            scoring_method="ratio",
        )
        merged = matcher.join(df_l, df_r, on="name", threshold=0.2, labels=labels)
        mapping = dict(zip(merged["l_code"], merged["r_code"], strict=True))
        # Each left row maps to its single best-matching right row (not M:N)
        assert len(merged) == merged["l_code"].nunique()
        assert mapping.get("L1") == "R_ALPHA"
        assert mapping.get("L2") == "R_BETA"


class TestDuckDBDifferentialParity:
    """Differential isomorphism between DuckDBBackend and Pandas blockers."""

    @staticmethod
    def _norm(pairs: list[tuple[object, object]]) -> set[tuple[str, str]]:
        return {(str(a), str(b)) for a, b in pairs}

    @pytest.mark.parametrize(
        "col_name",
        [
            "vendor name",
            "order",
            "group",
            'tax "id"',
            "key; DROP TABLE x; --",
        ],
    )
    def test_sql_identifier_quoting_and_injection_resistance(self, col_name: str) -> None:
        left = pd.DataFrame({col_name: ["acme", "beta", "  ", "gamma"]})
        right = pd.DataFrame({col_name: ["acme", "delta", "\t", "gamma"]})

        expected = self._norm(ExactBlock([col_name]).block(left, right).pairs)
        with DuckDBBackend() as db:
            got = self._norm(db.block_exact(left, right, [col_name]))
            got_count = db.count_block_exact(left, right, [col_name])
            sn_expected = self._norm(
                SortedNeighborhood([col_name], window=2).block(left, right).pairs
            )
            sn_got = self._norm(db.block_sorted_neighborhood(left, right, [col_name], window=2))
            sn_count = db.count_sorted_neighborhood(left, right, [col_name], window=2)

        assert got == expected
        assert got_count == len(expected)
        assert sn_got == sn_expected
        assert sn_count == len(sn_expected)

    @settings(max_examples=40, deadline=None)
    @given(
        keys_l=st.lists(
            st.sampled_from(["a", "b", "", " ", "\t", "\n", " nan\n", "None", None, "c"]),
            min_size=1,
            max_size=12,
        ),
        keys_r=st.lists(
            st.sampled_from(["a", "b", "", " ", "\t", "\n", " nan\n", "None", None, "c"]),
            min_size=1,
            max_size=12,
        ),
    )
    def test_whitespace_and_missing_marker_parity_hypothesis(
        self, keys_l: list[str | None], keys_r: list[str | None]
    ) -> None:
        left = pd.DataFrame({"k": keys_l}, index=[f"L{i}" for i in range(len(keys_l))])
        right = pd.DataFrame({"k": keys_r}, index=[f"R{i}" for i in range(len(keys_r))])

        expected = self._norm(ExactBlock(["k"]).block(left, right).pairs)
        with DuckDBBackend() as db:
            got = self._norm(db.block_exact(left, right, ["k"]))
        assert got == expected

    def test_numeric_int_float_parity(self) -> None:
        left = pd.DataFrame({"k": pd.Series([1, 2, 3], dtype="int64")})
        right = pd.DataFrame({"k": pd.Series([1.0, 2.5, 3.0], dtype="float64")})

        expected = self._norm(ExactBlock(["k"]).block(left, right).pairs)
        with DuckDBBackend() as db:
            got = self._norm(db.block_exact(left, right, ["k"]))
            got_n = db.count_block_exact(left, right, ["k"])
        assert got == expected == {("0", "0"), ("2", "2")}
        assert got_n == 2


class TestDateAndFSClassifierInvariants:
    """Default DateWindowScorer strict monotonicity and supervised FS disagreement weights."""

    @settings(max_examples=80)
    @given(
        base_days=st.integers(min_value=0, max_value=2000),
        d1=st.integers(min_value=0, max_value=20),
        d2=st.integers(min_value=1, max_value=20),
        delta=st.integers(min_value=25, max_value=60),
    )
    def test_date_scorer_default_strict_monotonicity(
        self, base_days: int, d1: int, d2: int, delta: int
    ) -> None:
        base = datetime.date(2020, 1, 1) + datetime.timedelta(days=base_days)
        t1 = base + datetime.timedelta(days=d1)
        t2 = base + datetime.timedelta(days=d1 + d2)
        if d1 + d2 > delta:
            return
        scorer = DateWindowScorer(delta_days=float(delta))
        s1 = scorer.score(base, t1)
        s2 = scorer.score(base, t2)
        assert s1 > s2
        assert 0.0 <= s2 <= s1 <= 1.0

    def test_date_scorer_rejects_cross_quarter_iso_swap_by_default(self) -> None:
        scorer = DateWindowScorer(delta_days=10.0)
        assert scorer.score("2026-01-05", "2026-05-01") == 0.0
        assert scorer.score("2026-01-05", "2026-01-07") == pytest.approx(0.8)

    def test_numeric_and_date_reject_non_finite_tolerances(self) -> None:
        with pytest.raises(ValueError, match="epsilon"):
            NumericProximityScorer(float("nan"))
        with pytest.raises(ValueError, match="epsilon"):
            NumericProximityScorer(float("inf"))
        with pytest.raises(ValueError, match="delta_days"):
            DateWindowScorer(float("nan"))
        with pytest.raises(ValueError, match="delta_days"):
            DateWindowScorer(float("inf"))

    def test_supervised_fs_disagreement_pushes_below_prior(self) -> None:
        features = pd.DataFrame({"a": [1.0, 0.0, 1.0, 0.0], "b": [1.0, 0.0, 1.0, 0.0]})
        labels = pd.Series([1, 0, 1, 0])
        clf = FSClassifier().fit(features, labels)
        p_zero = float(clf.predict_proba(pd.DataFrame({"a": [0.0], "b": [0.0]})).iloc[0])
        p_one = float(clf.predict_proba(pd.DataFrame({"a": [1.0], "b": [1.0]})).iloc[0])
        assert p_zero < clf.lambda_
        assert p_one > clf.lambda_
        assert math.isfinite(p_zero) and math.isfinite(p_one)

    def test_supervised_fs_save_load_preserves_disagree_weights(self, tmp_path: Path) -> None:
        features = pd.DataFrame({"a": [1.0, 0.0, 1.0, 0.0], "b": [1.0, 0.0, 1.0, 0.0]})
        labels = pd.Series([1, 0, 1, 0])
        clf = FSClassifier().fit(features, labels)
        model_file = tmp_path / "fs.json"
        clf.save(model_file)
        loaded = FSClassifier.load(model_file)
        probe = pd.DataFrame({"a": [0.0, 1.0], "b": [0.0, 1.0]})
        pd.testing.assert_series_equal(clf.predict_proba(probe), loaded.predict_proba(probe))


class TestCoreCLISecurity:
    """Reject .xlsm, enforce ZIP size validation, and neutralize Excel/CSV formula injection."""

    def test_rejects_xlsm(self, tmp_path: Path) -> None:
        f = tmp_path / "macro.xlsm"
        f.write_bytes(b"PK\x03\x04dummy")
        with pytest.raises(ValueError, match="xlsm"):
            load_tabular_file(str(f))

    def test_rejects_corrupt_xlsx_zip(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.xlsx"
        f.write_bytes(b"not a zip")
        with pytest.raises(ValueError, match=r"Invalid \.xlsx archive"):
            load_tabular_file(str(f))

    def test_rejects_oversized_xlsx_zip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        f = tmp_path / "big.xlsx"
        with zipfile.ZipFile(f, "w") as zf:
            zf.writestr("xl/worksheets/sheet1.xml", "x" * 2048)
        monkeypatch.setattr("fuzzymatch.cli._MAX_XLSX_UNCOMPRESSED_BYTES", 100)
        with pytest.raises(ValueError, match="exceeds limit"):
            load_tabular_file(str(f))

    def test_write_output_file_neutralizes_formulas_in_xlsx_and_csv(self, tmp_path: Path) -> None:
        class _Res:
            def to_dataframe(self) -> pd.DataFrame:
                return pd.DataFrame(
                    {
                        "=HEADER()": ["=SUM(1,1)", "\t=CMD|calc", " =1+1", "safe"],
                        "amt": [10.0, 20.0, 30.0, 40.0],
                    }
                )

        out_xlsx = tmp_path / "safe.xlsx"
        write_output_file(_Res(), str(out_xlsx))  # type: ignore[arg-type]
        wb = openpyxl.load_workbook(out_xlsx, data_only=False)
        ws = wb.active
        assert ws is not None
        for row in ws.iter_rows():
            for cell in row:
                assert cell.data_type != "f", f"Unexpected formula cell at {cell.coordinate}"

        out_csv = tmp_path / "safe.csv"
        write_output_file(_Res(), str(out_csv))  # type: ignore[arg-type]
        df_csv = pd.read_csv(out_csv)
        assert df_csv.columns[0].startswith("'=")
        assert str(df_csv.iloc[0, 0]).startswith("'=")
        assert str(df_csv.iloc[1, 0]).startswith("'\t=")
        assert str(df_csv.iloc[2, 0]).startswith("' =")
