"""Adversarial & invariant tests verifying P1 architectural and mathematical fixes."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from fuzzymatch import (
    DEFAULT_LEGAL_SUFFIXES,
    AutoMatcher,
    BaseBlocker,
    BaseClusterer,
    BaseScorer,
    Blocker,
    BlockingBackend,
    ConnectedComponents,
    DuckDBBackend,
    ExactBlock,
    FSClassifier,
    IntersectBlock,
    Matcher,
    MinHashLSH,
    MultiPassBlock,
    PandasBackend,
    PluggableResolver,
    StarClusterer,
    UnionBlock,
    cluster_metrics,
    replace_words,
)
from fuzzymatch.classification.term_frequency import baseline_collision_freq, tf_bonus
from fuzzymatch.scoring.rapidfuzz_wrapper import SUPPORTED_METHODS


class TestPublicSeamAndImmutability:
    def test_top_level_exports_and_protocol_unification(self) -> None:
        assert BaseBlocker is Blocker
        assert isinstance(ExactBlock(["k"]), BaseBlocker)
        assert isinstance(MultiPassBlock([ExactBlock(["k"])]), BaseBlocker)
        assert isinstance(ConnectedComponents(), BaseClusterer)
        assert isinstance(StarClusterer(), BaseClusterer)
        assert isinstance(PluggableResolver(lambda p, w: []), BaseClusterer)
        assert isinstance(PandasBackend(), BlockingBackend)
        assert isinstance(DuckDBBackend(), BlockingBackend)
        assert BaseScorer is not None
        assert len(DEFAULT_LEGAL_SUFFIXES) > 0

    def test_matcher_accepts_star_clusterer_and_multi_pass(self) -> None:
        df = pd.DataFrame({"k": ["a", "a", "b"], "name": ["Acme", "Acme", "Beta"]})
        m = Matcher(
            link_type="dedupe",
            blocking=MultiPassBlock([ExactBlock(["k"])], budget_cap=100),
            classifier=FSClassifier(),
            clusterer=StarClusterer(cutoff=0.5, verify_clique=True),
            scoring_fields=["name"],
        )
        m.fit(df)
        clusters = m.clusters(threshold="match")
        assert isinstance(clusters, list)

    def test_supported_methods_is_immutable_tuple(self) -> None:
        assert isinstance(SUPPORTED_METHODS, tuple)


class TestAutoMatcherAndClusterMetrics:
    def test_automatcher_case_invariant_scoring(self) -> None:
        df_l_lower = pd.DataFrame({"id": ["L1"], "name": ["acme logistics corp"]})
        df_r_lower = pd.DataFrame({"id": ["R1"], "name": ["acme logistics inc"]})
        df_l_upper = pd.DataFrame({"id": ["L1"], "name": ["ACME LOGISTICS CORP"]})
        df_r_upper = pd.DataFrame({"id": ["R1"], "name": ["acme logistics inc"]})

        am = AutoMatcher(threshold=0.7)
        res_lower = am.fit_predict(df_l_lower, df_r_lower)
        res_upper = am.fit_predict(df_l_upper, df_r_upper)

        assert len(res_lower.matches) == 1
        assert len(res_upper.matches) == 1
        assert res_upper.matches["score"].iloc[0] == pytest.approx(
            res_lower.matches["score"].iloc[0]
        )

    def test_automatcher_verify_clique_opt_out_allows_m_to_1(self) -> None:
        df_l = pd.DataFrame(
            {
                "id": ["A", "C"],
                "name": ["Acme Logistics East", "Acme Logistics West"],
            }
        )
        df_r = pd.DataFrame({"id": ["B"], "name": ["Acme Logistics"]})

        res_strict = AutoMatcher(threshold=0.7, verify_clique=True).fit_predict(df_l, df_r)
        res_star = AutoMatcher(threshold=0.7, verify_clique=False).fit_predict(df_l, df_r)

        assert len(res_strict.matches) == 1
        assert len(res_star.matches) == 2

    def test_cluster_metrics_singleton_omission_invariant(self) -> None:
        m = cluster_metrics(
            clusters_true=[{1, 2}, {3}, {4}, {5}],
            clusters_pred=[{1, 2}],
        )
        assert m["b_cubed_f1"] == pytest.approx(1.0)
        assert m["ari"] == pytest.approx(1.0)
        assert m["v_measure"] == pytest.approx(1.0)


class TestMatcherBatchCombinatorsAndSignedTF:
    def test_combinators_output_sorted_deterministically(self) -> None:
        df_l = pd.DataFrame({"a": [1, 2, 1], "b": ["x", "x", "y"]}, index=[30, 10, 20])
        df_r = pd.DataFrame({"a": [1, 2, 1], "b": ["x", "x", "y"]}, index=[300, 100, 200])
        u = UnionBlock(ExactBlock(["a"]), ExactBlock(["b"])).block(df_l, df_r).pairs
        inter = IntersectBlock(ExactBlock(["a"]), ExactBlock(["b"])).block(df_l, df_r).pairs
        assert u == sorted(u)
        assert inter == sorted(inter)

    def test_signed_tf_adjustment_signs_and_neutrality(self) -> None:
        # Uniform corpus: every value equals baseline collision probability u_bar
        uniform_freqs = {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}
        u_uni = baseline_collision_freq(uniform_freqs)
        assert u_uni == pytest.approx(0.25)
        assert tf_bonus(0.25, baseline_freq=u_uni) == pytest.approx(0.0)

        # Skewed corpus: common value discounted (< 0), rare value boosted (> 0)
        skewed_freqs = {"common": 0.9, "rare": 0.1}
        u_skew = baseline_collision_freq(skewed_freqs)
        assert tf_bonus(0.9, baseline_freq=u_skew) < 0.0
        assert tf_bonus(0.1, baseline_freq=u_skew) > 0.0

        # Backward-compatible legacy mode remains non-negative
        assert tf_bonus(0.9) >= 0.0

    def test_matcher_signed_tf_reduces_common_collision_posterior(self) -> None:
        src = pd.DataFrame(
            {
                "grp": ["g1", "g2"],
                "name": ["zzq services", "rent expense"],
            }
        )
        tgt = pd.DataFrame(
            {
                "grp": ["g1"] + [f"g{i}" for i in range(2, 14)],
                "name": ["zzq services"] + ["rent expense"] * 12,
            }
        )
        base = Matcher(
            link_type="link",
            blocking=ExactBlock(["grp"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
            term_frequency=False,
        )
        base.fit(src, tgt)
        adj = Matcher(
            link_type="link",
            blocking=ExactBlock(["grp"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
            term_frequency=True,
        )
        adj.fit(src, tgt)
        bp = base.decision_probabilities()
        ap = adj.decision_probabilities()
        assert ap[0] > bp[0]
        assert ap[1] < bp[1]

    def test_match_right_batch_parity_with_fit_and_duckdb(self) -> None:
        df_l = pd.DataFrame(
            {"k": ["a", "b", "c"], "name": ["alpha corp", "beta inc", None]},
            index=[0, 1, 2],
        )
        df_r = pd.DataFrame(
            {"k": ["a", "b", "c"], "name": ["alpha corp", "gamma ltd", "delta"]},
            index=[10, 11, 12],
        )
        for backend in ("pandas", "duckdb"):
            m = Matcher(
                link_type="link",
                blocking=ExactBlock(["k"]),
                classifier=FSClassifier(),
                scoring_fields=["name"],
                term_frequency=True,
                blocking_backend=backend,
            )
            m.fit(df_l, df_r)
            fit_decisions = {(d.left_id, d.right_id): d.score for d in m.decisions()}
            batch_decisions = {(d.left_id, d.right_id): d.score for d in m.match_right_batch(df_r)}
            assert batch_decisions.keys() == fit_decisions.keys()
            for pair, score in fit_decisions.items():
                assert batch_decisions[pair] == pytest.approx(score)

        # Empty batch returns []
        empty_r = pd.DataFrame({"k": pd.Series(dtype=str), "name": pd.Series(dtype=str)})
        assert m.match_right_batch(empty_r) == []


class TestReplaceWordsSinglePass:
    def test_single_pass_prevents_chaining_and_accepts_mapping_proxy(self) -> None:
        mapping = MappingProxyType({"a": "b", "b": "c", "capital account": "equity"})
        step = replace_words(mapping)
        out = step(pd.Series(["a", "b", "A and B", "capital account"])).tolist()
        assert out == ["b", "c", "b and c", "equity"]


class TestBackendParityAndBudgetPushdown:
    def test_pandas_and_duckdb_backend_exact_and_sn_parity(self) -> None:
        left = pd.DataFrame(
            {"k": [1, 2, np.nan, "nan", 1], "name": ["alpha", "beta", "gamma", "delta", "alpha2"]},
            index=[10, 20, 30, 40, 50],
        )
        right = pd.DataFrame(
            {"k": [1.0, 2.0, "", "None", 3.0], "name": ["alpha", "beta", "eps", "zeta", "eta"]},
            index=[100, 200, 300, 400, 500],
        )
        pb = PandasBackend()
        with DuckDBBackend() as db:
            # Cast string/float mixed keys to str for exact SQL parity on mixed object col
            left_s = left.assign(k=left["k"].astype(object))
            right_s = right.assign(k=right["k"].astype(object))
            assert pb.count_block_exact(left_s, right_s, ["name"]) == db.count_block_exact(
                left_s, right_s, ["name"]
            )
            assert sorted(pb.block_exact(left_s, right_s, ["name"])) == sorted(
                db.block_exact(left_s, right_s, ["name"])
            )
            assert pb.count_sorted_neighborhood(
                left_s, right_s, ["name"], window=2
            ) == db.count_sorted_neighborhood(left_s, right_s, ["name"], window=2)
            assert sorted(
                pb.block_sorted_neighborhood(left_s, right_s, ["name"], window=2)
            ) == sorted(db.block_sorted_neighborhood(left_s, right_s, ["name"], window=2))

            # Clean numeric int64 vs float64 parity
            l_num = pd.DataFrame({"k": [1, 2, 1]})
            r_num = pd.DataFrame({"k": [1.0, 3.0, 2.0]})
            assert pb.count_block_exact(l_num, r_num, ["k"]) == db.count_block_exact(
                l_num, r_num, ["k"]
            )
            assert sorted(pb.block_exact(l_num, r_num, ["k"])) == sorted(
                db.block_exact(l_num, r_num, ["k"])
            )

    def test_exact_block_max_block_size_and_multipass_pushdown(self) -> None:
        df = pd.DataFrame({"k": ["CONST"] * 2000})
        mp = MultiPassBlock([ExactBlock(["k"])], budget_cap=50)
        ci = mp.block(df)
        assert len(ci.pairs) == 50

        # max_block_size skips oversized blocks before merge
        df_mix = pd.DataFrame({"k": ["BIG"] * 10 + ["SMALL", "SMALL"]})
        ci_small = ExactBlock(["k"], max_block_size=4).block(df_mix)
        assert len(ci_small.pairs) == 2

        with pytest.raises(ValueError, match="max_block_size"):
            ExactBlock(["k"], max_block_size=0)

    def test_minhash_lsh_skips_all_missing_keys_and_validates_params(self) -> None:
        df = pd.DataFrame({"name": [None, np.nan, "", "   ", "nan", "None"]})
        ci = MinHashLSH(["name"], threshold=0.5).block(df)
        assert ci.pairs == []

        with pytest.raises(ValueError, match="num_perm"):
            MinHashLSH(["name"], num_perm=0)
        with pytest.raises(ValueError, match="shingle_size"):
            MinHashLSH(["name"], shingle_size=0)
