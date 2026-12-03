#!/usr/bin/env python3
"""Unit tests for lib/concordance.py (external-validation metrics)."""

import pytest
from lib import concordance as C


def test_confusion_and_basic_metrics():
    # 3 R + 3 S; predictor gets one FN and one FP.
    yt = [1, 1, 1, 0, 0, 0]
    yp = [1, 1, 0, 0, 0, 1]
    cm = C.confusion(yt, yp)
    assert cm == {"TP": 2, "FP": 1, "TN": 2, "FN": 1, "n": 6}
    assert C.sensitivity(cm) == pytest.approx(2 / 3)
    assert C.specificity(cm) == pytest.approx(2 / 3)
    assert C.balanced_accuracy(cm) == pytest.approx(2 / 3)
    fe = C.fda_errors(cm)
    assert fe["major_error_rate"] == pytest.approx(1 / 3)
    assert fe["very_major_error_rate"] == pytest.approx(1 / 3)
    assert C.cohen_kappa(yt, yp) == pytest.approx(1 / 3)


def test_perfect_agreement():
    yt = [1, 0, 1, 0, 1]
    cm = C.confusion(yt, yt)
    assert C.sensitivity(cm) == 1.0 and C.specificity(cm) == 1.0
    assert C.cohen_kappa(yt, yt) == 1.0
    fe = C.fda_errors(cm)
    assert fe["major_error_rate"] == 0.0 and fe["very_major_error_rate"] == 0.0
    assert fe["me_within_fda_band"] and fe["vme_within_fda_band"]


def test_none_values_dropped():
    # positions with a missing call on either side are ignored
    yt = [1, 1, None, 0, 0]
    yp = [1, None, 1, 0, 1]
    cm = C.confusion(yt, yp)   # only indices 0,3,4 survive -> TP1, TN1, FP1
    assert cm["n"] == 3
    assert cm == {"TP": 1, "FP": 1, "TN": 1, "FN": 0, "n": 3}


def test_fda_bands_pass_and_fail():
    # 200 R (2 missed -> VME 1%), 200 S (10 false-R -> ME 5%)
    yt = [1] * 200 + [0] * 200
    yp = [1] * 198 + [0] * 2 + [0] * 190 + [1] * 10
    fe = C.fda_errors(C.confusion(yt, yp))
    assert fe["very_major_error_rate"] == pytest.approx(0.01)
    assert fe["vme_within_fda_band"] is True          # 1% <= 7.5%
    assert fe["major_error_rate"] == pytest.approx(0.05)
    assert fe["me_within_fda_band"] is False           # 5% > 3%


def test_mcnemar_exact_small():
    # A calls 3 resistant that B calls susceptible; no reverse discordance.
    ya = [1, 1, 1, 0, 0]
    yb = [0, 0, 0, 0, 0]
    r = C.mcnemar(ya, yb)
    assert r["b"] == 3 and r["c"] == 0
    assert r["statistic"] is None                      # exact branch (b+c<25)
    assert r["p_value"] == pytest.approx(0.25)         # 2 * P(X<=0 | n=3)


def test_mcnemar_no_discordance():
    r = C.mcnemar([1, 0, 1], [1, 0, 1])
    assert r["b"] == 0 and r["c"] == 0 and r["p_value"] == 1.0


def test_score_pair_bundle():
    yt = [1, 1, 0, 0]
    yp = [1, 0, 0, 0]
    s = C.score_pair(yt, yp)
    assert set(s) >= {"sensitivity", "specificity", "balanced_accuracy",
                      "cohen_kappa", "major_error_rate", "very_major_error_rate", "n"}
    assert s["n"] == 4 and s["sensitivity"] == pytest.approx(0.5)


def test_sign_test_drops_ties():
    # The panel's real shape against AMRFinderPlus: 35 wins, 20 losses, 1 tie.
    # The tie leaves the test (n = 55); counting it against the model would give 0.081.
    s = C.sign_test([0.1] * 35 + [-0.1] * 20 + [0.0])
    assert (s["n_pairs"], s["n_positive"], s["n_negative"], s["n_tied"]) == (56, 35, 20, 1)
    assert s["p_value"] == pytest.approx(0.0581, abs=1e-4)


def test_sign_test_without_a_signed_pair():
    assert C.sign_test([0.0, 0.0])["p_value"] is None
    assert C.sign_test([])["p_value"] is None


def test_sign_test_does_not_favour_a_direction():
    a = C.sign_test([0.2] * 9 + [-0.2] * 3)
    b = C.sign_test([-0.2] * 9 + [0.2] * 3)
    assert a["p_value"] == pytest.approx(b["p_value"])


def test_clustering_widens_the_interval():
    """Twenty pairs from one organism and two from another: resampling the pairs
    calls the difference positive, resampling the organisms cannot."""
    d = [0.1] * 20 + [-0.1] * 2
    cl = ["a"] * 20 + ["b"] * 2
    flat = C.paired_difference(d, None, n_boot=500)
    grouped = C.paired_difference(d, cl, n_boot=500)
    assert flat["ci_low"] > 0
    assert grouped["ci_low"] <= 0 <= grouped["ci_high"]
    assert grouped["n_clusters"] == 2 and grouped["n"] == 22


def test_paired_difference_is_seeded():
    d, cl = [0.3, -0.1, 0.2, 0.05], ["a", "a", "b", "b"]
    assert C.paired_difference(d, cl, seed=4) == C.paired_difference(d, cl, seed=4)
    assert C.paired_difference(d, cl)["median"] == pytest.approx(0.125)


def test_paired_difference_without_pairs():
    out = C.paired_difference([])
    assert out["median"] is None and out["ci_low"] is None and out["n"] == 0


def test_tie_rules_bracket_the_dropped_tie_p_value():
    """One tie among the pairs: counting it for one side moves the p-value either
    way, and 3.5 quotes all three, so the keys must not collapse."""
    s = C.sign_test([0.1] * 35 + [-0.1] * 20 + [0.0])
    assert (s["n_positive"], s["n_negative"], s["n_tied"]) == (35, 20, 1)
    assert s["p_tie_to_ours"] < s["p_value"] < s["p_tie_to_theirs"]


def test_tie_rules_agree_without_a_tie():
    s = C.sign_test([0.1] * 4 + [-0.1] * 2)
    assert s["n_tied"] == 0
    assert s["p_value"] == s["p_tie_to_ours"] == s["p_tie_to_theirs"]
