"""Tests for src/abkit.py.

Each function is checked two ways:
1. against an independent library implementation (statsmodels / scipy), and
2. against a hand-worked numerical example, with the arithmetic in comments.

Run from the project root:  python -m pytest -q tests/
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import abkit as ab  # noqa: E402

sm_power = pytest.importorskip("statsmodels.stats.power")
sm_prop = pytest.importorskip("statsmodels.stats.proportion")
sm_ws = pytest.importorskip("statsmodels.stats.weightstats")

Z975 = 1.959963984540054   # z_{0.975}
Z80 = 0.8416212335729143   # z_{0.80}


# ---------------------------------------------------------------- sample size
def test_sample_size_hand_example():
    # p1 = 0.016, relative MDE 10% -> p2 = 0.0176, delta = 0.0016, k = 1
    # p_bar = (0.016 + 0.0176)/2 = 0.0168
    # null term = 1.959964 * sqrt(0.0168*0.9832*2)              = 1.959964*0.181757 = 0.356237
    # alt term  = 0.841621 * sqrt(0.016*0.984 + 0.0176*0.9824)  = 0.841621*0.181753 = 0.152967
    # n = (0.356237 + 0.152967)^2 / 0.0016^2 = 0.259289 / 0.00000256 = 101284.7 -> 101285
    res = ab.sample_size_two_proportions(0.016, 0.10)
    assert res["n_control"] == 101285
    assert res["n_treatment"] == 101285
    assert math.isclose(res["p_treatment"], 0.0176)


def test_sample_size_absolute_equals_relative():
    rel = ab.sample_size_two_proportions(0.016, 0.10, relative=True)
    absol = ab.sample_size_two_proportions(0.016, 0.0016, relative=False)
    assert rel["n_control"] == absol["n_control"]


@pytest.mark.parametrize("mde", [0.10, 0.15, 0.20])
def test_sample_size_vs_statsmodels(mde):
    # statsmodels uses Cohen's h (arcsine transform), a slightly different
    # approximation, so we expect agreement within 0.5%, not exactly.
    p1, p2 = 0.016, 0.016 * (1 + mde)
    h = sm_prop.proportion_effectsize(p2, p1)
    n_sm = sm_power.NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.80)
    n_ours = ab.sample_size_two_proportions(p1, mde)["n_control"]
    assert abs(n_ours - n_sm) / n_sm < 0.005


def test_sample_size_achieves_power():
    # Plug n back into the power formula:
    # power = Phi( (delta*sqrt(n) - z_a*sqrt(2 p_bar q_bar)) / sqrt(p1q1 + p2q2) )
    p1, p2 = 0.016, 0.0192
    n = ab.sample_size_two_proportions(p1, 0.20)["n_control"]
    pb = (p1 + p2) / 2
    num = (p2 - p1) * math.sqrt(n) - Z975 * math.sqrt(2 * pb * (1 - pb))
    power = stats.norm.cdf(num / math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))
    assert 0.80 <= power < 0.8005


def test_sample_size_unequal_ratio_larger_total():
    eq = ab.sample_size_two_proportions(0.016, 0.15, ratio=1.0)
    uneq = ab.sample_size_two_proportions(0.016, 0.15, ratio=3.0)
    assert uneq["n_treatment"] == math.ceil(3 * uneq["n_control"])
    assert uneq["n_total"] > eq["n_total"]  # unequal splits are less efficient


def test_one_sided_needs_fewer():
    two = ab.sample_size_two_proportions(0.016, 0.15)
    one = ab.sample_size_two_proportions(0.016, 0.15, two_sided=False)
    assert one["n_control"] < two["n_control"]


# ---------------------------------------------------------------- MDE inverse
@pytest.mark.parametrize("mde", [0.10, 0.15, 0.20])
def test_mde_round_trip(mde):
    n = ab.sample_size_two_proportions(0.016, mde)["n_control"]
    back = ab.mde_for_sample_size(0.016, n)
    # n was rounded up, so the detectable MDE is at or just below the input
    assert back["mde_rel"] <= mde + 1e-9
    assert back["mde_rel"] == pytest.approx(mde, rel=1e-4)


def test_mde_hand_example():
    # With n = 101284.69 (the unrounded n for 10%), the MDE must be 10%.
    back = ab.mde_for_sample_size(0.016, 101284.68958711484)
    assert back["mde_abs"] == pytest.approx(0.0016, rel=1e-8)


# ---------------------------------------------------------------- duration
def test_duration_hand_example():
    # 101,285 per arm, 10,000 eligible/day, 50% per arm -> 5,000 per arm per day
    # raw days = ceil(101285 / 5000) = ceil(20.257) = 21 -> 3 weeks -> 21 days
    assert ab.test_duration_days(101285, 10_000) == {"raw_days": 21, "weeks": 3, "days": 21}
    # 46,068 / 5,000 = 9.21 -> 10 days -> 2 weeks -> 14 days
    assert ab.test_duration_days(46068, 10_000)["days"] == 14
    # tiny test still runs at least one full week
    assert ab.test_duration_days(100, 10_000)["days"] == 7


# ---------------------------------------------------------------- SRM
def test_srm_hand_example():
    # 5100 vs 4900, expected 50/50: E = 5000 each
    # chi2 = 100^2/5000 + 100^2/5000 = 2 + 2 = 4.0 ; p = P(chi2_1 >= 4) = 0.0455
    res = ab.srm_test(5100, 4900)
    assert res["chi2"] == pytest.approx(4.0)
    assert res["p_value"] == pytest.approx(0.0455003, abs=1e-6)
    assert res["srm_flag"] is False   # 0.0455 is not < 0.001


def test_srm_vs_scipy():
    obs = [50_600, 49_400]
    sc = stats.chisquare(obs, f_exp=[50_000, 50_000])
    res = ab.srm_test(*obs)
    assert res["chi2"] == pytest.approx(sc.statistic)
    assert res["p_value"] == pytest.approx(sc.pvalue)
    assert res["srm_flag"] is True    # chi2 = 14.4, p = 0.000148


def test_srm_unequal_expected():
    # 20/80 design: control expected 20%
    sc = stats.chisquare([2_100, 7_900], f_exp=[2_000, 8_000])
    res = ab.srm_test(2_100, 7_900, expected_ratio=0.2)
    assert res["chi2"] == pytest.approx(sc.statistic)   # 100^2/2000 + 100^2/8000 = 6.25


def test_srm_by_segment_localises():
    # Desktop balanced, mobile loses treatment visitors (e.g. a crash)
    rows = ([("desktop", "control")] * 5000 + [("desktop", "treatment")] * 5000 +
            [("mobile", "control")] * 5000 + [("mobile", "treatment")] * 4500)
    df = pd.DataFrame(rows, columns=["device", "arm"])
    out = ab.srm_by_segment(df, "device")
    assert out.loc[0, "device"] == "mobile"
    assert bool(out.loc[0, "srm_flag"]) is True
    desk = out[out.device == "desktop"].iloc[0]
    assert desk["chi2"] == pytest.approx(0.0) and not desk["srm_flag"]


# ---------------------------------------------------------------- z-test
def test_ztest_hand_example():
    # control 160/10000 = 1.6%, treatment 200/10000 = 2.0%, d = 0.004
    # p_pool = 360/20000 = 0.018
    # SE_0 = sqrt(0.018*0.982*(2/10000)) = sqrt(3.5352e-6) = 0.00188021
    # z = 0.004/0.00188021 = 2.1274 ; p = 2*(1-Phi(2.1274)) = 0.0334
    # SE_1 = sqrt(0.016*0.984/1e4 + 0.02*0.98/1e4) = sqrt(1.5744e-6 + 1.96e-6) = 0.00188
    # CI = 0.004 +/- 1.96*0.00188 = [0.000315, 0.007685]
    # log RR = ln(1.25) = 0.22314 ; SE_log = sqrt(0.98/200 + 0.984/160) = 0.105119
    # CI_RR = exp(0.22314 -/+ 1.96*0.105119) = [1.01726, 1.53599] -> lift [+1.7%, +53.6%]
    r = ab.two_proportion_ztest(160, 10_000, 200, 10_000)
    assert r["diff_abs"] == pytest.approx(0.004)
    assert r["diff_rel"] == pytest.approx(0.25)
    assert r["se_pooled"] == pytest.approx(0.00188021, rel=1e-5)
    assert r["z"] == pytest.approx(2.12742, rel=1e-5)
    assert r["p_value"] == pytest.approx(0.03339, abs=1e-5)
    assert r["se_unpooled"] == pytest.approx(0.00188)
    assert r["ci_abs_low"] == pytest.approx(0.000315268, rel=1e-5)
    assert r["ci_abs_high"] == pytest.approx(0.007684732, rel=1e-5)
    assert r["ci_rel_low"] == pytest.approx(0.0172614, rel=1e-5)
    assert r["ci_rel_high"] == pytest.approx(0.5359867, rel=1e-5)


@pytest.mark.parametrize("xc,nc,xt,nt", [(160, 10_000, 200, 10_000),
                                         (1_610, 101_285, 1_720, 101_100),
                                         (30, 2_000, 22, 2_100)])
def test_ztest_vs_statsmodels(xc, nc, xt, nt):
    z_sm, p_sm = sm_prop.proportions_ztest([xt, xc], [nt, nc])  # pooled by default
    lo_sm, hi_sm = sm_prop.confint_proportions_2indep(xt, nt, xc, nc, method="wald",
                                                      compare="diff")
    r = ab.two_proportion_ztest(xc, nc, xt, nt)
    assert r["z"] == pytest.approx(z_sm)
    assert r["p_value"] == pytest.approx(p_sm)
    assert r["ci_abs_low"] == pytest.approx(lo_sm)
    assert r["ci_abs_high"] == pytest.approx(hi_sm)


def test_relative_ci_vs_statsmodels_log():
    # statsmodels 'log' ratio CI is the Katz log-ratio interval
    lo, hi = sm_prop.confint_proportions_2indep(200, 10_000, 160, 10_000,
                                                method="log", compare="ratio")
    r = ab.two_proportion_ztest(160, 10_000, 200, 10_000)
    assert r["ci_rel_low"] == pytest.approx(lo - 1, rel=1e-3)
    assert r["ci_rel_high"] == pytest.approx(hi - 1, rel=1e-3)


# ---------------------------------------------------------------- Welch
def test_welch_hand_example():
    # y_c = [1,2,3,4]: mean 2.5, var 1.6667 ; y_t = [2,4,6,8]: mean 5, var 6.6667
    # a = 1.6667/4 = 0.41667, b = 6.6667/4 = 1.66667, SE = sqrt(2.08333) = 1.44338
    # t = 2.5/1.44338 = 1.73205
    # df = 2.08333^2 / (0.41667^2/3 + 1.66667^2/3) = 4.34028 / 0.98380 = 4.41176
    r = ab.welch_ttest_means([1, 2, 3, 4], [2, 4, 6, 8])
    assert r["diff"] == pytest.approx(2.5)
    assert r["se"] == pytest.approx(1.443376, rel=1e-6)
    assert r["t"] == pytest.approx(math.sqrt(3))
    assert r["df"] == pytest.approx(4.411765, rel=1e-6)


def test_welch_vs_scipy_and_statsmodels():
    rng = np.random.default_rng(1)
    # revenue per visitor: ~1.6% buy, order value lognormal around $150
    def rpv(n, p):
        buy = rng.random(n) < p
        return np.where(buy, rng.lognormal(np.log(140), 0.5, n), 0.0)
    y_c, y_t = rpv(20_000, 0.016), rpv(20_000, 0.018)
    sc = stats.ttest_ind(y_t, y_c, equal_var=False)
    r = ab.welch_ttest_means(y_c, y_t)
    assert r["t"] == pytest.approx(sc.statistic)
    assert r["p_value"] == pytest.approx(sc.pvalue)
    cm = sm_ws.CompareMeans(sm_ws.DescrStatsW(y_t), sm_ws.DescrStatsW(y_c))
    lo, hi = cm.tconfint_diff(alpha=0.05, usevar="unequal")
    assert r["ci_low"] == pytest.approx(lo)
    assert r["ci_high"] == pytest.approx(hi)


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_reproducible_and_close_to_welch():
    rng = np.random.default_rng(7)
    y_c = np.where(rng.random(5_000) < 0.02, rng.lognormal(5, 0.6, 5_000), 0)
    y_t = np.where(rng.random(5_000) < 0.02, rng.lognormal(5, 0.6, 5_000), 0)
    b1 = ab.bootstrap_ci_diff_means(y_c, y_t, n_boot=2_000, seed=123)
    b2 = ab.bootstrap_ci_diff_means(y_c, y_t, n_boot=2_000, seed=123)
    assert b1 == b2
    w = ab.welch_ttest_means(y_c, y_t)
    # bootstrap SE should be close to the analytic SE
    assert b1["boot_se"] == pytest.approx(w["se"], rel=0.08)
    assert b1["ci_low"] < b1["diff"] < b1["ci_high"]


def test_bootstrap_hand_example_degenerate():
    # Constant arms: every resample gives the same means, so CI = [d, d].
    # control all 2, treatment all 5 -> d = 3 exactly.
    b = ab.bootstrap_ci_diff_means([2.0] * 50, [5.0] * 60, n_boot=500, seed=0)
    assert b["ci_low"] == pytest.approx(3.0) and b["ci_high"] == pytest.approx(3.0)


def test_bootstrap_vs_scipy():
    rng = np.random.default_rng(3)
    y_c = rng.exponential(10, 400)
    y_t = rng.exponential(11, 400)
    sc = stats.bootstrap((y_t, y_c), lambda a, b, axis: a.mean(axis) - b.mean(axis),
                         n_resamples=5_000, method="percentile", random_state=0,
                         vectorized=True)
    ours = ab.bootstrap_ci_diff_means(y_c, y_t, n_boot=5_000, seed=0)
    assert ours["ci_low"] == pytest.approx(sc.confidence_interval.low, abs=0.3)
    assert ours["ci_high"] == pytest.approx(sc.confidence_interval.high, abs=0.3)


# ---------------------------------------------------------------- non-inferiority
def test_non_inferiority_hand_examples():
    # margin 0.1 pp = 0.001
    # CI [-0.0008, 0.0012]: lower bound -0.0008 > -0.001 -> PASS
    assert ab.non_inferiority_check(0.0002, -0.0008, 0.001)["non_inferior"] is True
    # CI [-0.0015, 0.0005]: not significantly harmful (includes 0) but lower
    # bound -0.0015 < -0.001 -> harm beyond tolerance NOT ruled out -> FAIL
    assert ab.non_inferiority_check(-0.0005, -0.0015, 0.001)["non_inferior"] is False
    # Lower-is-better metric (refund rate): CI upper 0.004 < margin 0.005 -> PASS
    assert ab.non_inferiority_check(0.001, -0.002, 0.005, higher_is_better=False,
                                    ci_high=0.004)["non_inferior"] is True


def test_non_inferiority_matches_one_sided_test():
    # Equivalent formulation: one-sided z-test of H0: d <= -m at alpha = 0.025.
    r = ab.two_proportion_ztest(1_600, 100_000, 1_590, 100_000)
    m = 0.001
    ni = ab.non_inferiority_check(r["diff_abs"], r["ci_abs_low"], m)
    z = (r["diff_abs"] + m) / r["se_unpooled"]
    one_sided_p = stats.norm.sf(z)
    assert ni["non_inferior"] == (one_sided_p < 0.025)


# ---------------------------------------------------------------- summary
def test_summarise_arms_hand_example():
    # control: 4 visitors, 1 buyer with 2 orders worth 300 -> CR 0.25, AOV 150, RPV 75
    # treatment: 5 visitors, 2 buyers, 1 order each, 100 + 200 -> CR 0.4, AOV 150, RPV 60
    df = pd.DataFrame({
        "arm": ["control"] * 4 + ["treatment"] * 5,
        "orders": [0, 0, 2, 0, 1, 0, 1, 0, 0],
        "revenue": [0, 0, 300, 0, 100, 0, 200, 0, 0],
    })
    s = ab.summarise_arms(df).set_index("arm")
    assert s.loc["control", "conversion_rate"] == pytest.approx(0.25)
    assert s.loc["control", "aov"] == pytest.approx(150)
    assert s.loc["control", "revenue_per_visitor"] == pytest.approx(75)
    assert s.loc["treatment", "conversions"] == 2
    assert s.loc["treatment", "revenue_per_visitor"] == pytest.approx(60)
    # identity RPV = (orders/visitors) * AOV
    for arm in s.index:
        r = s.loc[arm]
        assert r.revenue_per_visitor == pytest.approx(r.orders / r.visitors * r.aov)


def test_summarise_arms_aggregates_sessions():
    # Visitor 1 has two sessions: still counts as ONE visitor, ONE conversion.
    df = pd.DataFrame({"arm": ["control"] * 3, "visitor_id": [1, 1, 2],
                       "orders": [1, 1, 0], "revenue": [100, 50, 0]})
    s = ab.summarise_arms(df, visitor_col="visitor_id").set_index("arm")
    assert s.loc["control", "visitors"] == 2
    assert s.loc["control", "conversions"] == 1
    assert s.loc["control", "conversion_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------- simulations
def test_aa_false_positive_rate_near_alpha():
    r = ab.simulate_aa_tests(p=0.016, n_per_arm=20_000, n_sims=5_000, seed=0)
    assert 0.035 < r["false_positive_rate"] < 0.065
    # p-values under H0 should be roughly uniform
    assert stats.kstest(r["p_values"], "uniform").pvalue > 0.001


def test_peeking_inflates_false_positives():
    r = ab.simulate_peeking(n_looks=10, n_sims=5_000, seed=0)
    assert r["fpr_fixed_horizon"] < 0.07
    assert r["fpr_peeking"] > 0.12


# ---------------------------------------------------------------- two means
def test_sample_size_two_means_hand_example():
    # mu = 4.00, sigma = 30.00, relative MDE 10% -> delta = 0.40, k = 1
    # n = 2 * (1.959964 + 0.841621)^2 * 30^2 / 0.40^2
    #   = 2 * 7.848879 * 900 / 0.16 = 14127.98 / 0.16 = 88299.9 -> 88300
    r = ab.sample_size_two_means(4.0, 30.0, 0.10)
    assert r["n_control"] == 88300
    assert r["delta_abs"] == pytest.approx(0.40)


def test_sample_size_two_means_vs_statsmodels():
    d = 0.40 / 30.0   # standardised effect size (Cohen's d)
    n_sm = sm_power.NormalIndPower().solve_power(effect_size=d, alpha=0.05, power=0.80)
    assert ab.sample_size_two_means(4.0, 30.0, 0.10)["n_control"] == math.ceil(n_sm)
    n_sm3 = sm_power.NormalIndPower().solve_power(effect_size=d, alpha=0.05, power=0.80, ratio=3)
    assert ab.sample_size_two_means(4.0, 30.0, 0.10, ratio=3)["n_control"] == math.ceil(n_sm3)


def test_mde_two_means_round_trip():
    back = ab.mde_two_means(4.0, 30.0, 88299.9)
    assert back["mde_rel"] == pytest.approx(0.10, rel=1e-5)


# ---------------------------------------------------------------- power
def test_power_round_trip_and_hand_example():
    # Unrounded n for 10% lift on 1.6% gives exactly 80% power.
    assert ab.power_two_proportions(0.016, 0.10, 101284.68958711484) == pytest.approx(0.80, abs=1e-6)
    # Hand: p1=0.10, p2=0.12, n=1000 per arm, p_bar=0.11
    # SE_0 = sqrt(0.11*0.89*0.002) = 0.013993 ; SE_1 = sqrt((0.09+0.1056)/1000) = 0.013986
    # power = Phi((0.02 - 1.959964*0.013993)/0.013986) = Phi(-0.53077) = 0.2978
    assert ab.power_two_proportions(0.10, 0.02, 1000, relative=False) == pytest.approx(0.2978, abs=1e-3)


def test_power_vs_statsmodels_close():
    h = sm_prop.proportion_effectsize(0.12, 0.10)
    p_sm = sm_power.NormalIndPower().power(effect_size=h, nobs1=1000, alpha=0.05)
    assert ab.power_two_proportions(0.10, 0.02, 1000, relative=False) == pytest.approx(p_sm, abs=0.01)


def test_ztest_edge_cases():
    with pytest.raises(ValueError):
        ab.two_proportion_ztest(0, 0, 1, 10)
    r = ab.two_proportion_ztest(0, 100, 0, 120)      # no conversions anywhere
    assert r["z"] == 0.0 and r["p_value"] == 1.0
    assert r["ci_abs_low"] == 0.0 and r["ci_abs_high"] == 0.0
    assert math.isnan(r["ci_rel_low"])
    r = ab.two_proportion_ztest(50, 50, 40, 40)      # everyone converts
    assert r["p_value"] == 1.0
