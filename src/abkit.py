"""
abkit: a small, transparent A/B testing toolkit.

Every function implements a textbook formula directly with numpy/scipy so that
each line can be explained. The formula and every symbol are given in the
docstring. statsmodels is used only in the tests, as an independent cross-check.

Conventions used throughout
---------------------------
- "control" = arm C (index c), "treatment" = arm T (index t).
- p   = a conversion rate (a proportion between 0 and 1).
- n   = number of randomisation units (here: visitors) in an arm.
- x   = number of units with the outcome (here: converting visitors).
- alpha = significance level (type I error rate), e.g. 0.05.
- power = 1 - beta, where beta is the type II error rate, e.g. 0.80.
- z_q = the q-quantile of the standard normal, e.g. z_{0.975} = 1.95996.
- Differences are always treatment minus control.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

__all__ = [
    "sample_size_two_proportions",
    "mde_for_sample_size",
    "power_two_proportions",
    "sample_size_two_means",
    "mde_two_means",
    "test_duration_days",
    "srm_test",
    "srm_by_segment",
    "two_proportion_ztest",
    "welch_ttest_means",
    "bootstrap_ci_diff_means",
    "non_inferiority_check",
    "summarise_arms",
    "simulate_aa_tests",
    "simulate_peeking",
]


# ---------------------------------------------------------------------------
# 1. Planning: sample size, minimum detectable effect, duration
# ---------------------------------------------------------------------------

def _z_alpha(alpha: float, two_sided: bool) -> float:
    """Critical value z_{1-alpha/2} (two-sided) or z_{1-alpha} (one-sided)."""
    return stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)


def _n_control_for_delta(p1: float, delta: float, alpha: float, power: float,
                         two_sided: bool, ratio: float) -> float:
    """Unrounded control-arm n for an absolute difference delta (see public docstring)."""
    p2 = p1 + delta
    k = ratio
    p_bar = (p1 + k * p2) / (1 + k)          # pooled rate expected under H0
    q_bar = 1 - p_bar
    z_a = _z_alpha(alpha, two_sided)
    z_b = stats.norm.ppf(power)
    null_part = z_a * math.sqrt(p_bar * q_bar * (1 + 1 / k))
    alt_part = z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / k)
    return (null_part + alt_part) ** 2 / delta ** 2


def sample_size_two_proportions(p_baseline: float, mde: float, relative: bool = True,
                                alpha: float = 0.05, power: float = 0.80,
                                two_sided: bool = True, ratio: float = 1.0) -> dict:
    """Required sample size per arm to detect a difference in two proportions.

    Plain language
    --------------
    How many visitors each arm needs so that, if the true effect is at least
    the minimum detectable effect (MDE), the test will call it significant with
    probability `power`, while keeping the false-positive rate at `alpha`.

    Formula (normal approximation, no continuity correction; Fleiss 1981)
    --------------------------------------------------------------------
        p1    = baseline (control) conversion rate
        p2    = p1 * (1 + mde)  if relative else  p1 + mde
        delta = p2 - p1          (absolute effect to detect)
        k     = ratio = n_t / n_c  (allocation ratio, 1 = equal split)
        p_bar = (p1 + k * p2) / (1 + k)   pooled rate under H0, q_bar = 1 - p_bar
        z_a   = z_{1-alpha/2} (two-sided) or z_{1-alpha} (one-sided)
        z_b   = z_{power} = z_{1-beta}

        n_c = [ z_a * sqrt(p_bar*q_bar*(1 + 1/k)) + z_b * sqrt(p1*q1 + p2*q2/k) ]^2 / delta^2
        n_t = k * n_c

    The first term uses the variance under H0 (pooled, because the test
    statistic is pooled); the second uses the variance under H1 (each arm at
    its own rate). Results are rounded up to the next whole visitor.

    Parameters
    ----------
    p_baseline : control conversion rate, e.g. 0.016.
    mde        : minimum detectable effect. Relative (0.10 = +10% lift) if
                 relative=True, else absolute (0.0016 = +0.16 percentage points).
    alpha, power, two_sided : error-rate settings.
    ratio      : n_treatment / n_control.

    Returns
    -------
    dict with n_control, n_treatment, n_total, p_control, p_treatment, delta_abs.
    """
    if not 0 < p_baseline < 1:
        raise ValueError("p_baseline must be in (0, 1)")
    p1 = p_baseline
    p2 = p1 * (1 + mde) if relative else p1 + mde
    if not 0 < p2 < 1 or p2 == p1:
        raise ValueError("implied treatment rate must be in (0, 1) and differ from baseline")
    n_c = math.ceil(_n_control_for_delta(p1, p2 - p1, alpha, power, two_sided, ratio))
    n_t = math.ceil(ratio * n_c)
    return {"n_control": n_c, "n_treatment": n_t, "n_total": n_c + n_t,
            "p_control": p1, "p_treatment": p2, "delta_abs": p2 - p1}


def mde_for_sample_size(p_baseline: float, n_control: int, alpha: float = 0.05,
                        power: float = 0.80, two_sided: bool = True,
                        ratio: float = 1.0) -> dict:
    """Smallest (positive) effect detectable with a given control-arm sample size.

    Plain language
    --------------
    The inverse question: "we can only get n visitors per arm; what is the
    smallest lift we could reliably detect?" If that MDE is larger than any
    realistic effect, the test is not worth running as designed.

    Method
    ------
    Solve  n_c(delta) = n_control  for delta > 0, where n_c(delta) is the
    unrounded formula in `sample_size_two_proportions`. There is no closed
    form because p2 = p1 + delta appears inside the square roots, so we use
    Brent's root-finding method on delta in (tiny, 1 - p1).

    Returns
    -------
    dict with mde_abs (absolute, in proportion units), mde_rel (relative to
    the baseline), p_treatment.
    """
    def gap(delta):
        return _n_control_for_delta(p_baseline, delta, alpha, power, two_sided, ratio) - n_control

    upper = (1 - p_baseline) - 1e-12
    if gap(upper) > 0:
        raise ValueError("n_control too small: no detectable effect below 100%")
    delta = brentq(gap, 1e-12, upper, xtol=1e-14)
    return {"mde_abs": delta, "mde_rel": delta / p_baseline, "p_treatment": p_baseline + delta}


def power_two_proportions(p_baseline: float, mde: float, n_control: float, relative: bool = True,
                          alpha: float = 0.05, two_sided: bool = True, ratio: float = 1.0) -> float:
    """Power of the pooled two-proportion z-test for a given n (the inverse of
    `sample_size_two_proportions`, solved for power instead of n).

    Formula (symbols as in `sample_size_two_proportions`; n_t = k * n_c)
    -------
        SE_0  = sqrt(p_bar*q_bar*(1/n_c + 1/n_t))        SE under H0 (pooled)
        SE_1  = sqrt(p1*q1/n_c + p2*q2/n_t)              SE under H1
        power = Phi( (|delta| - z_a * SE_0) / SE_1 )
    The tiny probability of rejecting in the wrong direction is ignored,
    exactly as in the sample-size formula.
    """
    p1 = p_baseline
    p2 = p1 * (1 + mde) if relative else p1 + mde
    k = ratio
    n_t = k * n_control
    p_bar = (p1 + k * p2) / (1 + k)
    se0 = math.sqrt(p_bar * (1 - p_bar) * (1 / n_control + 1 / n_t))
    se1 = math.sqrt(p1 * (1 - p1) / n_control + p2 * (1 - p2) / n_t)
    return float(stats.norm.cdf((abs(p2 - p1) - _z_alpha(alpha, two_sided) * se0) / se1))


def sample_size_two_means(mean_baseline: float, sd: float, mde: float, relative: bool = True,
                          alpha: float = 0.05, power: float = 0.80, two_sided: bool = True,
                          ratio: float = 1.0) -> dict:
    """Required sample size per arm to detect a difference in two means
    (e.g. revenue per visitor, zeros included).

    Formula (normal approximation, common SD in both arms)
    ------------------------------------------------------
        mu    = baseline mean (control), sigma = per-unit standard deviation
        delta = mu * mde  if relative else  mde      (absolute difference)
        k     = ratio = n_t / n_c
        n_c   = (z_a + z_b)^2 * sigma^2 * (1 + 1/k) / delta^2,   n_t = k * n_c
    With k = 1 this is the familiar 2 * (z_a + z_b)^2 * sigma^2 / delta^2.

    Why sigma matters so much for revenue: with ~98% zeros and a long right
    tail, sigma for revenue per visitor is many times its mean (coefficient
    of variation sigma/mu often 7-10), and n grows with (sigma/mu)^2, so a
    revenue metric needs far more traffic than a conversion rate for the same
    relative MDE. Rounded up to whole units.
    """
    delta = mean_baseline * mde if relative else mde
    if delta == 0 or sd <= 0:
        raise ValueError("need a non-zero effect and a positive SD")
    z_a = _z_alpha(alpha, two_sided)
    z_b = stats.norm.ppf(power)
    n_c = math.ceil((z_a + z_b) ** 2 * sd ** 2 * (1 + 1 / ratio) / delta ** 2)
    n_t = math.ceil(ratio * n_c)
    return {"n_control": n_c, "n_treatment": n_t, "n_total": n_c + n_t,
            "mean_control": mean_baseline, "delta_abs": delta}


def mde_two_means(mean_baseline: float, sd: float, n_control: float, alpha: float = 0.05,
                  power: float = 0.80, two_sided: bool = True, ratio: float = 1.0) -> dict:
    """Detectable difference in means for a given control-arm n (closed-form inverse).

        delta = (z_a + z_b) * sigma * sqrt((1 + 1/k) / n_c),   mde_rel = delta / mu
    Symbols as in `sample_size_two_means`.
    """
    z_a = _z_alpha(alpha, two_sided)
    z_b = stats.norm.ppf(power)
    delta = (z_a + z_b) * sd * math.sqrt((1 + 1 / ratio) / n_control)
    return {"mde_abs": delta, "mde_rel": delta / mean_baseline}


def test_duration_days(n_per_arm: int, eligible_visitors_per_day: float,
                       allocation: float = 0.5) -> dict:
    """Days needed to collect n_per_arm, rounded UP to whole weeks.

    Formula
    -------
        visitors per arm per day = eligible_visitors_per_day * allocation
        raw_days  = ceil(n_per_arm / (eligible_visitors_per_day * allocation))
        days      = 7 * ceil(raw_days / 7)

    `allocation` is the share of eligible traffic sent to EACH arm
    (0.5 = a 50/50 test using all traffic; 0.25 = each arm gets 25%).
    The arm that fills slowest determines duration, so with unequal arms pass
    the smaller arm's share and its n.

    Why whole weeks
    ---------------
    Behaviour differs by day of week (e.g. jewellery browsing on weekday
    evenings vs weekend purchasing, payday effects). Running an incomplete
    week over-weights some weekdays, so the sample is not representative of a
    normal week and the estimate is biased. Whole weeks give each weekday
    equal representation. (Also: minimum 1 week; many teams use at least 2 to
    dampen novelty effects.)
    """
    per_day = eligible_visitors_per_day * allocation
    raw_days = math.ceil(n_per_arm / per_day)
    weeks = max(1, math.ceil(raw_days / 7))
    return {"raw_days": raw_days, "weeks": weeks, "days": 7 * weeks}


# ---------------------------------------------------------------------------
# 2. Sample ratio mismatch (SRM)
# ---------------------------------------------------------------------------

def srm_test(n_control: int, n_treatment: int, expected_ratio: float = 0.5,
             threshold: float = 0.001) -> dict:
    """Chi-square goodness-of-fit test for sample ratio mismatch.

    Plain language
    --------------
    If we designed a 50/50 split, the observed counts should be close to
    50/50. A very unlikely split means the randomisation or logging is broken
    (bots, redirects, crashes in one arm, tracking loss), and the comparison
    between arms can no longer be trusted. SRM is a data-quality check that
    must pass BEFORE any outcome is read.

    Formula
    -------
        N   = n_c + n_t                   total units
        r   = expected_ratio = expected share in CONTROL
        E_c = N * r,  E_t = N * (1 - r)   expected counts
        chi2 = (n_c - E_c)^2 / E_c + (n_t - E_t)^2 / E_t
        p    = P(Chi2_{df=1} >= chi2)     df = categories - 1 = 1

    Flag SRM when p < threshold (convention 0.001: it is checked on every
    test, often daily, so a strict threshold keeps false alarms rare, and real
    bugs usually give tiny p-values with large N).
    """
    N = n_control + n_treatment
    e_c = N * expected_ratio
    e_t = N * (1 - expected_ratio)
    chi2 = (n_control - e_c) ** 2 / e_c + (n_treatment - e_t) ** 2 / e_t
    p = float(stats.chi2.sf(chi2, df=1))
    return {"n_control": n_control, "n_treatment": n_treatment,
            "observed_share_control": n_control / N, "expected_share_control": expected_ratio,
            "chi2": chi2, "p_value": p, "srm_flag": bool(p < threshold)}


def srm_by_segment(df: pd.DataFrame, segment_col: str, arm_col: str = "arm",
                   control_label="control", treatment_label="treatment",
                   expected_ratio: float = 0.5, threshold: float = 0.001) -> pd.DataFrame:
    """Run `srm_test` within each level of a segment column (device, browser, date).

    `df` must have one row per randomisation unit (visitor). If the overall
    SRM is concentrated in one segment (e.g. only Safari, or only one day after
    a deploy), that points to the cause.

    Caution: with many segments, some will cross a loose threshold by chance
    (multiple comparisons). Look for one segment that is extreme and explains
    the overall imbalance, not for any p < 0.05.
    """
    counts = (df.groupby([segment_col, arm_col]).size()
                .unstack(arm_col, fill_value=0))
    rows = []
    for seg, row in counts.iterrows():
        n_c = int(row.get(control_label, 0))
        n_t = int(row.get(treatment_label, 0))
        if n_c + n_t == 0:
            continue
        res = srm_test(n_c, n_t, expected_ratio, threshold)
        res = {segment_col: seg, **res}
        rows.append(res)
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Conversion rate: two-proportion z-test and confidence intervals
# ---------------------------------------------------------------------------

def two_proportion_ztest(x_c: int, n_c: int, x_t: int, n_t: int,
                         alpha: float = 0.05) -> dict:
    """Pooled two-proportion z-test with Wald CI (absolute) and log-ratio CI (relative).

    Symbols
    -------
        x_c, x_t : converting units in control / treatment
        n_c, n_t : units in control / treatment
        p_c = x_c / n_c,  p_t = x_t / n_t
        d   = p_t - p_c                 absolute difference
        RR  = p_t / p_c                 risk ratio; relative lift = RR - 1

    Test statistic (POOLED, because H0 says p_c = p_t = p_pool)
    ----------------------------------------------------------
        p_pool = (x_c + x_t) / (n_c + n_t)
        SE_0   = sqrt(p_pool * (1 - p_pool) * (1/n_c + 1/n_t))
        z      = d / SE_0
        p-value (two-sided) = 2 * (1 - Phi(|z|))

    Confidence interval for d (UNPOOLED / Wald, because a CI does not assume H0)
    --------------------------------------------------------------------------
        SE_1 = sqrt(p_c(1-p_c)/n_c + p_t(1-p_t)/n_t)
        CI   = d +/- z_{1-alpha/2} * SE_1

    Confidence interval for relative lift: LOG-RATIO (Katz) method
    -------------------------------------------------------------
        log(RR) is approximately normal, with
        SE_log = sqrt((1-p_t)/x_t + (1-p_c)/x_c)     (delta method on log p)
        CI_RR  = exp(log(RR) +/- z_{1-alpha/2} * SE_log)
        CI_lift = CI_RR - 1
    Why log-ratio: a ratio of two noisy rates is right-skewed, and its
    sampling distribution is far from normal when conversions are few (1-2%
    conversion). On the log scale it is close to symmetric, and the
    back-transformed interval is asymmetric, never below -100%, and has
    better coverage than a direct delta-method CI on RR itself.

    Edge cases: raises ValueError if an arm is empty. If p_pool is 0 or 1
    (no variation at all), returns z = 0 and p = 1, and the CIs collapse to 0.
    The relative CI is NaN when either arm has zero successes.

    Note: the pooled test and the unpooled CI can very occasionally disagree
    at the margin (p just under 0.05 but CI just touching 0). That is
    expected, because they use different SEs.
    """
    if n_c <= 0 or n_t <= 0:
        raise ValueError("both arms need at least one unit (n_c, n_t > 0)")
    if not (0 <= x_c <= n_c and 0 <= x_t <= n_t):
        raise ValueError("successes must lie between 0 and n")
    p_c = x_c / n_c
    p_t = x_t / n_t
    d = p_t - p_c
    z_crit = stats.norm.ppf(1 - alpha / 2)

    p_pool = (x_c + x_t) / (n_c + n_t)
    se0 = math.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    if se0 == 0:
        # p_pool is 0 or 1: every unit in both arms has the same outcome, so d = 0
        # and there is no evidence of a difference.
        z, p_value = 0.0, 1.0
    else:
        z = d / se0
        p_value = float(2 * stats.norm.sf(abs(z)))

    se1 = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    ci_abs = (d - z_crit * se1, d + z_crit * se1)

    if x_c > 0 and x_t > 0:
        log_rr = math.log(p_t / p_c)
        se_log = math.sqrt((1 - p_t) / x_t + (1 - p_c) / x_c)
        ci_rel = (math.exp(log_rr - z_crit * se_log) - 1,
                  math.exp(log_rr + z_crit * se_log) - 1)
        rel = p_t / p_c - 1
    else:
        ci_rel = (float("nan"), float("nan"))
        rel = float("nan")

    return {"p_control": p_c, "p_treatment": p_t, "diff_abs": d, "diff_rel": rel,
            "p_pool": p_pool, "se_pooled": se0, "z": z, "p_value": p_value,
            "se_unpooled": se1, "ci_abs_low": ci_abs[0], "ci_abs_high": ci_abs[1],
            "ci_rel_low": ci_rel[0], "ci_rel_high": ci_rel[1]}


# ---------------------------------------------------------------------------
# 4. Continuous metrics: Welch t-test and bootstrap
# ---------------------------------------------------------------------------

def welch_ttest_means(y_c, y_t, alpha: float = 0.05) -> dict:
    """Welch's unequal-variance t-test and CI for a difference in means.

    Use for
    -------
    - Revenue per visitor (RPV): one value per VISITOR, zeros INCLUDED for
      non-buyers. Denominator = all randomised visitors, so the comparison
      keeps the randomisation balance.
    - Average order value (AOV): one value per ORDER (or per buyer). Caution:
      buyers are a post-treatment subset, so a change in AOV can be a change in
      WHO buys, not a causal effect on basket size. Report it as diagnostic.

    Formula
    -------
        ybar_c, ybar_t : sample means;  s_c^2, s_t^2 : sample variances (ddof=1)
        n_c, n_t       : sample sizes
        d   = ybar_t - ybar_c
        SE  = sqrt(s_c^2/n_c + s_t^2/n_t)
        t   = d / SE
        df  = (s_c^2/n_c + s_t^2/n_t)^2 /
              [ (s_c^2/n_c)^2/(n_c-1) + (s_t^2/n_t)^2/(n_t-1) ]   (Welch-Satterthwaite)
        p   = 2 * P(T_df >= |t|)
        CI  = d +/- t_{1-alpha/2, df} * SE

    Assumption: the sample MEANS are approximately normal (central limit
    theorem). With heavily skewed revenue and few buyers this may need large n,
    hence the bootstrap cross-check below.
    """
    y_c = np.asarray(y_c, dtype=float)
    y_t = np.asarray(y_t, dtype=float)
    n_c, n_t = y_c.size, y_t.size
    m_c, m_t = y_c.mean(), y_t.mean()
    v_c, v_t = y_c.var(ddof=1), y_t.var(ddof=1)
    a, b = v_c / n_c, v_t / n_t
    se = math.sqrt(a + b)
    d = m_t - m_c
    t = d / se
    df = (a + b) ** 2 / (a ** 2 / (n_c - 1) + b ** 2 / (n_t - 1))
    p = 2 * stats.t.sf(abs(t), df)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return {"mean_control": m_c, "mean_treatment": m_t, "diff": d,
            "diff_rel": d / m_c if m_c != 0 else float("nan"),
            "se": se, "t": t, "df": df, "p_value": p,
            "ci_low": d - t_crit * se, "ci_high": d + t_crit * se,
            "n_control": n_c, "n_treatment": n_t}


def bootstrap_ci_diff_means(y_c, y_t, n_boot: int = 10_000, alpha: float = 0.05,
                            seed: int = 42) -> dict:
    """Percentile bootstrap CI for mean(y_t) - mean(y_c).

    Plain language
    --------------
    Pretend each observed arm is the population. Resample each arm with
    replacement (same size as observed, arms resampled INDEPENDENTLY because
    they were randomised independently), recompute the difference in means,
    repeat B times. The middle (1 - alpha) of those B differences is the CI.
    No normality assumption on the mean, which helps for skewed revenue.

    Formula
    -------
        for b = 1..B:
            y_c*(b) = n_c draws with replacement from y_c
            y_t*(b) = n_t draws with replacement from y_t
            d*(b)   = mean(y_t*(b)) - mean(y_c*(b))
        CI = [ quantile(d*, alpha/2), quantile(d*, 1 - alpha/2) ]

    Seeded with numpy's Generator(PCG64(seed)) for reproducibility. Memory is
    kept small by looping in chunks rather than building a B x n matrix.
    Caveat: the percentile bootstrap also relies on n being large enough for
    the sample to represent the tail; one huge order can still dominate.
    """
    y_c = np.asarray(y_c, dtype=float)
    y_t = np.asarray(y_t, dtype=float)
    rng = np.random.default_rng(seed)
    n_c, n_t = y_c.size, y_t.size
    diffs = np.empty(n_boot)
    chunk = max(1, int(2_000_000 // max(n_c, n_t)))
    i = 0
    while i < n_boot:
        m = min(chunk, n_boot - i)
        mc = y_c[rng.integers(0, n_c, size=(m, n_c))].mean(axis=1)
        mt = y_t[rng.integers(0, n_t, size=(m, n_t))].mean(axis=1)
        diffs[i:i + m] = mt - mc
        i += m
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": y_t.mean() - y_c.mean(), "ci_low": float(lo), "ci_high": float(hi),
            "boot_se": float(diffs.std(ddof=1)), "n_boot": n_boot, "seed": seed}


# ---------------------------------------------------------------------------
# 5. Guardrails: non-inferiority
# ---------------------------------------------------------------------------

def non_inferiority_check(diff: float, ci_low: float, margin: float,
                          higher_is_better: bool = True, ci_high: float | None = None) -> dict:
    """Non-inferiority decision for a guardrail metric.

    Rule (higher is better, e.g. conversion, revenue)
    ------------------------------------------------
        margin  = m > 0, the largest harm we are willing to tolerate, in the
                  SAME units as diff (e.g. 0.001 = 0.1 pp of conversion).
        PASS if ci_low > -m   (the whole CI lies above -m)
    For a lower-is-better metric (refund rate, page load time) set
    higher_is_better=False and pass ci_high; then PASS if ci_high < +m.

    Use a one-sided test at level alpha, which is equivalent to checking the
    bound of a two-sided (1 - 2*alpha) CI; checking a two-sided 95% CI bound
    (as here, if you pass it) is the more conservative choice (one-sided 2.5%).

    "No significant harm" vs "harm ruled out beyond the tolerance"
    ---------------------------------------------------------------
    - "No significant harm" = the CI includes 0, i.e. we failed to show harm.
      An underpowered test ALWAYS achieves this; absence of evidence is not
      evidence of absence. A CI of [-5%, +3%] is "not significant" but is
      consistent with a big harm.
    - "Harm ruled out beyond the tolerance" (non-inferiority) = the CI
      excludes harms larger than m. This is a positive claim that needs
      enough data, so it actively protects the guardrail.
    The margin must be fixed BEFORE the test, from business tolerance, not
    chosen after seeing the CI.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    if higher_is_better:
        passed = ci_low > -margin
        bound = ci_low
    else:
        if ci_high is None:
            raise ValueError("ci_high required when higher_is_better=False")
        passed = ci_high < margin
        bound = ci_high
    return {"diff": diff, "bound_checked": bound, "margin": margin,
            "non_inferior": bool(passed),
            "interpretation": ("harm larger than the margin is ruled out" if passed
                               else "cannot rule out harm larger than the margin")}


# ---------------------------------------------------------------------------
# 6. Per-arm summary table
# ---------------------------------------------------------------------------

def summarise_arms(df: pd.DataFrame, arm_col: str = "arm", orders_col: str = "orders",
                   revenue_col: str = "revenue", visitor_col: str | None = None) -> pd.DataFrame:
    """Tidy per-arm table from VISITOR-LEVEL data (one row per randomised visitor).

    Expected columns: arm_col, orders_col (orders placed by that visitor, 0 if
    none), revenue_col (total revenue from that visitor, 0 if none). If the
    frame has one row per visitor-and-something-else, pass visitor_col and it
    will be aggregated to one row per visitor first.

    Definitions
    -----------
        visitors          = number of unique randomised visitors
        conversions       = visitors with at least one order
        conversion_rate   = conversions / visitors       (per-VISITOR denominator)
        orders            = total orders
        revenue           = total revenue
        aov               = revenue / orders             (average order value)
        revenue_per_visitor = revenue / visitors          (zeros included)
    Identity: revenue_per_visitor = (orders / visitors) * aov.
    """
    d = df
    if visitor_col is not None:
        d = (df.groupby([arm_col, visitor_col], as_index=False)
               .agg(**{orders_col: (orders_col, "sum"), revenue_col: (revenue_col, "sum")}))
    g = d.groupby(arm_col)
    out = pd.DataFrame({
        "visitors": g.size(),
        "conversions": g[orders_col].apply(lambda s: int((s > 0).sum())),
        "orders": g[orders_col].sum(),
        "revenue": g[revenue_col].sum(),
    })
    out["conversion_rate"] = out["conversions"] / out["visitors"]
    out["aov"] = out["revenue"] / out["orders"].where(out["orders"] > 0)
    out["revenue_per_visitor"] = out["revenue"] / out["visitors"]
    cols = ["visitors", "conversions", "conversion_rate", "orders", "revenue", "aov",
            "revenue_per_visitor"]
    return out[cols].reset_index()


# ---------------------------------------------------------------------------
# 7. Simulations: A/A false positive rate and peeking
# ---------------------------------------------------------------------------

def simulate_aa_tests(p: float = 0.016, n_per_arm: int = 20_000, n_sims: int = 5_000,
                      alpha: float = 0.05, seed: int = 0) -> dict:
    """Simulate A/A tests (no true difference) and report the false positive rate.

    Each simulation draws x_c ~ Binomial(n, p) and x_t ~ Binomial(n, p),
    runs the pooled z-test, and records p < alpha. The share of rejections
    should be close to alpha; its Monte Carlo standard error is
    sqrt(alpha(1-alpha)/n_sims) (about 0.003 for 5,000 sims).
    """
    rng = np.random.default_rng(seed)
    x_c = rng.binomial(n_per_arm, p, n_sims)
    x_t = rng.binomial(n_per_arm, p, n_sims)
    pv = _vector_ztest_p(x_c, n_per_arm, x_t, n_per_arm)
    fpr = float(np.mean(pv < alpha))
    return {"false_positive_rate": fpr, "mc_se": math.sqrt(alpha * (1 - alpha) / n_sims),
            "alpha": alpha, "n_sims": n_sims, "p_values": pv.astype(float)}


def _vector_ztest_p(x_c, n_c, x_t, n_t):
    """Vectorised pooled z-test p-values (same formula as two_proportion_ztest)."""
    x_c = np.asarray(x_c, float); x_t = np.asarray(x_t, float)
    n_c = np.asarray(n_c, float); n_t = np.asarray(n_t, float)
    p_pool = (x_c + x_t) / (n_c + n_t)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (x_t / n_t - x_c / n_c) / se, 0.0)
    return 2 * stats.norm.sf(np.abs(z))


def simulate_peeking(p: float = 0.016, n_per_arm: int = 20_000, n_looks: int = 10,
                     n_sims: int = 5_000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Show how checking an A/A test repeatedly and stopping at the first p < alpha
    inflates the false positive rate.

    Each simulated test accrues visitors in n_looks equal batches. After each
    batch we run the z-test on the cumulative data. "Peeking" declares a
    winner at the FIRST look with p < alpha; "fixed horizon" only looks at the
    end. With 10 looks the peeking false positive rate is typically ~15-20%,
    versus ~5% for fixed horizon. Remedies: fix n in advance, or use a
    sequential design (alpha spending, e.g. O'Brien-Fleming, or always-valid
    p-values).
    """
    rng = np.random.default_rng(seed)
    batch = n_per_arm // n_looks
    xc = rng.binomial(batch, p, size=(n_sims, n_looks)).cumsum(axis=1)
    xt = rng.binomial(batch, p, size=(n_sims, n_looks)).cumsum(axis=1)
    n_cum = batch * np.arange(1, n_looks + 1)
    pv = _vector_ztest_p(xc, n_cum, xt, n_cum)
    reject = pv < alpha
    return {"fpr_peeking": float(reject.any(axis=1).mean()),
            "fpr_fixed_horizon": float(reject[:, -1].mean()),
            "n_looks": n_looks, "alpha": alpha, "n_sims": n_sims}
