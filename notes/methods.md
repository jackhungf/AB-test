# Methods (one page)

All functions live in `src/abkit.py`; each docstring has the full formula with every symbol defined. Differences are always treatment minus control. Data are simulated for a fictional jewellery brand.

## 1. Sample size, MDE and duration
Plain language: decide before launch how many visitors each arm needs so that a real effect of at least the minimum detectable effect (MDE) is found 80% of the time, while a no-effect test is falsely called a winner only 5% of the time.

\[ n_c = \frac{\left[z_{1-\alpha/2}\sqrt{\bar p \bar q (1+1/k)} + z_{1-\beta}\sqrt{p_1q_1 + p_2q_2/k}\right]^2}{(p_2-p_1)^2}, \quad n_t = k\,n_c \]

\(p_1\) baseline rate, \(p_2\) rate under the MDE, \(q=1-p\), \(k=n_t/n_c\), \(\bar p=(p_1+kp_2)/(1+k)\). The MDE for a given n is found by solving this numerically. Duration = n per arm / daily visitors per arm, rounded up to whole weeks so every weekday is equally represented.

Assumptions: independent visitors, a stable baseline, normal approximation (fine with hundreds of conversions per arm).
Interview trap: fix n (and the stopping date) in advance. Stopping as soon as p < 0.05 ("peeking") inflates the false positive rate: in our A/A simulation with 10 looks it rises from about 5% to about 19-21%. Also: relative vs absolute MDE (10% relative of 1.6% is 0.16 percentage points, not 10 points).

Fen & Marlowe, as used in the notebook: the add-to-bag baseline is 14.26% of exposed visitors. A 10% relative MDE (to 15.69%) needs 9,829 visitors per arm. At about 6,300 exposed visitors a week (about 900 a day, 3,149 per arm per week) that is 3.12 weeks of traffic, rounded up to 4 whole weeks. Four weeks give about 12,600 per arm, 88.7% power at the MDE, and a detectable lift of 8.8%. Purchase conversion (2.60%) would need 61,561 per arm for the same 10% MDE, about 20 weeks, which is why it is a guardrail.

Illustrative generic example (not Fen & Marlowe's numbers): baseline 1.6%, alpha 0.05 two-sided, power 0.80, 50/50 split.

| Relative MDE | Treatment rate | Absolute MDE | n per arm | Total n | Days at 10,000 eligible visitors/day |
|---|---|---|---|---|---|
| 10% | 1.76% | 0.16 pp | 101,285 | 202,570 | 21 (3 weeks) |
| 15% | 1.84% | 0.24 pp | 46,068 | 92,136 | 14 (2 weeks) |
| 20% | 1.92% | 0.32 pp | 26,505 | 53,010 | 7 (1 week; 2 weeks is safer for novelty effects) |

n scales roughly with 1/MDE², so halving the MDE quadruples the sample. statsmodels' Cohen's h method gives results within 0.2% of these.

## 2. Sample ratio mismatch (SRM)
Plain language: if we asked for 50/50 and got 50.6/49.4 on 100,000 visitors, something is broken in assignment or logging, and the arms are no longer comparable.

\[ \chi^2 = \sum_{\text{arms}} \frac{(O-E)^2}{E}, \quad E_c = N r,\; E_t = N(1-r),\; df = 1 \]

Flag at p < 0.001 (strict because it is checked on every test, often daily). Interview trap: what to do when SRM is found. Do not read or "reweight" the results. Run SRM by segment (device, browser, day, new vs returning) to find where it starts, fix the cause (redirect latency, bot filtering, a crash in one arm, assignment after a filter that the treatment affects), then rerun. Remember multiple comparisons across segments.

## 3. Conversion rate: two-proportion z-test
Plain language: is the difference in conversion rates bigger than chance would produce?

\[ z = \frac{\hat p_t-\hat p_c}{\sqrt{\hat p(1-\hat p)(1/n_c+1/n_t)}},\quad \hat p = \frac{x_c+x_t}{n_c+n_t} \]
\[ \text{CI}_{\text{abs}} = (\hat p_t-\hat p_c) \pm z_{1-\alpha/2}\sqrt{\hat p_c\hat q_c/n_c + \hat p_t\hat q_t/n_t} \]
Relative lift CI uses the log-ratio (Katz) method: \(\log RR \pm z\sqrt{(1-\hat p_t)/x_t + (1-\hat p_c)/x_c}\), then exponentiate and subtract 1. Chosen because the ratio is skewed with few conversions; the log scale is closer to normal and the interval stays above -100%.

Assumptions: independent units, the randomisation unit equals the analysis unit, enough conversions (rule of thumb at least 10 per arm, ideally hundreds).
Interview traps: (a) pooled SE for the test (H0 says the rates are equal), unpooled for the CI (no H0 is assumed); they can disagree at the margin. (b) Denominator: conversion per visitor, not per session. If you randomise visitors but count sessions, sessions from the same visitor are correlated, so the naive SE is too small and false positives rise (use the delta method or analyse at visitor level). (c) A visitor-level metric needs visitor-level randomisation; page-view or session randomisation lets one person see both versions, contaminating the comparison.

## 4. Revenue: Welch t-test and bootstrap
Plain language: compare average revenue per visitor (non-buyers count as 0) without assuming equal variances.

\[ t = \frac{\bar y_t-\bar y_c}{\sqrt{s_c^2/n_c+s_t^2/n_t}}, \quad df = \frac{(s_c^2/n_c+s_t^2/n_t)^2}{\frac{(s_c^2/n_c)^2}{n_c-1}+\frac{(s_t^2/n_t)^2}{n_t-1}} \]
Percentile bootstrap: resample each arm independently with replacement B times (seeded), take the 2.5% and 97.5% quantiles of the difference in means.

Assumptions: the CLT makes the sample mean normal; with about 97-98% zeros (97.4% at Fen & Marlowe) and a long right tail, check against the bootstrap. Interview traps: (a) average order value is computed on buyers only, a post-treatment subset, so it is not a clean causal comparison (a treatment that brings in more low-value buyers lowers AOV while raising revenue). Revenue per visitor = conversion × orders per buyer × AOV is the randomised metric. (b) A few very large orders can dominate; consider capping (winsorising) at a pre-registered percentile.

## 5. Guardrails: two decision rules
Plain language: a guardrail is a metric we are not trying to improve but must not damage. There are two ways to decide whether it is damaged.

(a) No significant harm (an inferiority test; the rule used for Fen & Marlowe). Block the launch only if the 95% CI lies entirely on the harmful side of zero: upper bound < 0 for higher-is-better metrics such as conversion and revenue per visitor, lower bound > 0 for lower-is-better metrics such as the refund rate. Passing means "no harm detected", not "no harm". So we always report the largest harm the CI cannot rule out, which is the CI end on the harmful side. This rule needs no margin, and it rarely blocks a good change. But with low power it lets real harms through, so the reported largest harm is the honest summary.

(b) Non-inferiority, the stricter option when the sample size supports it. Fix a tolerance \(m\) in advance. Pass only if the lower CI bound > \(-m\) (higher is better) or the upper bound < \(+m\) (lower is better). Checking a two-sided 95% CI bound equals a one-sided test at 2.5%. It needs enough power that the CI is narrower than \(m\); otherwise it fails even with no true harm.

Interview trap: "no significant harm" (the CI includes 0) is not the same as "harm ruled out". An underpowered test always shows no significant harm; only a CI that excludes \(-m\) rules out harm beyond the tolerance. Also: with several guardrails each at 2.5% one-sided, the chance of at least one false block is higher (about 7% for three independent ones).

## 6. Per-arm summary
Visitors, conversions (visitors with at least one order), conversion rate, orders, revenue, AOV = revenue/orders, RPV = revenue/visitors. Sessions are rolled up to one row per visitor first. Trap: reporting rates with different denominators side by side.

## 7. A/A and peeking simulations
An A/A test (no real difference) should reject about alpha of the time; p-values should be roughly uniform. In our simulation: about 5% false positives at a fixed horizon, about 19-21% when checking 10 times and stopping at the first p < 0.05. Remedies: a fixed horizon, or a planned sequential design (alpha spending such as O'Brien-Fleming, or always-valid p-values).
