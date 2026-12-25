"""Build ab_test_analysis.ipynb from plain Python so the notebook can be regenerated.

Run from the project root:
    python src/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace ab_test_analysis.ipynb

Optional smoke test of the Section 4 code on a separate simulated dataset
(it never touches data/):
    python src/build_notebook.py --smoke smoke_data
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


# =============================================================== title + parameters
md("""
# Fen & Marlowe product-page A/B test

Personal portfolio project. Fen & Marlowe is a fictional brand, all data are simulated, and there are no real customers.
The notebook reads only the CSV files in `data/`. Every statistical function comes from
`src/abkit.py`, where each formula is written out in the docstring.
""")

md("""
## Parameters

Terms such as MDE, CI and SRM are defined in Section 1. Every later cell reads its settings from here. Every decision is now set. The few `None`
values left are settings marked "not used with the chosen options". `READY` below checks that the settings form a valid
combination before Section 4 runs.
""")

code("""
DATA_DIR = "data"
EXPERIMENT_START = "auto"          # "auto" = first exposure day in assignments.csv, or a date "YYYY-MM-DD"

# Decided
PRIMARY_METRIC = "add_to_bag_rate"                 # share of exposed visitors who add to bag
GUARDRAILS = ["conversion_rate", "revenue_per_visitor", "refund_rate"]
ALPHA = 0.05                                       # two-sided significance level
POWER = 0.80                                       # 1 - beta
ALLOCATION = 0.5                                   # share of exposed visitors in each arm
MDE_RELATIVE = 0.10                                # smallest add-to-bag lift worth detecting
PLANNED_WEEKS = 4                                  # fixed horizon, no interim looks
GUARDRAIL_RULE = "no_significant_harm"             # block only if the 95% CI is entirely harmful
GUARDRAIL_MARGINS = {                              # not used with the chosen options (only for "non_inferiority")
    "conversion_rate": None,       # relative, e.g. 0.10 = a 10% relative drop
    "revenue_per_visitor": None,   # relative
    "refund_rate": None,           # absolute, in proportion units, e.g. 0.02 = +2 pp
}
DEDUPLICATE_ORDERS = True                          # deduplicate by order_id, keep the first timestamp

# Loss handling (chosen blind to outcomes, see Section 3b)
LOSS_TREATMENT = "drop_window_browser"   # decided blind to outcomes; others are sensitivity checks
ORPHAN_ARM_RULE = None             # not used with the chosen options (only for "restore_from_sessions")
HASH_SALT = None                   # not used with the chosen options (only for ORPHAN_ARM_RULE = "hash")

# Logging-loss window found in Section 3 (day 0 = launch day; end is exclusive)
LOSS_BROWSER = "Safari"
LOSS_DAY_START, LOSS_DAY_END = 0, 7

# Grids and constants
MDE_GRID = [0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
WEEKS_GRID = [2, 4, 6, 8, 12]
GUARDRAIL_WEEKS = [2, 4, 6, 8]
SRM_THRESHOLD = 0.001
N_BOOT, BOOT_SEED = 10_000, 2025
""")

code("""
READY = (MDE_RELATIVE is not None and PLANNED_WEEKS is not None
         and GUARDRAIL_RULE in ("non_inferiority", "no_significant_harm")
         and LOSS_TREATMENT in ("drop_window_all", "drop_window_browser", "restore_from_sessions")
         and (LOSS_TREATMENT != "restore_from_sessions" or ORPHAN_ARM_RULE == "assume_treatment"
              or (ORPHAN_ARM_RULE == "hash" and bool(HASH_SALT)))
         and (GUARDRAIL_RULE != "non_inferiority" or None not in GUARDRAIL_MARGINS.values()))
print("Section 4 will run" if READY else "Section 4 will not run: check the Parameters cell")
""")

code("""
import sys
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display

sys.path.insert(0, "src")
import abkit as ab

pd.set_option("display.float_format", "{:,.4f}".format)
pd.set_option("display.width", 120)
""")

# =============================================================== Section 1
md("""
## 1. Design

**Question.** Does adding a block under the Add to bag button (estimated delivery date, free
30-day returns, gift box) make product-page visitors more likely to add to bag, without hurting
purchases, revenue or refunds?

**Hypothesis.** The block removes three common hesitations: when it will arrive, whether it can be
returned, and whether it works as a gift. H0: the add-to-bag rate is the same in both arms.
H1: it differs (two-sided test, so a harmful effect would also be detected).

**Terms used below.**
- Minimum detectable effect (MDE): the smallest true lift the test is designed to detect with the stated power.
- Standard error (SE): the standard deviation of an estimate across hypothetical repeats of the test.
- 95% confidence interval (CI): a range built so that 95% of such intervals contain the true difference.
- Sample ratio mismatch (SRM): the observed arm split differs from the intended 50/50 by more than chance allows.
- Guardrail: a metric that must not get worse, even though the test is not trying to improve it.

**Randomisation unit: the visitor.** In this simulated setup, a first-party cookie ID is hashed into a stable 50/50 split, so a
returning visitor always sees the same version.

**Analysis unit: the visitor.** It is the same as the randomisation unit, so visitors are independent draws and the
standard formulas for SEs apply. Analysing sessions or page views instead would treat repeat visits by one
person as independent, and the SEs would be too small.

**Exposure rule.** A visitor is exposed at their first product page view, because visitors who never open a product
page cannot see the change. Only exposed visitors are analysed. Outcomes are counted from the session that
contains the first exposure onwards. Exposure is logged about 2 minutes after that session starts, and that
session's add-to-bags must count. Control visitors are logged at the same trigger (their first product page view) even
though they see no block. This counterfactual logging makes the two exposed populations comparable. The estimated lift
applies to product-page visitors only. The site-wide impact is roughly that lift multiplied by the share of all visitors who
reach a product page. Visitors exposed in the last days of the test have less follow-up time. That affects both arms equally,
but absolute rates read slightly low.

**Primary metric: add-to-bag rate per exposed visitor.** It is the outcome closest to the change, since the block sits
directly under the button. It also has enough events: about 14% of exposed visitors add to bag, against about 2.6%
who buy. So it can detect a realistic lift within weeks, not months.

**Guardrails.** These are outcomes we must not harm:
- Purchase conversion per exposed visitor. More add-to-bags are only a proxy for success. If the block
  pulls in hesitant shoppers who then abandon the bag, add-to-bag could rise while purchases stay flat or fall.
  The guardrail protects against winning on the proxy and losing on the outcome.
- Revenue per exposed visitor, with non-buyers counted as zero. This captures order value as well as conversion.
- 30-day refund rate: the share of orders refunded within 30 days. It is per order, so it is conditional on buying,
  and it is only fully observed 30 days after the last order of the test. It is a follow-up check, read once the
  refund window has closed, not part of the launch decision on day one.

**Decisions.** The MDE is a 10% relative lift in add-to-bag. The test runs for a fixed 4 weeks with no interim looks
(see the end of Section 2). Under the guardrail rule "no significant harm", a guardrail blocks the launch only if its 95% CI lies
entirely on the harmful side of zero. Passing means "no harm detected", not "no harm", so for each guardrail the notebook also
reports the largest harm its CI cannot rule out.
""")

# =============================================================== Section 2
md("""
## 2. Baseline and sample size

The pre-period has the same exposure rule and no variant. It tells us what "normal" looks like for each
metric, and how much traffic we get. These two inputs drive the sample size.
""")

md("Load the three pre-period tables and parse timestamps.")

code("""
pre_assign = pd.read_csv(f"{DATA_DIR}/pre_assignments.csv", parse_dates=["first_exposure_ts"])
pre_sessions = pd.read_csv(f"{DATA_DIR}/pre_sessions.csv", parse_dates=["session_start_ts"])
pre_orders = pd.read_csv(f"{DATA_DIR}/pre_orders.csv", parse_dates=["order_ts"])
{name: len(t) for name, t in [("pre_assignments", pre_assign),
                              ("pre_sessions", pre_sessions), ("pre_orders", pre_orders)]}
""")

md("""
Each visitor's outcome window starts at the session that contains their first exposure: the latest session that starts
at or before the exposure timestamp. If that session is missing from the logs, the window starts at the exposure time.
""")

code("""
def window_start(assign, sessions):
    exposure = assign.set_index("visitor_id").first_exposure_ts
    s = sessions.join(exposure, on="visitor_id", how="inner")
    start = s[s.session_start_ts <= s.first_exposure_ts].groupby("visitor_id").session_start_ts.max()
    return start.reindex(exposure.index).fillna(exposure).rename("window_start")
""")

md("""
Roll sessions and orders up to one row per exposed visitor, keeping only activity inside the window.
`dedup=True` drops repeated `order_id` rows, keeping the earliest, so revenue is not double-counted.
""")

code("""
def visitor_table(assign, sessions, orders, dedup=True):
    start = window_start(assign, sessions)
    s = sessions.join(start, on="visitor_id", how="inner")
    s = s[s.session_start_ts >= s.window_start]
    o = orders.sort_values("order_ts")
    o = o.drop_duplicates("order_id", keep="first") if dedup else o
    o = o.join(start, on="visitor_id", how="inner")
    o = o[o.order_ts >= o.window_start]
    v = assign.set_index("visitor_id").copy()
    v["added_to_bag"] = s.groupby("visitor_id").added_to_bag.any().reindex(v.index, fill_value=False)
    v["orders"] = o.groupby("visitor_id").size().reindex(v.index, fill_value=0)
    v["refunded_orders"] = o.groupby("visitor_id").refunded_within_30d.sum().reindex(v.index, fill_value=0)
    v["revenue"] = o.groupby("visitor_id").revenue.sum().reindex(v.index, fill_value=0.0)
    v["converted"] = v.orders > 0
    v["exposure_date"] = v.first_exposure_ts.dt.normalize()
    return v.reset_index()
""")

code("""
pre_v = visitor_table(pre_assign, pre_sessions, pre_orders)
pre_v.head()
""")

md("""
Baselines. Revenue per visitor includes the zeros of non-buyers, and its SD drives that metric's sample size.
The refund rate is per order: refunded orders divided by all orders.
""")

code("""
n_pre = len(pre_v)
base = {
    "add_to_bag_rate": pre_v.added_to_bag.mean(),
    "conversion_rate": pre_v.converted.mean(),
    "aov": pre_v.revenue.sum() / pre_v.orders.sum(),
    "revenue_per_visitor": pre_v.revenue.mean(),
    "refund_rate": pre_v.refunded_orders.sum() / pre_v.orders.sum(),
}
rpv_sd = pre_v.revenue.std(ddof=1)
pre_days = (pre_v.exposure_date.max() - pre_v.exposure_date.min()).days + 1
exposed_per_week = n_pre / (pre_days / 7)
orders_per_week = pre_v.orders.sum() / (pre_days / 7)
pd.Series({
    "add_to_bag_rate (share of exposed visitors)": f"{base['add_to_bag_rate']:.2%}",
    "conversion_rate (share of exposed visitors)": f"{base['conversion_rate']:.3%}",
    "aov (USD per order)": f"${base['aov']:,.2f}",
    "revenue_per_visitor (USD, zeros included)": f"${base['revenue_per_visitor']:,.3f}",
    "rpv_sd (USD)": f"${rpv_sd:,.2f}",
    "rpv_cv (sd / mean)": f"{rpv_sd / base['revenue_per_visitor']:.1f}",
    "refund_rate (share of orders)": f"{base['refund_rate']:.2%}",
    "exposed_visitors": f"{n_pre:,}", "orders_in_window": f"{pre_v.orders.sum():,}", "days": pre_days,
    "exposed_per_week": f"{exposed_per_week:,.1f}", "orders_per_week": f"{orders_per_week:,.1f}"})
""")

md("""
Check the refund baseline against every pre-period order, including any outside an exposure window.
""")

code("""
{"all_pre_orders": len(pre_orders), "refund_rate_all_orders": pre_orders.refunded_within_30d.mean()}
""")

md("""
Weekly variation: if the weekly rates swing a lot, a short test can catch an unusual week. Weeks run Monday
to Sunday by exposure date. The final week has less follow-up time, so its rates can read slightly low.
""")

code("""
pre_v["week"] = pre_v.exposure_date.dt.to_period("W-SUN").dt.start_time
weekly = pre_v.groupby("week").agg(
    exposed=("visitor_id", "size"),
    add_to_bag_rate=("added_to_bag", "mean"),
    conversion_rate=("converted", "mean"),
    revenue_per_visitor=("revenue", "mean"),
    orders=("orders", "sum"),
    refunded=("refunded_orders", "sum"))
weekly["refund_rate"] = weekly.refunded / weekly.orders
weekly
""")

code("""
weekly_cv = (weekly.std(ddof=1) / weekly.mean()).rename("coefficient of variation across weeks")
weekly_cv
""")

md("""
Required sample per arm and whole-week duration for each candidate primary metric. The two rates use the
two-proportion formula. Revenue per visitor uses the two-means formula with the pre-period SD. Weeks = n per
arm divided by the weekly exposed visitors per arm, rounded up (minimum 1 week; at least 2 is safer against
novelty effects).
""")

code("""
def weeks_needed(n_per_arm):
    return ab.test_duration_days(n_per_arm, exposed_per_week / 7, allocation=ALLOCATION)["weeks"]

def n_per_arm(metric, mde):
    if metric == "revenue_per_visitor":
        return ab.sample_size_two_means(base[metric], rpv_sd, mde, alpha=ALPHA, power=POWER)["n_control"]
    return ab.sample_size_two_proportions(base[metric], mde, alpha=ALPHA, power=POWER)["n_control"]
""")

code("""
METRICS = ["add_to_bag_rate", "conversion_rate", "revenue_per_visitor"]
rows = []
for m in METRICS:
    for mde in MDE_GRID:
        n = n_per_arm(m, mde)
        rows.append({"metric": m, "unit": "USD per visitor" if m == "revenue_per_visitor" else "proportion of visitors",
                     "relative_mde": f"{mde:.1%}", "baseline": base[m],
                     "absolute_mde": base[m] * mde, "n_per_arm": n, "n_total": 2 * n,
                     "weeks": weeks_needed(n)})
size_table = pd.DataFrame(rows)
size_table.style.format({"baseline": "{:.4f}", "absolute_mde": "{:.5f}",
                         "n_per_arm": "{:,}", "n_total": "{:,}"}).hide(axis="index")
""")

md("""
The reverse view: given a fixed number of whole weeks, what is the smallest relative lift each metric could reliably
detect? This assumes new exposed visitors keep arriving at the pre-period weekly rate.
""")

code("""
def mde_for_weeks(metric, weeks):
    n = weeks * exposed_per_week * ALLOCATION
    if metric == "revenue_per_visitor":
        return ab.mde_two_means(base[metric], rpv_sd, n, alpha=ALPHA, power=POWER)["mde_rel"]
    return ab.mde_for_sample_size(base[metric], n, alpha=ALPHA, power=POWER)["mde_rel"]

mde_table = pd.DataFrame({m: [mde_for_weeks(m, w) for w in WEEKS_GRID] for m in METRICS},
                         index=pd.Index(WEEKS_GRID, name="weeks"))
mde_table.insert(0, "n_per_arm", [round(w * exposed_per_week * ALLOCATION) for w in WEEKS_GRID])
mde_table.style.format({"n_per_arm": "{:,}", **{m: "{:.1%}" for m in METRICS}})
""")

md("The same reverse view as a chart. The detectable relative lift falls with the square root of the test length.")

code("""
weeks_line = np.arange(1, 13)
fig, ax = plt.subplots(figsize=(6.5, 4))
for m in METRICS:
    ax.plot(weeks_line, [100 * mde_for_weeks(m, w) for w in weeks_line], marker="o", label=m)
ax.set_xlabel("Test length (whole weeks)")
ax.set_ylabel("Detectable relative lift (%)")
ax.set_title(f"MDE by duration (alpha {ALPHA}, power {POWER:.0%}, 50/50)")
ax.set_ylim(bottom=0)
ax.grid(alpha=0.3)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
""")

md("""
Guardrail sensitivity: the smallest harm each guardrail could detect at 80% power for a given duration.
If a harm we care about is smaller than this, "no significant harm" says little, and a non-inferiority margin
smaller than this would usually fail even with no true harm.
Conversion and revenue are per exposed visitor (relative harm). The refund rate is per order: about
`orders_per_week * ALLOCATION` orders per arm per week, giving a harm in percentage points.
Harm is solved in the harmful direction. For conversion that is a decrease: power is solved for p2 < p1, which is slightly easier to
detect than an increase of the same size, because the variance is smaller. For the refund rate it is an increase. For revenue per visitor
the means formula is symmetric.
""")

code("""
from scipy.optimize import brentq

def conversion_harm_for_weeks(weeks):
    n = weeks * exposed_per_week * ALLOCATION
    gap = lambda r: ab.power_two_proportions(base["conversion_rate"], -r, n, alpha=ALPHA) - POWER
    return brentq(gap, 1e-8, 0.999)

def refund_harm_for_weeks(weeks):
    n_orders = weeks * orders_per_week * ALLOCATION
    return ab.mde_for_sample_size(base["refund_rate"], n_orders, alpha=ALPHA, power=POWER)["mde_abs"]

guardrail_power = pd.DataFrame({
    "visitors_per_arm": [round(w * exposed_per_week * ALLOCATION) for w in GUARDRAIL_WEEKS],
    "conversion_rate (relative decrease)": [conversion_harm_for_weeks(w) for w in GUARDRAIL_WEEKS],
    "revenue_per_visitor (relative)": [mde_for_weeks("revenue_per_visitor", w) for w in GUARDRAIL_WEEKS],
    "orders_per_arm": [round(w * orders_per_week * ALLOCATION) for w in GUARDRAIL_WEEKS],
    "refund_rate (pp)": [100 * refund_harm_for_weeks(w) for w in GUARDRAIL_WEEKS],
}, index=pd.Index(GUARDRAIL_WEEKS, name="weeks"))
guardrail_power.style.format({"visitors_per_arm": "{:,}", "orders_per_arm": "{:,}",
                              "conversion_rate (relative decrease)": "{:.1%}",
                              "revenue_per_visitor (relative)": "{:.1%}",
                              "refund_rate (pp)": "{:.1f}"})
""")

md("""
### Decision: sample size and stopping rule

The required n per arm for the chosen MDE is converted into weeks of traffic and rounded up to whole weeks. Then we check what the
planned duration actually buys: the expected n per arm, the power for the chosen MDE, and the smallest detectable lift.
""")

code("""
n_required = n_per_arm(PRIMARY_METRIC, MDE_RELATIVE)
weeks_of_traffic = n_required / (exposed_per_week * ALLOCATION)
n_expected = PLANNED_WEEKS * exposed_per_week * ALLOCATION
decision = {
    "primary_metric": PRIMARY_METRIC,
    "baseline": f"{base[PRIMARY_METRIC]:.2%}",
    "relative_mde": f"{MDE_RELATIVE:.1%}",
    "n_per_arm_required": n_required,
    "weeks_of_traffic_needed": round(weeks_of_traffic, 2),
    "whole_weeks_needed": weeks_needed(n_required),
    "planned_weeks": PLANNED_WEEKS,
    "n_per_arm_expected": round(n_expected),
    "power_at_mde": f"{ab.power_two_proportions(base[PRIMARY_METRIC], MDE_RELATIVE, n_expected, alpha=ALPHA):.1%}",
    "detectable_relative_lift_at_80pct_power": f"{mde_for_weeks(PRIMARY_METRIC, PLANNED_WEEKS):.2%}",
}
assert PLANNED_WEEKS >= weeks_needed(n_required), "planned duration is shorter than required"
pd.Series(decision)
""")

md("""
**Stopping rule.** The test runs for exactly `PLANNED_WEEKS` whole weeks from launch and is analysed once, at the end. There are no
interim looks and no early stopping for a win or a loss, because each extra look raises the false-positive rate (see the peeking
simulation in `abkit.simulate_peeking`). SRM and data-quality checks may be monitored during the test. They do not look at outcomes.
""")

# =============================================================== Section 3
md("""
## 3. Sanity checks (detection only)

Before looking at any outcome, check that the experiment data can be trusted. This section only detects
problems. How to treat each one is a user decision (see the options at the end of this section).
""")

md("Load the experiment tables. The launch date is taken from the data unless it is set in Parameters.")

code("""
assign = pd.read_csv(f"{DATA_DIR}/assignments.csv", parse_dates=["first_exposure_ts"])
sessions = pd.read_csv(f"{DATA_DIR}/sessions.csv", parse_dates=["session_start_ts"])
orders = pd.read_csv(f"{DATA_DIR}/orders.csv", parse_dates=["order_ts"])
start = pd.Timestamp(EXPERIMENT_START) if EXPERIMENT_START != "auto" else assign.first_exposure_ts.min().normalize()
assign["day"] = (assign.first_exposure_ts - start).dt.days        # 0 = launch day
assign["week"] = assign.day // 7 + 1
assign["date"] = assign.first_exposure_ts.dt.date
start.date(), assign.day.max() + 1
""")

md("Row counts and date ranges: do the tables cover the expected period, with no gaps at the ends?")

code("""
def coverage(name, df, ts):
    return {"table": name, "rows": len(df), "first": df[ts].min(), "last": df[ts].max(),
            "days_with_rows": df[ts].dt.normalize().nunique()}

pd.DataFrame([coverage("assignments", assign, "first_exposure_ts"),
              coverage("sessions", sessions, "session_start_ts"),
              coverage("orders", orders, "order_ts")])
""")

md("Rows per day per table. A day with sessions missing while assignments continue would point to a logging outage.")

code("""
daily_rows = pd.DataFrame({
    "assignments": assign.first_exposure_ts.dt.normalize().value_counts(),
    "sessions": sessions.session_start_ts.dt.normalize().value_counts(),
    "orders": orders.order_ts.dt.normalize().value_counts()})
planned_dates = pd.date_range(start, periods=int(assign.day.max()) + 1)
daily_rows = daily_rows.reindex(planned_dates).fillna(0).astype(int)
missing_days = (daily_rows == 0).sum()
display(daily_rows.describe().loc[["min", "mean", "max"]])
missing_days.rename("days with zero rows")
""")

md("""
Duplicate orders: the same `order_id` appearing more than once. Also check whether the copies are identical apart from
the timestamp, which would suggest a logging retry rather than a real second order.
""")

code("""
dup_ids = orders[orders.order_id.duplicated(keep=False)]
same_except_ts = dup_ids.drop(columns="order_ts").duplicated(keep=False).all()
{"order_rows": len(orders), "unique_order_ids": orders.order_id.nunique(),
 "extra_rows": len(orders) - orders.order_id.nunique(),
 "duplicated_revenue_usd": round(float(dup_ids.groupby("order_id").revenue.first().sum()), 2),
 "copies_identical_apart_from_timestamp": bool(same_except_ts)}
""")

code("""
gaps = dup_ids.groupby("order_id").order_ts.agg(lambda t: (t.max() - t.min()).total_seconds())
gaps.describe()[["count", "min", "max"]]
""")

md("Assignment integrity: each visitor should have exactly one row and one arm.")

code("""
arms_per_visitor = assign.groupby("visitor_id").variant.nunique()
{"assignment_rows": len(assign), "unique_visitors": assign.visitor_id.nunique(),
 "visitors_in_both_arms": int((arms_per_visitor > 1).sum()),
 "variant_values": sorted(assign.variant.unique())}
""")

md("""
Orphans: sessions or orders whose visitor has no assignment row. If they cluster in one browser or on certain dates,
assignment logging was lost there, and that loss may not be random.
""")

code("""
known = set(assign.visitor_id)
orph_s = sessions[~sessions.visitor_id.isin(known)]
orph_o = orders[~orders.visitor_id.isin(known)]
{"orphan_sessions": len(orph_s), "orphan_session_visitors": orph_s.visitor_id.nunique(),
 "orphan_orders": len(orph_o), "orphan_order_visitors": orph_o.visitor_id.nunique(),
 "orders_with_unknown_session": int((~orders.session_id.isin(sessions.session_id)).sum())}
""")

code("""
orph_first = orph_s.sort_values("session_start_ts").groupby("visitor_id").first()
orph_first["date"] = orph_first.session_start_ts.dt.date
pd.crosstab(orph_first.date, orph_first.browser, margins=True) if len(orph_first) else "no orphan sessions"
""")

md("""
What the orphan visitors did in their first session only: mostly quick exits, or engaged shoppers? Orphan orders from later
sessions do not appear here, so "purchased" can be 0% even when the orphan-order count above is not zero. If the lost visitors are
unusual, dropping them biases the arm they came from.
""")

code("""
orph_first[["viewed_product", "added_to_bag", "purchased"]].mean().rename("share of orphan visitors")
""")

md("""
Bots: automated traffic shows up as visitors with many sessions, sessions seconds apart, and no purchases, often concentrated in a few
browsers. Normal shoppers here make 1-4 visits, so more than 4 sessions per visitor, or two sessions within a minute, is suspicious.
""")

code("""
s_sorted = sessions.sort_values(["visitor_id", "session_start_ts"])
s_sorted["gap_s"] = s_sorted.groupby("visitor_id").session_start_ts.diff().dt.total_seconds()
spv = s_sorted.groupby("visitor_id").agg(browser=("browser", "first"), sessions=("session_id", "size"),
                                         purchases=("purchased", "sum"), min_gap_s=("gap_s", "min"))
spv["suspicious"] = ((spv.sessions > 4) | (spv.min_gap_s < 60)) & (spv.purchases == 0)
bot_check = spv.groupby("browser").agg(visitors=("sessions", "size"), mean_sessions=("sessions", "mean"),
                                       max_sessions=("sessions", "max"), suspicious=("suspicious", "sum"))
bot_check
""")

md("""Sample ratio mismatch (SRM) overall: with a 50/50 design, is the observed split plausible by chance? This uses a chi-square
goodness-of-fit test on the arm counts, flagged at p < 0.001.""")

code("""
counts = assign.variant.value_counts()
srm_overall = ab.srm_test(int(counts["control"]), int(counts["treatment"]), threshold=SRM_THRESHOLD)
pd.Series(srm_overall)
""")

md("""
SRM by segment: an overall test can pass while one browser or one week is badly broken. Results are sorted by p-value,
so the worst segment is on top.
""")

code("""
cols = ["n_control", "n_treatment", "observed_share_control", "chi2", "p_value", "srm_flag"]
ab.srm_by_segment(assign, "browser", arm_col="variant", threshold=SRM_THRESHOLD)[["browser"] + cols]
""")

code("""
ab.srm_by_segment(assign, "device", arm_col="variant", threshold=SRM_THRESHOLD)[["device"] + cols]
""")

code("""
ab.srm_by_segment(assign, "week", arm_col="variant", threshold=SRM_THRESHOLD)[["week"] + cols]
""")

code("""
by_day = ab.srm_by_segment(assign, "date", arm_col="variant", threshold=SRM_THRESHOLD)
by_day.sort_values("date")[["date"] + cols].style.format(
    {"observed_share_control": "{:.3f}", "chi2": "{:.2f}", "p_value": "{:.2g}"}).hide(axis="index")
""")

md("Pin down the worst cell: the split by browser within each week.")

code("""
assign["browser_week"] = assign.browser + " wk" + assign.week.astype(str)
ab.srm_by_segment(assign, "browser_week", arm_col="variant",
                  threshold=SRM_THRESHOLD)[["browser_week"] + cols].head(6)
""")

md("""
Pre-exposure balance: randomisation should give each arm the same mix of device, channel, visitor type and browser. These are
fixed before exposure, so the treatment cannot change them. A chi-square test of independence checks each one.
With SRM present, an imbalance here helps show which visitors went missing.
""")

code("""
def balance(col):
    tab = pd.crosstab(assign[col], assign.variant)
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    shares = (tab / tab.sum()).round(4)
    shares["diff_pp"] = 100 * (shares.treatment - shares.control)
    return shares, {"feature": col, "chi2": round(chi2, 2), "dof": dof, "p_value": p}

balance_results = []
for col in ["device", "channel", "visitor_type", "browser"]:
    shares, res = balance(col)
    balance_results.append(res)
    display(shares)
pd.DataFrame(balance_results)
""")

md("""
Are the lost visitors a random sample? Compare the add-to-bag rate in the first (exposure) session of the orphan visitors with that
of the logged treatment visitors in the same cell (`LOSS_BROWSER`, loss window). The orphans' arm is not recorded. The treatment-only
shortfall in this cell is consistent with lost treatment assignments, so the comparison assumes the orphans were treatment visitors.
It compares visitors within (presumably) one arm, not treatment with control, so it says nothing about the effect. If the orphans add to bag much less often, the loss removed
mostly low-intent visitors. The logged treatment arm would then look better than it really is, and simply dropping the orphans
would bias treatment upward.
""")

code("""
has_orphans = len(orph_s) > 0
in_cell = (assign.browser == LOSS_BROWSER) & assign.day.between(LOSS_DAY_START, LOSS_DAY_END - 1)
cell_t = assign[in_cell & (assign.variant == "treatment")]
ws = window_start(cell_t, sessions)
first_logged = sessions.join(ws, on="visitor_id", how="inner").query("session_start_ts == window_start")
orph_first_view = orph_s[orph_s.viewed_product].sort_values("session_start_ts").groupby("visitor_id").first()
lost_check = pd.DataFrame({
    "visitors": [len(orph_first_view), first_logged.visitor_id.nunique()],
    "first_session_add_to_bag_rate": [orph_first_view.added_to_bag.mean(), first_logged.added_to_bag.mean()],
}, index=["orphans (lost from log)", f"logged treatment, {LOSS_BROWSER} days {LOSS_DAY_START}-{LOSS_DAY_END - 1}"])
lost_check
""")

md("A two-proportion z-test on the same comparison shows how far it is from chance.")

code("""
if has_orphans and len(orph_first_view) and len(first_logged):
    lost_z = ab.two_proportion_ztest(int(first_logged.added_to_bag.sum()), first_logged.visitor_id.nunique(),
                                     int(orph_first_view.added_to_bag.sum()), len(orph_first_view))
    display({"difference_pp (orphans minus logged)": round(100 * lost_z["diff_abs"], 2),
             "z": round(lost_z["z"], 2), "p_value": lost_z["p_value"]})
else:
    lost_z = None
    print("no orphans with a product view: nothing to compare")
""")

md("""
Do the orphans account for the whole shortfall? Add the orphans first seen in the loss cell to its logged treatment count and re-test the split
against control. This uses counts only, no outcomes. If the result is consistent with 50/50, the gap between the orphan count and the
shortfall is ordinary random variation.
""")

code("""
orph_in_cell = orph_first[(orph_first.browser == LOSS_BROWSER)
                          & ((orph_first.session_start_ts - start).dt.days.between(LOSS_DAY_START, LOSS_DAY_END - 1))]
n_cell_c = int((in_cell & (assign.variant == "control")).sum())
n_cell_t = int((in_cell & (assign.variant == "treatment")).sum())
restored_split = ab.srm_test(n_cell_c, n_cell_t + len(orph_in_cell))
{"control": n_cell_c, "logged_treatment": n_cell_t, "orphans_in_cell": len(orph_in_cell),
 "treatment_if_orphans_restored": n_cell_t + len(orph_in_cell), "p_value": round(restored_split["p_value"], 3)}
""")

md("""
### Findings summary

The sentences below are generated from the checks above, so they stay correct if the data are regenerated.
""")

code("""
worst_bw = ab.srm_by_segment(assign, "browser_week", arm_col="variant").iloc[0]
n_extra = len(orders) - orders.order_id.nunique()
lines = [
    f"Coverage: {len(assign):,} exposed visitors over {len(planned_dates)} days; days with zero rows: "
    + ", ".join(f"{k} {v}" for k, v in missing_days.items()) + ".",
    (f"Duplicates: {n_extra} repeated order rows "
     f"(${float(dup_ids.groupby('order_id').revenue.first().sum()):,.2f}); copies "
     + ("are identical apart from the timestamp" if same_except_ts else "differ in more than the timestamp")
     + f", {gaps.min():.0f}-{gaps.max():.0f} s apart.") if n_extra else "Duplicates: none.",
    f"Assignment: {int((arms_per_visitor > 1).sum())} visitors in both arms.",
    (f"Orphans: {orph_s.visitor_id.nunique():,} visitors ({len(orph_s):,} sessions) have no assignment row; "
     f"browsers {sorted(orph_first.browser.unique())}, first seen {orph_first.date.min()} to {orph_first.date.max()}.")
    if has_orphans else "Orphans: none.",
    f"Possible bots: {int(bot_check.suspicious.sum())} visitors with >4 sessions or sessions <60 s apart and no purchase.",
    f"SRM overall: control share {srm_overall['observed_share_control']:.2%}, p = {srm_overall['p_value']:.2g}.",
    f"Worst cell: {worst_bw.browser_week}, {int(worst_bw.n_control):,} control vs {int(worst_bw.n_treatment):,} "
    f"treatment (p = {worst_bw.p_value:.2g}); treatment shortfall about "
    f"{int(worst_bw.n_control - worst_bw.n_treatment):,}; adding the {len(orph_in_cell):,} orphans in the loss cell "
    f"gives {n_cell_c:,} vs {n_cell_t + len(orph_in_cell):,} (p = {restored_split['p_value']:.2f}).",
    (f"Orphans vs logged treatment in the loss cell, first-session add-to-bag: {lost_check.iloc[0, 1]:.1%} vs "
     f"{lost_check.iloc[1, 1]:.1%} (p = {lost_z['p_value']:.2g}).") if lost_z else "Orphan comparison: not applicable.",
    "Balance p-values: " + ", ".join(f"{r['feature']} {r['p_value']:.2g}" for r in balance_results)
    + " (a browser imbalance here is the same SRM again).",
]
print("\\n".join("- " + line for line in lines))
""")

md("""
**Status.** Detection only. In plain language: one browser lost assignment logs during the first week. The shortfall is entirely in treatment,
which is consistent with lost treatment assignments (the lost visitors' arm is not recorded, so this is an inference). The visitors it lost
were mostly quick exits. Logged treatment visitors are therefore more engaged than a random half of the traffic, and a naive comparison
would flatter the treatment. Separately, a small number of orders were logged twice. How to handle the first problem is chosen in 3b.
Duplicates are removed by `order_id`, a routine decision.
""")

# =============================================================== Section 3b: treatment options
md("""
### 3b. Treatment options (prepared, chosen in Parameters)

**Pre-specification.** The handling rule (`LOSS_TREATMENT`) is chosen before looking at results under any option. Nothing in this notebook
before Section 4 compares outcomes between arms. Once the rule is fixed, Section 4 reports the chosen analysis as the result. The other
options are then shown only as sensitivity checks. They can show whether the conclusion depends on the handling, but they cannot replace
the chosen analysis after the fact.

In a live programme, the default fix for SRM is to find the bug, fix it, and run a fresh test. Filtering out an isolated window or segment,
or restoring logs, is a fallback when a rerun is too costly. Here the data are fixed, so we choose among the fallbacks.

Each option is a small function that returns the visitor-level analysis table, so the choice is one parameter,
`LOSS_TREATMENT`. Orders are deduplicated by `order_id`, keeping the first timestamp, when `DEDUPLICATE_ORDERS = True`.
The loss window comes from Section 3: `LOSS_BROWSER`, from day `LOSS_DAY_START` up to day `LOSS_DAY_END`
(not included), counted from launch.

| Option | What it does | Cost / risk |
|---|---|---|
| `as_logged` | Uses the assignment log as it is (the naive analysis). | Biased if the lost visitors differ from the rest. Shown only for comparison. |
| `drop_window_all` | Drops every visitor first exposed in the loss window, all browsers, both arms. | Removes the bias source but discards a whole calendar period (one week of a 4-week test). That can push n below what 80% power at the MDE needs; see `power_at_mde` in the comparison table. |
| `drop_window_browser` | Drops visitors of `LOSS_BROWSER` first exposed in the window, both arms. | Keeps more data, but the estimate excludes one browser for that period, so it is no longer the whole population. Valid only if the loss is confined to that cell. |
| `restore_from_sessions` | Treats `sessions.csv` as the exposure source of truth and adds back orphan visitors with a product view. | Needs each orphan's arm, which the CSVs do not record (see the assumption below). |
""")

code("""
def in_loss_window(df):
    return (df.browser == LOSS_BROWSER) & df.day.between(LOSS_DAY_START, LOSS_DAY_END - 1)

def as_logged(assign, sessions, orders, dedup=DEDUPLICATE_ORDERS):
    return visitor_table(assign, sessions, orders, dedup=dedup)

def drop_window_all(assign, sessions, orders, dedup=DEDUPLICATE_ORDERS):
    keep = ~assign.day.between(LOSS_DAY_START, LOSS_DAY_END - 1)
    return visitor_table(assign[keep], sessions, orders, dedup=dedup)

def drop_window_browser(assign, sessions, orders, dedup=DEDUPLICATE_ORDERS):
    return visitor_table(assign[~in_loss_window(assign)], sessions, orders, dedup=dedup)
""")

md("""
**Restoring orphans needs an arm assumption.** The CSVs do not say which arm an orphan saw. There are two ways to fill it in:
- `"hash"`: recompute the arm with the assignment service's deterministic hash (salt plus visitor ID, mapped to [0, 1), with
  values below 0.5 going to treatment). In a live test this would need the salt from the engineering team; here it would be a known simulation parameter, if supplied. It is checked first: it must reproduce 100% of the
  logged arms before we trust it for orphans.
- `"assume_treatment"`: assign every orphan to treatment. This is justified only if the loss affected treatment alone. The
  evidence is a treatment-only shortfall in the loss cell of about the same size as the orphan count. That is consistent with
  treatment loss, but it is an assumption, not a measurement.

Restored visitors get a proxy exposure time: the start of their first product-view session. The real exposure is logged about 2 minutes
after the session starts. The outcome window starts at that session either way, so the proxy changes nothing. Their device, browser and channel come
from that session. Their visitor type is unknown (left empty, and reported as "unknown" in subgroup tables).
""")

code("""
def hash_arm(visitor_id, salt, treatment_share=ALLOCATION):
    digest = hashlib.blake2b(f"{salt}:{visitor_id}".encode(), digest_size=8).digest()
    return "treatment" if int.from_bytes(digest, "big") / 2**64 < treatment_share else "control"

def check_hash(assign, salt):
    agree = (assign.visitor_id.map(lambda v: hash_arm(v, salt)) == assign.variant).mean()
    print(f"hash reproduces {agree:.2%} of logged arms")
    return agree == 1.0
""")

code("""
def restore_from_sessions(assign, sessions, orders, dedup=DEDUPLICATE_ORDERS, rule=ORPHAN_ARM_RULE):
    views = sessions[sessions.viewed_product & ~sessions.visitor_id.isin(assign.visitor_id)]
    first = views.sort_values("session_start_ts").groupby("visitor_id").first().reset_index()
    restored = first[["visitor_id", "device", "browser", "channel"]].copy()
    restored["first_exposure_ts"] = first.session_start_ts
    restored["visitor_type"] = np.nan
    if rule == "hash":
        if HASH_SALT is None or not check_hash(assign, HASH_SALT):
            raise ValueError("hash rule needs a salt that reproduces every logged arm")
        restored["variant"] = restored.visitor_id.map(lambda v: hash_arm(v, HASH_SALT))
    elif rule == "assume_treatment":
        restored["variant"] = "treatment"
    else:
        raise ValueError("set ORPHAN_ARM_RULE to 'hash' or 'assume_treatment'")
    restored["day"] = (restored.first_exposure_ts - start).dt.days
    full = pd.concat([assign[restored.columns.drop("day").tolist() + ["day"]], restored], ignore_index=True)
    return visitor_table(full, sessions, orders, dedup=dedup)

OPTIONS = {"as_logged": as_logged, "drop_window_all": drop_window_all,
           "drop_window_browser": drop_window_browser, "restore_from_sessions": restore_from_sessions}
""")

# =============================================================== Section 4
md("""
## 4. Analysis

The functions below are driven by the Parameters cell. They were written and reviewed before any outcome was compared by arm,
so the handling and the decision rule were fixed before results were seen.
""")

md("Per-arm summary of every metric, with the refund rate per order.")

code("""
def arm_summary(v):
    g = v.groupby("variant")
    out = pd.DataFrame({"visitors": g.size(), "added_to_bag": g.added_to_bag.sum(),
                        "converted": g.converted.sum(), "orders": g.orders.sum(),
                        "refunded_orders": g.refunded_orders.sum(), "revenue": g.revenue.sum()})
    out["add_to_bag_rate"] = out.added_to_bag / out.visitors
    out["conversion_rate"] = out.converted / out.visitors
    out["revenue_per_visitor"] = out.revenue / out.visitors
    out["aov"] = out.revenue / out.orders
    out["refund_rate"] = out.refunded_orders / out.orders
    return out.T
""")

md("""
Primary test: a pooled two-proportion z-test on add-to-bag per exposed visitor. It gives a Wald CI for the absolute
difference and a log-ratio CI for the relative lift.
""")

code("""
def prop_test(v, success_col):
    c, t = v[v.variant == "control"], v[v.variant == "treatment"]
    return ab.two_proportion_ztest(int(c[success_col].sum()), len(c), int(t[success_col].sum()), len(t), alpha=ALPHA)

def primary_test(v):
    return prop_test(v, "added_to_bag")
""")

md("""
Guardrails:
- Conversion uses the same z-test.
- Revenue per visitor uses Welch's t-test, plus a seeded percentile bootstrap because revenue is skewed.
- The refund rate uses a z-test on orders (refunded out of orders). Orders are slightly clustered within visitors, since a few
  buyers order twice. The order-level SE is therefore a little optimistic; the visitor-level delta method is the strict alternative.
""")

code("""
def refund_test(v):
    c, t = v[v.variant == "control"], v[v.variant == "treatment"]
    return ab.two_proportion_ztest(int(c.refunded_orders.sum()), int(c.orders.sum()),
                                   int(t.refunded_orders.sum()), int(t.orders.sum()), alpha=ALPHA)

def revenue_tests(v, bootstrap=True):
    y_c = v.loc[v.variant == "control", "revenue"].to_numpy()
    y_t = v.loc[v.variant == "treatment", "revenue"].to_numpy()
    welch = ab.welch_ttest_means(y_c, y_t, alpha=ALPHA)
    boot = ab.bootstrap_ci_diff_means(y_c, y_t, n_boot=N_BOOT, alpha=ALPHA, seed=BOOT_SEED) if bootstrap else None
    return welch, boot
""")

md("""
Guardrail decisions under the chosen rule. Every guardrail also reports the largest harm its 95% CI cannot rule out: the CI end on the
harmful side. This is absolute, plus relative to control for conversion and revenue, and in proportion units for the refund rate.
The refund-rate row is provisional until 30 days after the last order.
- `"no_significant_harm"` fails a guardrail only if its CI lies entirely on the harmful side of zero.
- `"non_inferiority"` passes a guardrail only if the CI rules out harm larger than the margin.
Relative margins are converted to absolute ones using the control mean.

Each guardrail is checked at two-sided 95%, so it has a one-sided 2.5% chance of a false block. With three guardrails, the chance that at least
one blocks falsely, when none is truly harmed, is about 1 - 0.975 cubed, roughly 7%, if they were independent. In practice it is lower, because
conversion and revenue are correlated. This was accepted as the price of protecting three outcomes.
""")

code("""
def guardrail_decisions(v):
    conv, refund = prop_test(v, "converted"), refund_test(v)
    welch, _ = revenue_tests(v, bootstrap=False)
    rows = [("conversion_rate", conv["diff_abs"], conv["ci_abs_low"], conv["ci_abs_high"], conv["p_control"], True),
            ("revenue_per_visitor", welch["diff"], welch["ci_low"], welch["ci_high"], welch["mean_control"], True),
            ("refund_rate", refund["diff_abs"], refund["ci_abs_low"], refund["ci_abs_high"], None, False)]
    out = []
    for name, d, lo, hi, control, higher_better in rows:
        if GUARDRAIL_RULE == "non_inferiority":
            margin = GUARDRAIL_MARGINS[name] * (control if control is not None else 1)
            ok = ab.non_inferiority_check(d, lo, margin, higher_is_better=higher_better, ci_high=hi)["non_inferior"]
        else:
            margin, ok = None, (hi >= 0) if higher_better else (lo <= 0)
        # Largest harm the CI cannot rule out: the CI end on the harmful side (0 if the whole CI is beneficial).
        harm = max(0.0, -lo) if higher_better else max(0.0, hi)
        out.append({"guardrail": name, "diff": d, "ci_low": lo, "ci_high": hi, "margin_abs": margin,
                    "pass": ok, "largest_harm_not_ruled_out": harm,
                    "as_relative": harm / control if control else None})
    return pd.DataFrame(out)
""")

md("""
Sensitivity checks, reported after the chosen analysis: the same estimates under every treatment option, plus the naive analysis without deduplication. If the
conclusion changes between rows, the data problem matters for the decision.
""")

code("""
def key_numbers(label, v):
    atb, conv, ref = primary_test(v), prop_test(v, "converted"), refund_test(v)
    welch, _ = revenue_tests(v, bootstrap=False)
    n_c, n_t = int((v.variant == "control").sum()), int((v.variant == "treatment").sum())
    return {"analysis": label, "n_control": n_c, "n_treatment": n_t,
            "srm_p": ab.srm_test(n_c, n_t)["p_value"],
            "power_at_mde": ab.power_two_proportions(base[PRIMARY_METRIC], MDE_RELATIVE, min(n_c, n_t), alpha=ALPHA),
            "atb_lift": atb["diff_rel"], "atb_ci_low": atb["ci_rel_low"], "atb_ci_high": atb["ci_rel_high"],
            "atb_p": atb["p_value"], "conv_lift": conv["diff_rel"], "conv_p": conv["p_value"],
            "rpv_diff": welch["diff"], "rpv_p": welch["p_value"], "refund_diff_pp": 100 * ref["diff_abs"]}

SENSITIVITY = [
    ("as logged, no dedup", lambda: as_logged(assign, sessions, orders, dedup=False)),
    ("as logged", lambda: as_logged(assign, sessions, orders)),
    ("drop_window_all", lambda: drop_window_all(assign, sessions, orders)),
    ("drop_window_browser", lambda: drop_window_browser(assign, sessions, orders)),
    ("restore_from_sessions (assumes orphans = treatment)",
     lambda: restore_from_sessions(assign, sessions, orders, rule="assume_treatment")),
]

def comparison_table():
    rows = [key_numbers(label, make()) for label, make in SENSITIVITY]
    table = pd.DataFrame(rows).set_index("analysis")
    table["chosen"] = [label.startswith(LOSS_TREATMENT) for label in table.index]
    return table
""")

md("""
Robustness, descriptive only: the primary effect by device and by visitor type. Each subgroup has fewer visitors, so the CIs are
wide. With several subgroups, one of them is likely to look "significant" by chance (at 5% each, about 1 in 20). These rows are
not tests of new hypotheses, and no decision rests on them. Under `restore_from_sessions` the restored visitors have no visitor type.
They appear as "unknown", and that level is treatment-only by construction, so the new and returning rows are not a clean split.
""")

code("""
def by_segment(v, col):
    rows = []
    for level, part in v.assign(**{col: v[col].fillna("unknown")}).groupby(col):
        if part.variant.nunique() < 2:
            rows.append({col: level, "visitors": len(part), "note": "one arm only, no comparison"})
            continue
        r = primary_test(part)
        rows.append({col: level, "visitors": len(part), "atb_control": r["p_control"],
                     "atb_treatment": r["p_treatment"], "lift": r["diff_rel"],
                     "lift_ci_low": r["ci_rel_low"], "lift_ci_high": r["ci_rel_high"]})
    return pd.DataFrame(rows)
""")

md("""
### 4.1 Results under the chosen handling

The chosen handling is `LOSS_TREATMENT`, fixed before any outcome was compared. The cells below run only when `READY` is true.
""")

code("""
assert READY, "set the open decisions in Parameters first"
v = OPTIONS[LOSS_TREATMENT](assign, sessions, orders)
LOSS_TREATMENT, len(v)
""")

md("Re-check SRM on the analysis table: after the handling, the split should again be consistent with 50/50.")

code("""
n_c, n_t = int((v.variant == "control").sum()), int((v.variant == "treatment").sum())
pd.Series(ab.srm_test(n_c, n_t, threshold=SRM_THRESHOLD))
""")

md("Per-arm summary of every metric. Rates are per exposed visitor, except the refund rate, which is per order.")

code("""
arm_summary(v)
""")

md("""
Primary test: add-to-bag rate per exposed visitor. A pooled z-test, a Wald CI for the absolute difference, and a log-ratio CI for the
relative lift.
""")

code("""
prim = primary_test(v)
pd.Series({"add_to_bag_control": f"{prim['p_control']:.2%}", "add_to_bag_treatment": f"{prim['p_treatment']:.2%}",
           "absolute_diff_pp": f"{100 * prim['diff_abs']:+.2f}",
           "absolute_95ci_pp": f"[{100 * prim['ci_abs_low']:+.2f}, {100 * prim['ci_abs_high']:+.2f}]",
           "relative_lift": f"{prim['diff_rel']:+.1%}",
           "relative_95ci": f"[{prim['ci_rel_low']:+.1%}, {prim['ci_rel_high']:+.1%}]",
           "z": f"{prim['z']:.3f}", "p_value": f"{prim['p_value']:.3f}"})
""")

code("""
significant = prim["p_value"] < ALPHA
mde_in_ci = prim["ci_rel_low"] <= MDE_RELATIVE <= prim["ci_rel_high"]
print(f"Add-to-bag lift {prim['diff_rel']:+.1%} (95% CI {prim['ci_rel_low']:+.1%} to {prim['ci_rel_high']:+.1%}), "
      f"p = {prim['p_value']:.3f}: {'statistically significant' if significant else 'not statistically significant'} "
      f"at alpha {ALPHA}; the pre-set MDE of {MDE_RELATIVE:.0%} is "
      f"{'inside' if mde_in_ci else 'outside'} the CI, and so is 0." if (prim['ci_rel_low'] <= 0 <= prim['ci_rel_high'])
      else f"Add-to-bag lift {prim['diff_rel']:+.1%} (95% CI {prim['ci_rel_low']:+.1%} to {prim['ci_rel_high']:+.1%}), "
      f"p = {prim['p_value']:.3f}; the pre-set MDE of {MDE_RELATIVE:.0%} is {'inside' if mde_in_ci else 'outside'} the CI.")
""")

md("""
Guardrails under the "no significant harm" rule. `pass` means no harm was detected. `largest_harm_not_ruled_out` is the CI end on the
harmful side, and `as_relative` divides it by the control value. The refund rate is provisional until 30 days after the last order.
""")

code("""
conv, ref = prop_test(v, "converted"), refund_test(v)
welch, boot = revenue_tests(v)
c, t = v[v.variant == "control"], v[v.variant == "treatment"]
def usd(x):
    return f"{'-' if x < 0 else '+'}${abs(x):.3f}"

pd.DataFrame({
    "control": [f"{conv['p_control']:.2%}", f"${welch['mean_control']:.3f}",
                f"{int(c.refunded_orders.sum())}/{int(c.orders.sum())} = {ref['p_control']:.2%}"],
    "treatment": [f"{conv['p_treatment']:.2%}", f"${welch['mean_treatment']:.3f}",
                  f"{int(t.refunded_orders.sum())}/{int(t.orders.sum())} = {ref['p_treatment']:.2%}"],
    "difference": [f"{conv['diff_rel']:+.1%} rel", usd(welch['diff']), f"{100 * ref['diff_abs']:+.2f} pp"],
    "95% CI": [f"[{conv['ci_rel_low']:+.1%}, {conv['ci_rel_high']:+.1%}] rel",
               f"[{usd(welch['ci_low'])}, {usd(welch['ci_high'])}] (Welch)",
               f"[{100 * ref['ci_abs_low']:+.2f}, {100 * ref['ci_abs_high']:+.2f}] pp"],
    "p_value": [f"{conv['p_value']:.3f}", f"{welch['p_value']:.3f}", f"{ref['p_value']:.3f}"],
}, index=["conversion_rate", "revenue_per_visitor", "refund_rate (follow-up)"])
""")

code("""
guard = guardrail_decisions(v)
guard
""")

md("Revenue is skewed, so the Welch CI is cross-checked with a seeded percentile bootstrap.")

code("""
pd.DataFrame({"welch": welch, "bootstrap": boot}).T[["diff", "ci_low", "ci_high"]]
""")

md("""
### 4.2 Sensitivity checks (not the result)

These are the same estimates under every handling option. The chosen option is flagged. The restore row assumes that every orphan
was a treatment visitor. That is an assumption, not a measurement. If the reading differs between rows, the data problem matters.
`power_at_mde` uses the smaller arm's n.
""")

code("""
sens = comparison_table()
sens.style.format({"srm_p": "{:.2g}", "power_at_mde": "{:.1%}", "atb_lift": "{:+.1%}", "atb_ci_low": "{:+.1%}",
                   "atb_ci_high": "{:+.1%}", "atb_p": "{:.3f}", "conv_lift": "{:+.1%}", "conv_p": "{:.3f}",
                   "rpv_diff": "{:+.3f}", "rpv_p": "{:.3f}", "refund_diff_pp": "{:+.2f}",
                   "n_control": "{:,}", "n_treatment": "{:,}"})
""")

md("Relative lift in add-to-bag with its 95% CI under each handling option. The chosen option is highlighted, and the dashed line marks the pre-set MDE.")

code("""
fig, ax = plt.subplots(figsize=(9, 3.8))
y = np.arange(len(sens))[::-1]
for yi, (label, row) in zip(y, sens.iterrows()):
    colour = "tab:blue" if row.chosen else "grey"
    ax.errorbar(100 * row.atb_lift, yi, xerr=[[100 * (row.atb_lift - row.atb_ci_low)],
                [100 * (row.atb_ci_high - row.atb_lift)]], fmt="o", color=colour, capsize=4,
                lw=2.5 if row.chosen else 1.2)
ax.axvline(0, color="black", lw=0.8)
ax.axvline(100 * MDE_RELATIVE, color="tab:red", ls="--", lw=1, label=f"MDE {MDE_RELATIVE:.0%}")
ax.set_yticks(y)
ax.set_yticklabels([l + ("  [chosen]" if c else "") for l, c in zip(sens.index, sens.chosen)])
ax.set_xlabel("Relative lift in add-to-bag rate (%), 95% CI")
ax.grid(axis="x", alpha=0.3)
ax.set_title("Add-to-bag lift by handling option (sensitivity)")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
plt.tight_layout()
plt.show()
""")

md("""
### 4.3 Descriptive segments (no decisions)

The primary effect by device and by visitor type. Subgroups are smaller, so the CIs are wide. Across several subgroups, one is likely
to look "significant" by chance (at 5% each, about 1 in 20). These are not tests of new hypotheses.
""")

code("""
by_segment(v, "device").style.hide(axis="index").format({"atb_control": "{:.2%}", "atb_treatment": "{:.2%}", "lift": "{:+.1%}",
                                      "lift_ci_low": "{:+.1%}", "lift_ci_high": "{:+.1%}", "visitors": "{:,}"})
""")

code("""
by_segment(v, "visitor_type").style.hide(axis="index").format({"atb_control": "{:.2%}", "atb_treatment": "{:.2%}", "lift": "{:+.1%}",
                                            "lift_ci_low": "{:+.1%}", "lift_ci_high": "{:+.1%}", "visitors": "{:,}"})
""")

md("""
## 5. Reading the result

This section describes what the numbers show and do not show. It makes no ship or no-ship recommendation; that decision is the user's.
The sentences are generated from the results above.
""")

code("""
naive = sens.loc["as logged"]
chosen = sens[sens.chosen].iloc[0]
abs_ci = (100 * prim["ci_abs_low"], 100 * prim["ci_abs_high"])
reading = [
    f"Statistical significance: the add-to-bag lift is {prim['diff_rel']:+.1%} with p = {prim['p_value']:.3f}. "
    + ("That is below" if prim["p_value"] < ALPHA else "That is above") + f" the pre-set alpha of {ALPHA}, so the test "
    + ("does" if prim["p_value"] < ALPHA else "does not") + " reject 'no difference'.",
    f"Practical significance: the 95% CI for the relative lift runs from {prim['ci_rel_low']:+.1%} to "
    f"{prim['ci_rel_high']:+.1%} (absolute {abs_ci[0]:+.2f} to {abs_ci[1]:+.2f} pp). The pre-set MDE of {MDE_RELATIVE:.0%} is "
    + ("inside" if prim["ci_rel_low"] <= MDE_RELATIVE <= prim["ci_rel_high"] else "outside") + " the CI, and zero is "
    + ("inside" if prim["ci_rel_low"] <= 0 <= prim["ci_rel_high"] else "outside") + " it. So the data are compatible with "
    "every value in that range.",
    f"What 'not significant' does not mean: it is not evidence of no effect. At the analysed n the test had "
    f"{chosen.power_at_mde:.0%} power for a true {MDE_RELATIVE:.0%} lift. The CI also includes lifts well below "
    f"{MDE_RELATIVE:.0%}, which this design was not sized to detect reliably.",
    "Guardrails: " + "; ".join(
        f"{r.guardrail} {'passes (no harm detected)' if r['pass'] else 'BLOCKS (significant harm)'}, largest harm not ruled out "
        + (f"{r.as_relative:.1%} relative" if pd.notna(r.as_relative) else f"{100 * r.largest_harm_not_ruled_out:.1f} pp")
        for _, r in guard.iterrows()) + ". Passing is not the same as showing no harm.",
    f"Direction of the guardrail estimates: conversion {conv['diff_rel']:+.1%} relative (p = {conv['p_value']:.3f}) and revenue per "
    f"visitor {welch['diff']:+.3f} USD (p = {welch['p_value']:.3f}). Neither is significant, and neither CI rules out a harm of the "
    f"size shown above. Their direction is "
    + ("the same" if (sens.conv_lift < 0).all() == (conv['diff_rel'] < 0) and (sens.rpv_diff < 0).all() == (welch['diff'] < 0)
       else "not the same") + " under every handling option in the sensitivity table.",
    f"Sensitivity: {int((sens.atb_p < ALPHA).sum())} of {len(sens)} handling options give p < {ALPHA} for add-to-bag: "
    + ", ".join(sens.index[sens.atb_p < ALPHA]) + ". These are the analyses that keep the biased assignment log.",
    f"The naive analysis (as logged) would have reported a lift of {naive.atb_lift:+.1%} (CI {naive.atb_ci_low:+.1%} to "
    f"{naive.atb_ci_high:+.1%}, p = {naive.atb_p:.3f}). That is biased upward. The visitors missing from the log were "
    f"{LOSS_BROWSER} visitors from the loss window, mostly quick exits (Section 3), and the shortfall is consistent with treatment-arm "
    f"loss. So the logged treatment visitors were more engaged than a random half of traffic. Its SRM p-value is {naive.srm_p:.2g}, "
    f"compared with {chosen.srm_p:.2f} after the chosen handling.",
    f"The chosen handling excludes {LOSS_BROWSER} visitors first exposed in the loss window from both arms "
    f"({len(assign) - len(v):,} logged visitors, {(len(assign) - len(v)) / len(assign):.1%} of the log). The estimate therefore "
    "describes all exposed visitors except that cell. That is a narrower population, but it is free of the between-arm bias, "
    "provided the logging loss was confined to that cell (Section 3 found no SRM elsewhere).",
]
print("\\n\\n".join("- " + r for r in reading))
""")

md("""
## 6. Decision

Recorded after Section 4 was read. The numbers are copied from the Section 4 output above.

**Decision.** The delivery and returns block is not launched, and the test is closed. The idea will not be rerun, and the
testing slot goes to a different idea.

**Basis.**
- The pre-set rule required a statistically significant lift in add-to-bag rate. The result was +4.1% relative
  (95% CI -2.3% to +11.0%), p = 0.213.
- No guardrail was significantly worse. However, the purchase conversion and revenue per visitor estimates were negative
  under every handling option in the sensitivity table.
- A rerun would take the single testing slot for at least 4 more weeks (6 weeks to detect a 7.5% lift, Section 2).

**What this decision does not claim.**
- The test does not show that the block has no effect. A lift of up to about 11% is still inside the interval.
- This is a prioritisation decision under uncertainty. The risk accepted is discarding a change that works (a false negative).

**Follow-ups, whatever the decision.**
1. Fix the exposure logging before the next test, and add an automatic split (SRM) check from day 1.
2. Deduplicate orders by order ID in the reporting pipeline.
3. Check the 30-day refund rate once the refund window closes.
""")


def build(path, smoke_dir=None):
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.from_dict(c) for c in cells]
    if smoke_dir:
        # Smoke test only: point at a separate dataset and exercise the restore path.
        p = nb["cells"][2]
        p["source"] = (p["source"]
                       .replace('DATA_DIR = "data"', f'DATA_DIR = "{smoke_dir}"')
                       .replace('LOSS_TREATMENT = "drop_window_browser"', 'LOSS_TREATMENT = "restore_from_sessions"')
                       .replace('ORPHAN_ARM_RULE = None ', 'ORPHAN_ARM_RULE = "assume_treatment" '))
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, path)
    print(f"wrote {path} ({len(cells)} cells)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        build(Path(sys.argv[2]) / "smoke.ipynb", smoke_dir=sys.argv[2])
    else:
        build(ROOT / "ab_test_analysis.ipynb")
