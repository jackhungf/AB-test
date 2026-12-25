# Synthetic storefront simulator

Run `python src/simulate.py --days 28 --outdir data` from the project root (Python 3.9+, NumPy, pandas). Both options show their defaults. Use `--clean --outdir data_clean` to export defect-free CSVs separately. Each run overwrites the answer key at `private/truth.json`. Analyse only the six CSVs. Run tests with `python -m pytest tests/test_simulate.py`.

## Product-page scenario

The treatment adds delivery date, free returns and gift box information under Add to bag. Use `run = simulate(product_page_scenario(experiment_days=28))` and `run.write_csvs(folder)`. For a matched audit use `clean=True` in the constructor, keeping seed and duration fixed. Changing duration regenerates the cohort, not just the extra days.

- **Population:** Both periods start each visitor's observation at their first product view. Include that whole session even though it starts two minutes before exposure. Count each visitor once per metric, including nonbuyers at zero revenue.
- **Overrides:** `qualifying_event="viewed_product"`, `step_lifts={"added_to_bag": 0.09, "began_checkout": -0.03}`. More marginal shoppers add, but fewer of those adding advance. The answer key compares the same exposed visitors under all-control and all-treatment using identical draws, not the observed arm difference.
- **Defects:** Safari treatment days 0–6: `srm_loss_rate_quick_exit=0.45` without a bag addition in the first exposed session, `srm_loss_rate_engaged=0.02` otherwise. Sessions and orders survive. `duplicate_rate=0.02`; no bots or outage. Clean mode disables all defects.

## Assumptions and defaults

These are design choices for a fictional shop, not observed sales. See [benchmark notes](benchmarks.md) for the rationale behind the traffic and funnel targets. Defaults intentionally use a milder device gap and a separate tablet category.

| SimConfig fields with defaults | Interpretation |
|---|---|
| `seed=42`, `salt="storefront-01"`, `treatment_share=0.5` | Seed controls simulation. Hash salt plus visitor ID into [0, 1); values below the share receive treatment. |
| `experiment_start="2025-09-01"`, `pre_days=56`, `experiment_days=28` | Local dates. The independent pre-period ends the day before launch. |
| `visitors_per_day=1530`, `traffic_noise=0.05`, `weekday_weights=(0.95,0.93,0.95,0.98,1.02,1.10,1.07)` | Daily first arrivals, log-scale noise and Monday-to-Sunday weights, with Poisson sampling. |
| `device_mix=(0.68,0.29,0.03)`, `channel_mix=(0.40,0.30,0.10,0.20)`, `returning_share=0.51` | Mobile, desktop, tablet; organic, paid social, email, direct. Returning means known before this period. |
| `returning_multiplier=1.7`, `channel_multipliers=(1.0,0.85,1.20,1.05)` | Relative cart propensity by visitor history and channel, normalised to preserve the blended cart rate. |
| `session_count_probs=(0.70,0.19,0.08,0.03)`, `max_revisit_gap_days=3` | Probabilities of 1–4 planned visits; gaps uniformly 1–3 days. Exclude visits beyond period end. |
| `funnel_by_device=((0.485,0.117,0.38,0.46),(0.54,0.125,0.385,0.485),(0.50,0.12,0.38,0.47))` | Rows follow device order. Conditional session probabilities: viewed_product, added_to_bag, began_checkout, purchased. Desktop has about 1.3 times mobile's purchase probability. |
| `target_conversion=0.015` | Scale checkout completion per period so expected untreated visitor conversion before trigger filtering is 1.5%. With session chance p and n visits the buyer chance is 1 − (1 − p)ⁿ. |
| `qualifying_event="any_session"`, `step_lifts={"purchased": 0.10}` | Expose at first session or first occurrence of a nonpurchase funnel step. Keep that session and later ones. Each downstream probability is multiplied by 1 + its lift. Use an empty mapping for no lift. |
| `mean_order_value=160.0`, `value_multipliers=(1.0,1.15,1.0)`, `log_value_sd=0.68`, `order_floor=40.0`, `order_cap=900.0`, `order_value_lift=0.0` | Blended USD mean, relative device means and log spread above the floor. Apply lift before clipping to bounds. Revenue is after discounts, before refunds. |
| `unit_probs=(0.72,0.22,0.05,0.01)`, `discount_rate=0.22`, `refund_rate=0.09`, `refund_rate_lift=0.0` | Probabilities for 1–4 items, discount and 30-day refund flags. Treatment multiplies refund probability per order by 1 + lift. Full 30-day follow-up. |
| `device_multipliers=(1.0,1.0,1.0)`, `novelty_half_life_days=None` | Scale all lifts by device, optionally halving them every specified number of calendar days since launch. |

## Optional defects and diagnostic clues

All are off by default and affect experiment logs only. Day indices start at zero. Tables are assignments, sessions and orders plus their `pre_` equivalents without variant.

| SimConfig fields with defaults | What to check |
|---|---|
| `srm_loss_rate=0.0`, `srm_browser="Safari"`, `srm_start_day=0`, `srm_days=7` | Probability of losing treatment assignment logs in the browser/window. Compare splits by browser and date. Look for visitors with sessions but no assignment. |
| `srm_loss_rate_bounced=None`, `srm_loss_rate_quick_exit=None`, `srm_loss_rate_engaged=None` | Override the common loss rate for no product view (bounce) or no cart addition (quick exit) in the first observed visit. Use one definition; engaged means its complement. |
| `duplicate_rate=0.0` | Probability of repeating an order ID and amount 3–120 seconds later. Deduplicate by ID, not whole row. |
| `bot_visitors=0`, `bot_sessions=80`, `bot_treatment_share=None` | Overnight bursts four seconds apart, few browser strings, zero purchases. Optionally sample hashed IDs to hit a specific treatment fraction. |
| `outage_start_day=None`, `outage_days=1` | Set a start day to drop session logs across both arms. Compare missing dates with continuing assignments and orders. |
