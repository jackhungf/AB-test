**Personal portfolio project using simulated data for a fictional brand. No real company, customers or business impact are involved.**

# Fen & Marlowe: product-page A/B test

## Question

Would showing an estimated delivery date, free 30-day returns and gift-box information below the Add to bag button encourage more visitors to add an item? The raw logs suggested a win, but the result was inconclusive after correcting for missing assignments.

## Design

- **Unit and population:** Randomise cookie-based visitors 50/50 at their first product page view. Count outcomes from that session through the end of the test.
- **Primary metric:** Percentage of exposed visitors who add to bag at least once.
- **Guardrails:** Purchase conversion, revenue per exposed visitor (including zeros) and 30-day refunds per order. Block only on statistically significant harm.
- **Plan:** Four fixed weeks, two-sided α = 0.05, 80% power and a 10% relative minimum detectable effect (MDE). The eight-week baseline implied 9,829 visitors per arm.

## Data

I calibrated the simulation to public benchmarks. [Littledata](https://www.littledata.io/benchmarks/jewelry) reports a 5.9% median session add-to-cart rate and 67% mobile traffic for Shopify jewellery and accessories stores. [StoreInspect](https://storeinspect.com/blog/how-much-do-shopify-stores-make) reports an estimated 50,000–200,000 traffic tier, which informed the choice of about 60,000 sessions per four weeks.

I deliberately introduced two defects: delayed Safari tracking missed 517 treatment assignments in week one, mostly quick exits, and confirmation reloads duplicated 14 order rows, double-counting $2,140.70.

## Method

I checked sample ratio mismatch (SRM), unmatched visitor IDs, duplicate orders and daily coverage before comparing outcomes. I chose to exclude Safari visitors first exposed in days 0–6 from **both** arms and kept the earliest record per order ID. I used two-sided proportion z-tests for rates and Welch’s t-test for revenue, with a seeded visitor bootstrap as a cross-check.

## Result

The raw split failed the SRM check (p = 0.00002). After the exclusion, 11,191 control and 11,092 treatment visitors remained (SRM p = 0.51).

| Metric | Control | Treatment | Change (95% CI) | p |
|---|---:|---:|---:|---:|
| Add to bag, raw log | 14.03% | 15.32% | +9.2% (+2.8% to +16.0%) | 0.004 |
| **Add to bag, corrected** | **14.14%** | **14.72%** | **+4.1% (−2.3% to +11.0%)** | **0.213** |
| Purchase conversion | 2.85% | 2.58% | −9.5% (−22.7% to +5.9%) | 0.211 |
| Revenue per visitor | $4.74 | $4.10 | −$0.65 (−$1.46 to +$0.17) | 0.121 |
| 30-day refund rate | 10.6% | 9.4% | −1.18 pp (−5.97 to +3.60 pp) | 0.63 |

The corrected primary interval includes both zero and the 10% MDE. Excluding all of week one gave +1.8% (p = 0.61); restoring unmatched visitors as treatment gave +5.5% (p = 0.085). No guardrail showed significant harm.

## Recommendation

**Do not launch the block. Close this test and use the next slot for a different idea.** The pre-set rule required a significant add-to-bag lift. The corrected estimate was +4.1% (95% CI −2.3% to +11.0%, p = 0.213). No guardrail worsened significantly, but purchase conversion and revenue per visitor were lower in treatment under every handling option.

A rerun would occupy the only testing slot for at least four more weeks. Closing the test accepts the risk of a false negative: the data do not show that the block has no effect, and a lift of about 11% remains plausible.

## Limits

I set the simulated effects and used one random draw without tuning the seed. This cannot validate the idea in a real store. I built the defects, so detection was not blind, but I chose the handling rule before seeing arm-level results.

The estimate applies only to retained product-page visitors. Cookies can split one shopper across devices. Adding to bag is a proxy, and the guardrails lack power to rule out meaningful harm. In a live test, refunds need 30 days of follow-up after the last order.

## What the simulator's answer key shows

This is a retrospective check. The notebook never reads `private/truth.json`. I increased the chance of adding to bag by 9% and decreased the chance of starting checkout after adding by 3%, with no direct effect on order value or refund probability. Comparing the same exposed visitors under both versions gave true relative lifts of **8.7% in add-to-bag rate and 4.0% in purchase conversion**.

The corrected analysis missed a real effect smaller than the 10% MDE. With about 11,100 visitors per arm, power for an 8.7% lift was about 74%, so roughly one in four such tests would miss it. The raw estimate of +9.2% came close by coincidence: bias and random variation partly cancelled out. Its confidence interval and p-value still came from a biased sample.

## How to run

From the repository root with Python 3.14 (tested on 3.14.8), run the following in Bash. Regeneration overwrites the CSVs, answer key and notebook.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/simulate.py --days 28
python -m pytest -q
python src/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace ab_test_analysis.ipynb
```

## Repository layout

- [Decision memo](decision_memo.md): recommendation, trade-offs and accepted risk.
- [Analysis notebook](ab_test_analysis.ipynb): design, diagnostics, results and sensitivity checks.
- [Data dictionary](data_dictionary.md): grain and joins for the six CSVs in `data/`.
- `src/`: simulator, statistical functions and notebook builder. `tests/`: automated checks. `notes/`: assumptions and methods.
- `private/truth.json`: simulator answer key, generated locally and never read by the notebook.
