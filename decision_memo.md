# Decision memo: product-page delivery and returns block

**To:** Head of E-commerce, Fen & Marlowe
**From:** Jack H, data analyst
**Test period:** 1 to 28 September 2025 (4 weeks, as planned)

*Portfolio exercise. Fen & Marlowe is a fictional brand and all data are simulated. No real company, customers or business results are involved.*

## Recommendation

Do not launch the delivery and returns block. Close this test and give the next testing slot to a different idea.

## What we tested

Half of the visitors who opened a product page saw a new block under "Add to bag" showing an estimated delivery date, free 30-day returns and a gift box. The other half saw the current page. We agreed in advance to launch only if the block clearly raised the share of visitors who add an item to their bag.

## What we found

| Measure | Current page | With block | Verdict |
|---|---|---|---|
| Visitors who added to bag | 14.1% | 14.7% | Difference is within normal chance variation |
| Visitors who made a purchase | 2.9% | 2.6% | Slightly lower; not a clear change |
| Revenue per visitor | $4.74 | $4.10 | Slightly lower; not a clear change |
| Share of orders refunded so far | 10.6% | 9.4% | No clear change; final figure due 30 days after the last order |

Based on 22,283 visitors who opened a product page.

## Why not launch

1. **The block did not pass the test we set.** The rise in add-to-bag is small enough to be chance. The true add-to-bag rate with the block could be anywhere from about 13.8% to 15.7%, against 14.1% today.
2. **There is no sign of more sales.** Purchases and revenue were both a little lower with the block. Neither fall is large enough to be sure of, but nothing points the right way.
3. **A second run is expensive.** We can run one test at a time. Repeating this one would take at least four more weeks, and six to pick up a smaller effect.

This test does not prove the block is useless. We are choosing to spend the next slot on an idea with more potential, and we accept the risk that this one would have worked.

## A data problem you should know about

Read straight from the tracking log, this test looks like a 9% win. That figure is wrong. In week 1 our tracking failed to record 517 Safari visitors, nearly all of whom left quickly. The pattern points to the new block delaying the tracking, so the missing visitors came from the group that saw it. Losing them made the block look better than it was. We removed week-1 Safari visitors from both groups. Two other ways of correcting the problem gave the same conclusion. We also removed 14 orders that were recorded twice ($2,141).

## Next steps

1. Fix the tracking delay before the next test, and check the split between groups daily from day 1.
2. Remove repeated orders by order number in regular reporting.
3. Confirm the refund rate once the 30-day window closes.
