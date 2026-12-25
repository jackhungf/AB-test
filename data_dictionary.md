# Product-page experiment data dictionary

**All data are simulated. No real customers exist.** The assignment event occurs at the first product page view, not at website entry. The first retained session starts two minutes before that event and must be included. Earlier sessions and visitors who never view a product are excluded.

## Joining the tables

Within each period, join assignments to sessions and orders by `visitor_id`. A visitor may have several sessions and orders. Match an order to its session on `session_id` and check that the visitor IDs agree. Pre-period IDs are separate from experiment IDs. Timestamps are local store time without a time zone.

Check for sessions and orders without assignments and repeated `order_id` values before analysis. Count each order once, then aggregate sessions and orders separately by visitor before left-joining them to assignments. Count visitors who added at least once or purchased at least once, and include zero revenue for nonbuyers. The 30-day refund rate uses unique orders as its denominator.

## assignments.csv

One row per logged exposed visitor. The same variant applies to all later visits.

| Column | Type | Meaning | Example |
|---|---|---|---|
| visitor_id | string | Unique visitor key | E00000254 |
| variant | string | Assigned version: control or treatment | control |
| first_exposure_ts | timestamp | First product page view | 2025-09-01 20:51:36 |
| device | string | Mobile, desktop or tablet | mobile |
| browser | string | Browser at exposure | Firefox |
| channel | string | Acquisition channel | paid social |
| visitor_type | string | New or previously known to the store | returning |

## sessions.csv

One row per recorded session, including the first exposed visit and subsequent visits.

| Column | Type | Meaning | Example |
|---|---|---|---|
| session_id | string | Unique session key | ES000000254 |
| visitor_id | string | Visitor key | E00000254 |
| session_start_ts | timestamp | Session start | 2025-09-01 20:49:36 |
| device | string | Device category | mobile |
| browser | string | Browser used | Firefox |
| channel | string | Acquisition channel | paid social |
| viewed_product | boolean | Viewed a product this session | True |
| added_to_bag | boolean | Added an item this session | True |
| began_checkout | boolean | Started checkout this session | True |
| purchased | boolean | Placed an order this session | True |

## orders.csv

One row per logged order event. A repeated confirmation may have the same order ID and a later timestamp.

| Column | Type | Meaning | Example |
|---|---|---|---|
| order_id | string | Identifier of the underlying purchase | EO0000000 |
| visitor_id | string | Buyer key | E00000254 |
| session_id | string | Purchasing session key | ES000000254 |
| order_ts | timestamp | Order confirmation event time | 2025-09-01 21:14:40 |
| revenue | decimal | USD after discounts, before refunds | 217.40 |
| units | integer | Items ordered | 2 |
| discount_code_used | boolean | Used a discount code | True |
| refunded_within_30d | boolean | Refunded within 30 days, with full follow-up | False |

## pre_assignments.csv

One row per visitor who viewed a product in the eight-week baseline. There was no randomisation or variant.

| Column | Type | Meaning | Example |
|---|---|---|---|
| visitor_id | string | Unique baseline visitor key | P00000074 |
| first_exposure_ts | timestamp | First product page view | 2025-07-07 18:45:49 |
| device | string | Device category | desktop |
| browser | string | Browser at first product view | Chrome |
| channel | string | Acquisition channel | organic |
| visitor_type | string | New or previously known to the store | returning |

## pre_sessions.csv

One row per baseline session from the first product-view session onward.

| Column | Type | Meaning | Example |
|---|---|---|---|
| session_id | string | Unique baseline session key | PS000000074 |
| visitor_id | string | Baseline visitor key | P00000074 |
| session_start_ts | timestamp | Session start | 2025-07-07 18:43:49 |
| device | string | Device category | desktop |
| browser | string | Browser used | Chrome |
| channel | string | Acquisition channel | organic |
| viewed_product | boolean | Viewed a product this session | True |
| added_to_bag | boolean | Added an item this session | True |
| began_checkout | boolean | Started checkout this session | True |
| purchased | boolean | Placed an order this session | True |

## pre_orders.csv

One row per baseline purchase.

| Column | Type | Meaning | Example |
|---|---|---|---|
| order_id | string | Unique baseline purchase key | PO0000000 |
| visitor_id | string | Baseline buyer key | P00000074 |
| session_id | string | Purchasing session key | PS000000074 |
| order_ts | timestamp | Order confirmation event time | 2025-07-07 19:04:24 |
| revenue | decimal | USD after discounts, before refunds | 157.76 |
| units | integer | Items ordered | 4 |
| discount_code_used | boolean | Used a discount code | False |
| refunded_within_30d | boolean | Refunded within 30 days, with full follow-up | False |
