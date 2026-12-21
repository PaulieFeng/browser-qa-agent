# Evaluation report

Model(s): claude-haiku-5-5  
Configuration: `claude-haiku-5-5 · prompt da5784` (use --all for every run)  
Runs: 12 with seeded bugs, 12 on the bug-free shop

| Metric | Value |
|---|---|
| Seeded bugs detected | 24/24 (100%) |
| Logic bugs detected (no error signal, model only) | 18/18 (100%) |
| Clean runs with a false alarm | 0/12 (0%) |
| Unmatched reports in buggy runs | 0 |
| Average LLM requests per run | 4.4 |
| Average browser actions per run | 7.5 |
| Average tokens per run (in + out) | 12,004 |
| Average cost per run | $0.0006 |

## Configurations compared

| Model · prompt | Runs | Bugs detected | Logic bugs (model only) | Clean runs with false alarm | LLM requests / run | Cost / run |
|---|---|---|---|---|---|---|
| `claude-haiku-5-5 · prompt v1` | 25 | 25/26 (96%) | 18/19 (95%) | 0/12 (0%) | 4.0 | $0.0006 |
| `claude-haiku-5-5 · prompt da5784` | 24 | 24/24 (100%) | 18/18 (100%) | 0/12 (0%) | 4.4 | $0.0006 |

## Per bug

| Bug | Description | Detected | By model | Listener only |
|---|---|---|---|---|
| `total` | Adding the same item twice raises the quantity but not the total | 3/3 (100%) | 3 | 0 |
| `coupon_crash` | An unknown coupon code throws a TypeError and shows no message | 3/3 (100%) | 3 | 0 |
| `order_501` | Placing an order POSTs to a missing endpoint (HTTP 501) but the page still says 'Order placed!' | 3/3 (100%) | 3 | 0 |
| `coupon_rate` | Coupon HELLO takes 1% off although the page promises 10% | 3/3 (100%) | 3 | 0 |
| `remove_noop` | The Remove button in the cart does nothing | 3/3 (100%) | 3 | 0 |
| `coffee_price` | Coffee is listed at $4.00 but adds $5.00 to the total | 3/3 (100%) | 3 | 0 |
| `empty_checkout` | An order can be placed with an empty cart | 3/3 (100%) | 3 | 0 |
| `email_validation` | An invalid email address such as 'not-an-email' is accepted at checkout | 3/3 (100%) | 3 | 0 |

A bug counts as detected when a report in that run matches the bug's pattern in `evals/suite.json`. A false alarm is any report in a run on the bug-free shop.
