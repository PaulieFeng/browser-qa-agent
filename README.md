# AI Browser QA Agent

An LLM agent that tests a website the way a user would. You give it a URL and a goal in plain
English ("add a croissant to the cart and check out"). An LLM (Gemini or Claude) decides each
step through function calling, Playwright performs it in a real browser, and the agent writes a bug report plus a Playwright test that
reproduces what it found.

> Status: in progress. The agent loop, error listeners, reports, replay export and the
> evaluation harness work and are tested. Evaluation results are being collected (see below).

## How it works

```
          goal + page snapshot
  ┌──────────────────────────────────┐
  │                                  ▼
Browser (Playwright)            Planner (Gemini or Claude tool use)
  ▲   observe / act                  │  navigate · click · type_text
  └──────────────────────────────────┘  report_bug · finish
        listeners: JS errors, failed and 4xx/5xx requests
                         │
                         ▼
          report.md · screenshots/ · steps.json · replay_test.py
```

1. **Observe.** The page is turned into compact text: URL, visible text, and a numbered list of
   interactive elements. The model refers to elements by number, never by raw HTML.
2. **Plan.** The model gets the goal and the snapshot and calls tools. Independent actions
   (fill name, fill email, click submit) come back in one turn, so one LLM request can drive
   several browser actions. That matters on rate-limited free tiers.
3. **Act and listen.** Playwright performs the action. Listeners record JavaScript errors and
   failed requests, so a crash or an HTTP 500 is caught even if the model does not notice it.
4. **Repeat** until the model calls `finish` or `--max-turns` is reached.
5. **Report.** Each run writes `report.md`, a screenshot per step, a JSON log, and
   `replay_test.py`, which repeats the steps without the LLM and fails while the bug is still there.

Two design choices:

- **The planner is swappable.** Anything with `start()` and `next_actions()` works.
  `GeminiPlanner` and `ClaudePlanner` share the same tools and prompt; `LLM_PROVIDER` in `.env`
  (or `--provider`) picks one. `ScriptedPlanner` replays fixed turns, so the tests cover the
  whole loop without an API key.
- **Listeners and the model catch different bugs.** Listeners catch crashes and broken requests.
  Only the model, reading the page, can catch logic bugs such as a wrong total.

## Project layout

```
qa_agent/
  actions.py   Action dataclass shared by all planners
  browser.py   Playwright wrapper: page snapshot, actions, error listeners
  planner.py   GeminiPlanner, ClaudePlanner, ScriptedPlanner, system prompt, tool schemas
  pricing.py   token prices, to estimate the cost of each run
  agent.py     the observe -> plan -> act loop
  report.py    report.md and replay_test.py
  eval.py      evaluation harness: run journeys, score them, aggregate results
  demo_server.py  serves the demo shop in a background thread
  __main__.py  command line for a single run
demo_site/     a small shop with 8 seeded bugs, switchable with ?bugs=...
evals/         suite.json (bugs + journeys), results.jsonl, REPORT.md
tests/         end-to-end tests (no API key needed)
```

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # then set LLM_PROVIDER and paste the matching API key
```

Gemini keys: <https://aistudio.google.com/apikey> (free tier available).
Claude keys: <https://platform.claude.com> (pay as you go).

## Usage

Run the tests (no key needed):

```bash
pytest
```

Start the demo shop in one terminal:

```bash
python3 -m http.server 8000 -d demo_site
```

Run the agent in another:

```bash
python -m qa_agent --url http://localhost:8000/index.html \
  --goal "Add two croissants to the cart, apply coupon code HELLO, then check out as Test User (test@example.com)" \
  --headed
```

`--headed` opens a visible browser window. Add `--provider claude` or `--provider gemini` to
override `.env`. Results go to `runs/<timestamp>/`, and the run prints its token count and
estimated cost (prices in `qa_agent/pricing.py`).

## Seeded bugs in the demo shop

`demo_site/index.html` has 8 deliberate bugs. Choose which are on with the URL:
`?bugs=all` (default), `?bugs=none`, or a list such as `?bugs=total,order_501`.

| Bug id | What goes wrong | Error signal? |
|---|---|---|
| `total` | Adding the same item twice raises the quantity but not the total | No, model only |
| `coupon_crash` | An unknown coupon code throws a `TypeError` | Yes, page-error listener |
| `order_501` | Placing an order POSTs to a missing endpoint (HTTP 501) but still says "Order placed!" | Yes, HTTP listener |
| `coupon_rate` | Coupon HELLO takes 1% off although the page promises 10% | No, model only |
| `remove_noop` | The Remove button in the cart does nothing | No, model only |
| `coffee_price` | Coffee is listed at $4.00 but adds $5.00 | No, model only |
| `empty_checkout` | An order can be placed with an empty cart | No, model only |
| `email_validation` | `not-an-email` is accepted as an email address | No, model only |

## Evaluation

`evals/suite.json` lists the seeded bugs and four user journeys, each able to reach two of
them. A journey runs either on a shop with only its own bugs switched on (`buggy`) or on the
bug-free shop (`clean`). A bug counts as detected when a report from that run matches the
bug's pattern; any report on the clean shop is a false alarm.

```bash
python -m qa_agent.eval run --dry-run --mode both     # show the plan, no API calls
python -m qa_agent.eval run                           # all 4 journeys with bugs on
python -m qa_agent.eval run --mode clean              # false-alarm check
python -m qa_agent.eval run --journeys coupons --runs 2
python -m qa_agent.eval run --provider claude         # same suite, another model
python -m qa_agent.eval report                        # totals -> evals/REPORT.md
python -m qa_agent.eval rescore                       # re-score saved runs after a matcher fix
```

Every record stores the model and a fingerprint of the system prompt. `report` shows the
latest configuration and, when there are several, a table comparing them (`--all` for totals
over everything). Because each run keeps its steps, a fix to the scoring can be applied to
old runs without calling the API again.

The harness starts the demo shop itself. Results are appended to `evals/results.jsonl`, so
they add up across days: the free Gemini tier allows about 20 requests a day, which is two
or three runs. A run that hits an API error is not recorded and the rest are skipped. Each
record keeps the model, token counts and estimated cost; with more than one model in the file,
the report adds a side-by-side comparison.

Results so far: see [evals/REPORT.md](evals/REPORT.md).

## Roadmap

- [x] Evaluation harness: 8 seeded bugs, 4 journeys, detection and false-alarm rates
- [x] Several actions per LLM turn, to save requests
- [ ] Collect results over several days and publish the numbers
- [ ] Send each step's screenshot to Gemini so it can catch visual bugs
- [x] Claude planner next to Gemini; token and cost tracking per run
- [ ] Compare models on the same suite and publish the table
- [ ] Self-healing: when a click fails, re-observe and let the model choose another element
- [ ] HTML report with screenshots inline
