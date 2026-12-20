# AI Browser QA Agent

An LLM agent that tests a website the way a user would. You give it a URL and a goal in plain
English ("add a croissant to the cart and check out"). Gemini decides each step, Playwright
performs it in a real browser, and the agent writes a bug report plus a Playwright test that
reproduces what it found.

> Status: in progress. The agent loop, error listeners, reports and replay export work and are
> tested. See the roadmap for what comes next.

## How it works

```
          goal + page snapshot
  ┌──────────────────────────────────┐
  │                                  ▼
Browser (Playwright)            Planner (Gemini function calling)
  ▲   observe / act                  │  navigate · click · type_text
  └──────────────────────────────────┘  report_bug · finish
        listeners: JS errors, failed and 4xx/5xx requests
                         │
                         ▼
          report.md · screenshots/ · steps.json · replay_test.py
```

1. **Observe.** The page is turned into compact text: URL, visible text, and a numbered list of
   interactive elements. The model refers to elements by number, never by raw HTML.
2. **Plan.** Gemini gets the goal and the snapshot and calls exactly one tool.
3. **Act and listen.** Playwright performs the action. Listeners record JavaScript errors and
   failed requests, so a crash or an HTTP 500 is caught even if the model does not notice it.
4. **Repeat** until the model calls `finish` or `--max-steps` is reached.
5. **Report.** Each run writes `report.md`, a screenshot per step, a JSON log, and
   `replay_test.py`, which repeats the steps without the LLM and fails while the bug is still there.

Two design choices:

- **The planner is swappable.** Anything with `start()` and `next_action()` works.
  `ScriptedPlanner` replays fixed steps, so the tests cover the whole loop without an API key.
- **Listeners and the model catch different bugs.** Listeners catch crashes and broken requests.
  Only the model, reading the page, can catch logic bugs such as a wrong total.

## Project layout

```
qa_agent/
  actions.py   Action dataclass shared by all planners
  browser.py   Playwright wrapper: page snapshot, actions, error listeners
  planner.py   GeminiPlanner, ScriptedPlanner, system prompt, tool schemas
  agent.py     the observe -> plan -> act loop
  report.py    report.md and replay_test.py
  __main__.py  command line
demo_site/     a small shop with 3 seeded bugs
tests/         end-to-end tests (no API key needed)
```

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env        # then paste your Gemini API key into .env
```

Get a free key at <https://aistudio.google.com/apikey>.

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

`--headed` opens a visible browser window. Results go to `runs/<timestamp>/`.

## Seeded bugs in the demo shop

| # | Bug | Who can catch it |
|---|-----|------------------|
| 1 | Adding the same item twice raises the quantity but not the total | Model only (logic bug) |
| 2 | An unknown coupon code throws a `TypeError` | Page-error listener |
| 3 | "Place order" POSTs to a missing endpoint (HTTP 501) but still says "Order placed!" | HTTP listener, and the model |

## Roadmap

- [ ] Run with Gemini on the demo shop; tune `SYSTEM_PROMPT` until it finds bug 1 reliably
- [ ] Evaluation harness: more seeded bugs, N runs per journey, detection rate and false-positive rate
- [ ] Send each step's screenshot to Gemini so it can catch visual bugs
- [ ] Journey files: run several goals from a YAML file with a summary table
- [ ] Self-healing: when a click fails, re-observe and let the model choose another element
- [ ] HTML report with screenshots inline
