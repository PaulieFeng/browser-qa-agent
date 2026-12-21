"""Evaluation harness: how many seeded bugs does the agent find, and how often does it cry wolf?

    python -m qa_agent.eval run                 # every journey once, seeded bugs on
    python -m qa_agent.eval run --mode clean    # same journeys on the bug-free shop
    python -m qa_agent.eval run --journeys coupons --runs 2
    python -m qa_agent.eval report              # aggregate everything in evals/results.jsonl

Each run is appended to evals/results.jsonl, so results add up across days. That matters on
the free Gemini tier (about 20 requests a day): run a few journeys a day and report at the end.
A run that ends in an API error (for example a 429 quota error) is not recorded, and the
remaining runs are skipped.
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from .planner import PROMPT_VERSION
from .pricing import estimate_cost, total_input

ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = ROOT / "evals" / "suite.json"
RESULTS_PATH = ROOT / "evals" / "results.jsonl"
REPORT_PATH = ROOT / "evals" / "REPORT.md"


def load_suite(path=SUITE_PATH):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- scoring

def _report_text(report, title_only=False):
    if title_only:
        return str(report.get("title", ""))
    return " ".join(str(report.get(k, "")) for k in ("title", "expected", "actual"))


def candidates(report, enabled, suite):
    """Seeded bugs this report could describe, as (bug ids, how).

    Listener reports match a bug's listener_pattern (an error signature). Model reports match
    model_pattern, on the title alone if any bug matches it (most specific), else on
    title + expected + actual.
    """
    bugs = suite["bugs"]
    if report.get("source") == "listener":
        hits = [b for b in enabled if bugs[b].get("listener_pattern")
                and re.search(bugs[b]["listener_pattern"], report.get("title", ""), re.I)]
        return hits, "listener"
    for title_only in (True, False):
        text = _report_text(report, title_only)
        hits = [b for b in enabled if re.search(bugs[b]["model_pattern"], text, re.I)]
        if hits:
            return hits, "model"
    return [], "model"


def match_report(report, enabled, suite):
    """The single best bug for one report, ignoring the others in its run."""
    hits, how = candidates(report, enabled, suite)
    return (hits[0], how) if hits else (None, None)


def score_run(reports, enabled, suite):
    """Which enabled bugs were found (and by whom), and which reports matched nothing.

    Each report counts for at most one bug. Reports that fit exactly one bug are assigned
    first; a report that fits several goes to one not yet found, so a report titled
    "Remove coffee button does nothing" is not swallowed by the coffee price bug.
    """
    sources, unmatched, ambiguous = defaultdict(set), [], []
    for r in reports:
        hits, how = candidates(r, enabled, suite)
        if not hits:
            unmatched.append({"source": r.get("source"), "title": r.get("title", "")})
        elif len(hits) == 1:
            sources[hits[0]].add(how)
        else:
            ambiguous.append((hits, how))
    for hits, how in ambiguous:
        free = [b for b in hits if b not in sources]
        sources[(free or hits)[0]].add(how)
    # "model", "listener", or "both" (found by the error listener and also reported by the model)
    detected = {b: ("both" if len(h) == 2 else next(iter(h))) for b, h in sources.items()}
    return {"detected": detected, "missed": [b for b in enabled if b not in detected],
            "unmatched": unmatched}


def reports_from_steps(steps):
    """Rebuild a run's bug reports from its steps.json (model reports + listener signals)."""
    out = []
    for st in steps:
        a = st.get("action", {})
        if a.get("name") == "report_bug":
            out.append({"source": "model", **a.get("args", {})})
        for sig in st.get("signals", []):
            out.append({"source": "listener", "title": f"{sig['kind']}: {sig['message']}"})
    return out


def rescore(results_path=RESULTS_PATH, suite=None, out=print):
    """Re-score every recorded run from its saved steps with the current suite and matcher."""
    suite = suite or load_suite()
    path = Path(results_path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    changed = 0
    for r in rows:
        steps_file = ROOT / r["run_dir"] / "steps.json"
        if not steps_file.exists():
            out(f"  skipped (no steps.json): {r['run_dir']}")
            continue
        new = score_run(reports_from_steps(json.loads(steps_file.read_text())), r["enabled"], suite)
        if new["detected"] != r["detected"]:
            changed += 1
            out(f"  {r['journey']} ({r['mode']}): {r['detected']} -> {new['detected']}")
        r.update(new)
    path.with_suffix(".jsonl.bak").write_text(path.read_text())
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out(f"Re-scored {len(rows)} runs, {changed} changed. Previous file kept as {path.name}.bak")


# ---------------------------------------------------------------- running

def journey_url(base_url, bugs):
    return f"{base_url}?bugs={','.join(bugs) if bugs else 'none'}"


def plan_runs(suite, journeys, mode, runs):
    modes = ["buggy", "clean"] if mode == "both" else [mode]
    return [(j, m) for _ in range(runs) for j in journeys for m in modes]


def run_eval(args, planner_factory=None, base_url=None, results_path=RESULTS_PATH, out=print):
    from .agent import run_journey
    from .demo_server import serve_demo

    suite = load_suite(args.suite)
    journeys = args.journeys.split(",") if args.journeys else list(suite["journeys"])
    for j in journeys:
        if j not in suite["journeys"]:
            raise SystemExit(f"Unknown journey {j!r}. Choose from: {', '.join(suite['journeys'])}")
    plan = plan_runs(suite, journeys, args.mode, args.runs)
    out(f"{len(plan)} run(s) planned, roughly {len(plan) * 6}-{len(plan) * 10} LLM requests.")
    if args.dry_run:
        for j, m in plan:
            out(f"  {j} ({m})")
        return []

    if planner_factory is None:
        from dotenv import load_dotenv
        from .planner import make_planner
        load_dotenv()
        planner_factory = lambda: make_planner(getattr(args, "provider", None), args.model)   # noqa: E731

    records = []
    server = serve_demo() if base_url is None else None
    url = server.__enter__() if server else base_url
    try:
        for i, (journey, mode) in enumerate(plan, 1):
            spec = suite["journeys"][journey]
            enabled = spec["bugs"] if mode == "buggy" else []
            planner = planner_factory()
            stamp = time.strftime("%Y%m%d-%H%M%S")
            out(f"\n[{i}/{len(plan)}] {journey} ({mode}) ...")
            res = run_journey(journey_url(url, enabled), spec["goal"], planner,
                              out_dir=ROOT / "runs" / "eval" / f"{stamp}-{journey}-{mode}",
                              max_turns=args.max_turns, headed=args.headed, verbose=args.verbose)
            if res.api_error:
                out(f"  API error, run not recorded: {res.summary[:200]}")
                low = res.summary.lower()
                if "credit balance" in low or "billing" in low:
                    out("  Stopping: the account has no credit left. Top up in the provider's console.")
                elif any(e in res.summary for e in ("TypeError", "ValueError", "AttributeError", "KeyError")):
                    out("  Stopping: the request could not be built (a bug in our code, not the API). "
                        "Check the error above.")
                elif "429" in res.summary or "resource_exhausted" in low or "rate_limit" in low:
                    out("  Stopping: rate limit or quota used up. Gemini's free daily quota resets at "
                        "midnight Pacific time; paid limits reset within a minute.")
                else:
                    out("  Stopping: the API failed temporarily (timeout or server error). Try again in a few minutes.")
                break
            s = score_run(res.bugs, enabled, suite)
            cost = estimate_cost(res.model, res.usage)
            rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": res.model or "scripted",
                   "journey": journey, "mode": mode, "enabled": enabled, **s,
                   "turns": res.turns, "actions": len(res.steps), "status": res.status,
                   "input_tokens": total_input(res.usage), "output_tokens": res.usage.get("output_tokens", 0),
                   "cache_read_tokens": res.usage.get("cache_read_tokens", 0),
                   "prompt": PROMPT_VERSION if res.model else "scripted",
                   "reports": [{k: b.get(k, "") for k in ("source", "title", "expected", "actual")} for b in res.bugs],
                   "cost_usd": round(cost, 6) if cost is not None else None,
                   "run_dir": str(Path(res.out_dir).relative_to(ROOT)) if Path(res.out_dir).is_relative_to(ROOT)
                   else res.out_dir}
            with open(results_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            records.append(rec)
            found = ", ".join(f"{b} ({how})" for b, how in s["detected"].items()) or "none"
            spend = f", ~${cost:.4f}" if cost is not None else ""
            out(f"  found: {found} | missed: {', '.join(s['missed']) or 'none'} | "
                f"unmatched reports: {len(s['unmatched'])} | {res.turns} LLM requests, "
                f"{rec['input_tokens']:,} + {rec['output_tokens']:,} tokens{spend}")
    finally:
        if server:
            server.__exit__(None, None, None)
    return records


# ---------------------------------------------------------------- reporting

def load_results(path=RESULTS_PATH, model=None):
    if not Path(path).exists():
        return []
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if model is None or r["model"] == model]


def summarize(rows, suite):
    buggy = [r for r in rows if r["mode"] == "buggy"]
    clean = [r for r in rows if r["mode"] == "clean"]
    per_bug = defaultdict(lambda: {"runs": 0, "found": 0, "model": 0, "listener_only": 0})
    for r in buggy:
        for b in r["enabled"]:
            st = per_bug[b]
            st["runs"] += 1
            how = r["detected"].get(b)
            if how:
                st["found"] += 1
                if how in ("model", "both"):
                    st["model"] += 1
                else:
                    st["listener_only"] += 1
    instances = sum(s["runs"] for s in per_bug.values())
    found = sum(s["found"] for s in per_bug.values())
    logic = {b for b, spec in suite["bugs"].items() if not spec.get("listener_pattern")}
    logic_runs = sum(s["runs"] for b, s in per_bug.items() if b in logic)
    logic_found = sum(s["found"] for b, s in per_bug.items() if b in logic)
    return {
        "buggy_runs": len(buggy), "clean_runs": len(clean),
        "detected": found, "instances": instances,
        "logic_detected": logic_found, "logic_instances": logic_runs,
        "clean_runs_with_false_alarm": sum(1 for r in clean if r["unmatched"]),
        "false_alarms": sum(len(r["unmatched"]) for r in clean),
        "noise_in_buggy_runs": sum(len(r["unmatched"]) for r in buggy),
        "avg_turns": sum(r["turns"] for r in rows) / len(rows) if rows else 0,
        "avg_actions": sum(r["actions"] for r in rows) / len(rows) if rows else 0,
        "avg_tokens": (sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows) / len(rows)
                       if rows else 0),
        "avg_cost": (lambda c: sum(c) / len(c) if c else None)(
            [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]),
        "per_bug": dict(per_bug), "models": sorted({r["model"] for r in rows}),
    }


def _pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a"


def render_report(summary, suite):
    s = summary
    cost_text = "n/a" if s.get("avg_cost") is None else f"${s['avg_cost']:.4f}"
    lines = ["# Evaluation report", "",
             f"Model(s): {', '.join(s['models']) or 'none'}  ",
             f"Runs: {s['buggy_runs']} with seeded bugs, {s['clean_runs']} on the bug-free shop", "",
             "| Metric | Value |", "|---|---|",
             f"| Seeded bugs detected | {_pct(s['detected'], s['instances'])} |",
             f"| Logic bugs detected (no error signal, model only) | {_pct(s['logic_detected'], s['logic_instances'])} |",
             f"| Clean runs with a false alarm | {_pct(s['clean_runs_with_false_alarm'], s['clean_runs'])} |",
             f"| Unmatched reports in buggy runs | {s['noise_in_buggy_runs']} |",
             f"| Average LLM requests per run | {s['avg_turns']:.1f} |",
             f"| Average browser actions per run | {s['avg_actions']:.1f} |",
             f"| Average tokens per run (in + out) | {s.get('avg_tokens', 0):,.0f} |",
             f"| Average cost per run | {cost_text} |",
             "", "## Per bug", "",
             "| Bug | Description | Detected | By model | Listener only |", "|---|---|---|---|---|"]
    for bug_id, spec in suite["bugs"].items():
        st = s["per_bug"].get(bug_id)
        if not st:
            lines.append(f"| `{bug_id}` | {spec['description']} | not run yet | | |")
            continue
        lines.append(f"| `{bug_id}` | {spec['description']} | {_pct(st['found'], st['runs'])} | "
                     f"{st['model']} | {st['listener_only']} |")
    lines += ["", "A bug counts as detected when a report in that run matches the bug's pattern in "
              "`evals/suite.json`. A false alarm is any report in a run on the bug-free shop."]
    return "\n".join(lines) + "\n"


def config_of(row):
    """What produced a run: the model and the prompt version (older runs: prompt v1)."""
    return f"{row['model']} · prompt {row.get('prompt', 'v1')}"


def render_comparison(rows, suite):
    """One line per model and prompt version, to compare them on the same suite."""
    configs = list(dict.fromkeys(config_of(r) for r in rows))
    if len(configs) < 2:
        return ""
    lines = ["## Configurations compared", "",
             "| Model · prompt | Runs | Bugs detected | Logic bugs (model only) | Clean runs with false alarm | "
             "LLM requests / run | Cost / run |", "|---|---|---|---|---|---|---|"]
    for c in configs:
        s = summarize([r for r in rows if config_of(r) == c], suite)
        cost = "n/a" if s["avg_cost"] is None else f"${s['avg_cost']:.4f}"
        lines.append(f"| `{c}` | {s['buggy_runs'] + s['clean_runs']} | {_pct(s['detected'], s['instances'])} | "
                     f"{_pct(s['logic_detected'], s['logic_instances'])} | "
                     f"{_pct(s['clean_runs_with_false_alarm'], s['clean_runs'])} | {s['avg_turns']:.1f} | {cost} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="qa_agent.eval", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run journeys and append the results")
    r.add_argument("--journeys", help="Comma-separated journey ids (default: all)")
    r.add_argument("--mode", choices=["buggy", "clean", "both"], default="buggy")
    r.add_argument("--runs", type=int, default=1, help="Repeat each journey this many times")
    r.add_argument("--provider", choices=["gemini", "claude"], default=None,
                   help="Model API (default: LLM_PROVIDER in .env, else gemini)")
    r.add_argument("--model", default=None, help="Model id (default: GEMINI_MODEL or CLAUDE_MODEL in .env)")
    r.add_argument("--max-turns", type=int, default=12)
    r.add_argument("--headed", action="store_true")
    r.add_argument("--verbose", action="store_true", help="Print every action")
    r.add_argument("--dry-run", action="store_true", help="Show the plan without calling the API")
    r.add_argument("--suite", default=SUITE_PATH)
    sub.add_parser("rescore", help="Re-score recorded runs from their saved steps (after a matcher fix)")
    rep = sub.add_parser("report", help="Summarize evals/results.jsonl")
    rep.add_argument("--all", action="store_true", help="Totals over every configuration, not just the latest")
    rep.add_argument("--model", default=None, help="Only count runs from this model")
    rep.add_argument("--suite", default=SUITE_PATH)
    args = p.parse_args(argv)

    if args.cmd == "rescore":
        rescore()
    elif args.cmd == "run":
        if run_eval(args):
            print("\nRun `python -m qa_agent.eval report` to see the totals.")
    else:
        suite = load_suite(args.suite)
        rows = load_results(model=args.model)
        latest = config_of(rows[-1]) if rows else None
        main_rows = rows if args.all or not rows else [r for r in rows if config_of(r) == latest]
        text = render_report(summarize(main_rows, suite), suite)
        if latest and not args.all:
            text = text.replace("Runs:", f"Configuration: `{latest}` (use --all for every run)  \nRuns:", 1)
        comparison = render_comparison(rows, suite)
        if comparison:
            text = text.replace("## Per bug", comparison + "\n## Per bug", 1)
        REPORT_PATH.write_text(text)
        print(text)
        print(f"Saved to {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
