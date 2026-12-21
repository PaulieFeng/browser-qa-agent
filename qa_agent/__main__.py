"""Command line: python -m qa_agent --url URL --goal "..." [--headed]"""

import argparse

from dotenv import load_dotenv

from .agent import run_journey
from .planner import make_planner
from .pricing import estimate_cost, total_input


def main():
    load_dotenv()
    p = argparse.ArgumentParser(prog="qa_agent", description="Let an LLM test a user journey in a real browser.")
    p.add_argument("--url", required=True)
    p.add_argument("--goal", required=True, help="What a user is trying to do, in plain English")
    p.add_argument("--max-turns", "--max-steps", dest="max_turns", type=int, default=15,
                   help="Maximum planner turns (LLM requests)")
    p.add_argument("--headed", action="store_true", help="Show the browser window")
    p.add_argument("--provider", choices=["gemini", "claude"], default=None,
                   help="Which model API plans the run (default: LLM_PROVIDER in .env, else gemini)")
    p.add_argument("--model", default=None, help="Model id (default: GEMINI_MODEL or CLAUDE_MODEL in .env)")
    p.add_argument("--out", default=None, help="Output folder (default: runs/<timestamp>)")
    args = p.parse_args()

    planner = make_planner(args.provider, args.model)
    print(f"Model: {planner.model}", flush=True)
    result = run_journey(args.url, args.goal, planner, args.out, args.max_turns, args.headed, verbose=True)
    print(f"\n{result.status.upper()}: {result.summary}")
    print(f"{len(result.bugs)} bug(s) found in {len(result.steps)} actions / {result.turns} LLM requests.")
    u, cost = result.usage, estimate_cost(result.model, result.usage)
    cached = f" ({u.get('cache_read_tokens', 0):,} read from cache)" if u.get("cache_read_tokens") else ""
    print(f"Tokens: {total_input(u):,} in{cached} / {u.get('output_tokens', 0):,} out"
          + (f", about ${cost:.4f}" if cost is not None else " (price unknown for this model)"))
    print(f"Report: {result.out_dir}/report.md")


if __name__ == "__main__":
    main()
