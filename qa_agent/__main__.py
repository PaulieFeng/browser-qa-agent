"""Command line: python -m qa_agent --url URL --goal "..." [--headed]"""

import argparse

from dotenv import load_dotenv

from .agent import run_journey
from .planner import GeminiPlanner


def main():
    load_dotenv()
    p = argparse.ArgumentParser(prog="qa_agent", description="Let Gemini test a user journey in a real browser.")
    p.add_argument("--url", required=True)
    p.add_argument("--goal", required=True, help="What a user is trying to do, in plain English")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--headed", action="store_true", help="Show the browser window")
    p.add_argument("--model", default=None, help="Gemini model id (default: GEMINI_MODEL in .env)")
    p.add_argument("--out", default=None, help="Output folder (default: runs/<timestamp>)")
    args = p.parse_args()

    planner = GeminiPlanner(args.model)
    print(f"Model: {planner.model}", flush=True)
    result = run_journey(args.url, args.goal, planner, args.out, args.max_steps, args.headed, verbose=True)
    print(f"\n{result.status.upper()}: {result.summary}")
    print(f"{len(result.bugs)} bug(s) found. Report: {result.out_dir}/report.md")


if __name__ == "__main__":
    main()
