"""Tests for the evaluation harness: scoring, reporting, and an end-to-end scripted run."""

import argparse
import json

from qa_agent import Action
from qa_agent.eval import load_suite, render_report, run_eval, score_run, summarize
from qa_agent.planner import ScriptedPlanner

SUITE = load_suite()


def model(title, expected="", actual=""):
    return {"source": "model", "title": title, "expected": expected, "actual": actual}


def listener(title):
    return {"source": "listener", "title": title}


def test_suite_is_consistent():
    for j in SUITE["journeys"].values():
        assert j["goal"] and all(b in SUITE["bugs"] for b in j["bugs"])
    covered = {b for j in SUITE["journeys"].values() for b in j["bugs"]}
    assert covered == set(SUITE["bugs"]), "every seeded bug should be reachable by some journey"


def test_listener_and_model_reports_are_matched():
    s = score_run([listener("http_error: POST http://127.0.0.1:1/api/orders -> HTTP 501"),
                   model("Cart total does not update", "$6.00", "$3.00")],
                  ["total", "order_501"], SUITE)
    assert s["detected"] == {"order_501": "listener", "total": "model"}
    assert s["missed"] == [] and s["unmatched"] == []


def test_found_by_both_listener_and_model():
    s = score_run([listener("http_error: POST http://x/api/orders -> HTTP 501"),
                   model("Order placed shown despite 501 error")], ["order_501"], SUITE)
    assert s["detected"] == {"order_501": "both"}


def test_title_match_wins_over_body_match():
    # The body mentions "discount" (coupon_rate) but the title is about the invalid code.
    r = model("No message for invalid coupon code", "An error message", "Nothing happens, discount unchanged")
    assert score_run([r], ["coupon_crash", "coupon_rate"], SUITE)["detected"] == {"coupon_crash": "model"}


def test_unrelated_reports_are_unmatched_and_bugs_missed():
    s = score_run([model("Button colour is ugly")], ["remove_noop"], SUITE)
    assert s["detected"] == {} and s["missed"] == ["remove_noop"] and len(s["unmatched"]) == 1


def test_clean_mode_reports_are_false_alarms():
    s = score_run([model("Total looks wrong")], [], SUITE)
    assert s["detected"] == {} and len(s["unmatched"]) == 1


def test_summary_and_report():
    rows = [
        {"model": "m", "journey": "checkout", "mode": "buggy", "enabled": ["total", "order_501"],
         "detected": {"total": "model", "order_501": "listener"}, "missed": [], "unmatched": [],
         "turns": 6, "actions": 9},
        {"model": "m", "journey": "cart_edit", "mode": "buggy", "enabled": ["coffee_price", "remove_noop"],
         "detected": {"coffee_price": "model"}, "missed": ["remove_noop"], "unmatched": [],
         "turns": 5, "actions": 7},
        {"model": "m", "journey": "checkout", "mode": "clean", "enabled": [], "detected": {}, "missed": [],
         "unmatched": [{"source": "model", "title": "x"}], "turns": 4, "actions": 6},
    ]
    s = summarize(rows, SUITE)
    assert (s["detected"], s["instances"]) == (3, 4)
    assert (s["logic_detected"], s["logic_instances"]) == (2, 3)     # total, coffee_price found; remove_noop missed
    assert (s["clean_runs_with_false_alarm"], s["clean_runs"]) == (1, 1)
    assert s["avg_turns"] == 5
    text = render_report(s, SUITE)
    assert "3/4 (75%)" in text and "| `coupon_crash` |" in text and "not run yet" in text


def test_run_eval_end_to_end_with_scripted_planner(tmp_path):
    """The coupons journey with a script that triggers the crash: the listener must find it."""
    script = lambda: ScriptedPlanner([   # noqa: E731
        [Action("type_text", {"label": "Coupon code", "text": "WRONG"}), Action("click", {"label": "Apply coupon"})],
    ])
    args = argparse.Namespace(suite=None, journeys="coupons", mode="both", runs=1, max_turns=5,
                              headed=False, verbose=False, dry_run=False, model=None)
    args.suite = str(__import__("qa_agent.eval", fromlist=["SUITE_PATH"]).SUITE_PATH)
    results = tmp_path / "results.jsonl"
    recs = run_eval(args, planner_factory=script, results_path=results, out=lambda *a: None)

    assert [r["mode"] for r in recs] == ["buggy", "clean"]
    assert recs[0]["detected"] == {"coupon_crash": "listener"} and recs[0]["missed"] == ["coupon_rate"]
    assert recs[1]["detected"] == {} and recs[1]["unmatched"] == []
    assert len(results.read_text().splitlines()) == 2 and json.loads(results.read_text().splitlines()[0])


def test_dry_run_calls_nothing(tmp_path):
    args = argparse.Namespace(suite=str(__import__("qa_agent.eval", fromlist=["x"]).SUITE_PATH),
                              journeys=None, mode="both", runs=1, max_turns=5, headed=False,
                              verbose=False, dry_run=True, model=None)
    lines = []
    assert run_eval(args, planner_factory=lambda: 1 / 0, results_path=tmp_path / "r.jsonl",
                    out=lines.append) == []
    assert lines[0].startswith("8 run(s) planned")


def test_report_compares_models_and_costs():
    from qa_agent.eval import render_comparison
    base = {"journey": "checkout", "mode": "buggy", "enabled": ["total", "order_501"], "missed": [],
            "unmatched": [], "turns": 4, "actions": 8, "input_tokens": 40000, "output_tokens": 3000}
    rows = [{**base, "model": "gemini-3.8-flash", "detected": {"total": "model", "order_501": "listener"},
             "cost_usd": 0.0825},
            {**base, "model": "claude-haiku-5-5", "detected": {"order_501": "listener"}, "missed": ["total"],
             "cost_usd": 0.0055}]
    table = render_comparison(rows, SUITE)
    assert "| `gemini-3.8-flash · prompt v1` | 1 | 2/2 (100%) |" in table
    assert "| `claude-haiku-5-5 · prompt v1` | 1 | 1/2 (50%) |" in table and "$0.0055" in table
    assert "| Average cost per run | $0.0440 |" in render_report(summarize(rows, SUITE), SUITE)


def test_cost_estimate():
    from qa_agent.pricing import estimate_cost
    assert estimate_cost("claude-haiku-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == 0.60
    assert estimate_cost("some-unknown-model", {"input_tokens": 5}) is None


def test_report_fitting_two_bugs_goes_to_the_one_not_yet_found():
    """Real case from the first eval: the remove report mentions coffee too."""
    s = score_run([model("Total is wrong with coffee in cart (coffee priced incorrectly)", "$7.00", "$8.00"),
                   model("Remove coffee button does nothing", "coffee removed", "coffee × 1 still in cart")],
                  ["coffee_price", "remove_noop"], SUITE)
    assert s["detected"] == {"coffee_price": "model", "remove_noop": "model"} and s["missed"] == []


def test_rescore_from_saved_steps(tmp_path, monkeypatch):
    import qa_agent.eval as ev
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    run_dir = tmp_path / "runs" / "eval" / "r1"
    run_dir.mkdir(parents=True)
    steps = [{"action": {"name": "click", "args": {}}, "signals": []},
             {"action": {"name": "report_bug", "args": {"title": "Remove coffee button does nothing"}}, "signals": []},
             {"action": {"name": "report_bug", "args": {"title": "Coffee priced at $5.00"}}, "signals": []}]
    (run_dir / "steps.json").write_text(json.dumps(steps))
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({"journey": "cart_edit", "mode": "buggy", "run_dir": "runs/eval/r1",
                                   "enabled": ["coffee_price", "remove_noop"],
                                   "detected": {"coffee_price": "model"}, "missed": ["remove_noop"],
                                   "unmatched": []}) + "\n")
    ev.rescore(results, SUITE, out=lambda *a: None)
    row = json.loads(results.read_text())
    assert row["detected"] == {"coffee_price": "model", "remove_noop": "model"} and row["missed"] == []
    assert (tmp_path / "results.jsonl.bak").exists()


def test_the_word_wrong_is_not_the_coupon_code_wrong():
    """Real case: 'total is wrong' was once matched to the invalid-coupon bug (code WRONG)."""
    s = score_run([model("HELLO coupon total is wrong: 10% of $3.00 should give $2.70, shows $2.97")],
                  ["coupon_crash", "coupon_rate"], SUITE)
    assert s["detected"] == {"coupon_rate": "model"}
