"""End-to-end tests with a scripted planner, so no API key is needed."""

import subprocess
import sys

import pytest
from google.genai import types

from qa_agent import Action, run_journey
from qa_agent.browser import Browser
from qa_agent.planner import TOOL_SCHEMAS, ScriptedPlanner, element_id_for_label


def click(label):
    return Action("click", {"label": label})


def type_(label, text):
    return Action("type_text", {"label": label, "text": text})


def run(url, tmp_path, turns, **kw):
    return run_journey(url, "test goal", ScriptedPlanner(turns), out_dir=tmp_path, **kw)


def listener_bugs(result):
    return [b["title"] for b in result.bugs if b["source"] == "listener"]


def page_text(url, turns):
    """Perform scripted clicks/typing directly and return the page text afterwards."""
    with Browser() as b:
        b.navigate(url)
        for a in turns:
            obs = b.observe()
            eid = element_id_for_label(obs.to_prompt(), a.args["label"])
            if a.name == "click":
                b.click(eid)
            else:
                b.type_text(eid, a.args["text"])
        return b.observe().text


# ---------------------------------------------------------------- page snapshot

def test_observe_numbers_the_interactive_elements(demo_url):
    with Browser() as b:
        b.navigate(demo_url)
        obs = b.observe()
    labels = [e["label"] for e in obs.elements]
    assert labels[:2] == ["Add croissant to cart", "Add coffee to cart"]
    assert "Coupon code" in labels[2] and labels[-1] == "Place order"
    assert '"Place order"' in obs.to_prompt()


def test_label_lookup():
    text = '  [1] button "Add croissant to cart"\n  [4] input[text] "Coupon code"'
    assert element_id_for_label(text, "Add croissant to cart") == 1
    assert element_id_for_label(text, "coupon") == 4
    with pytest.raises(LookupError):
        element_id_for_label(text, "Checkout")


# ---------------------------------------------------------------- seeded bugs: ground truth

def test_clean_shop_has_no_bugs(demo_url, tmp_path):
    r = run(demo_url + "?bugs=none", tmp_path, [
        click("Add croissant to cart"), click("Add croissant to cart"), click("Add coffee to cart"),
        type_("Coupon code", "HELLO"), click("Apply coupon"),
        type_("Name", "Test User"), type_("Email", "test@example.com"), click("Place order"),
    ])
    assert r.bugs == [] and r.status == "pass"


def test_coupon_crash_is_caught_by_page_error_listener(demo_url, tmp_path):
    r = run(demo_url + "?bugs=coupon_crash", tmp_path, [type_("Coupon code", "NOPE"), click("Apply coupon")])
    assert any("page_error" in t and "TypeError" in t for t in listener_bugs(r))
    assert r.status == "fail"


def test_order_501_is_caught_by_http_listener(demo_url, tmp_path):
    r = run(demo_url + "?bugs=order_501", tmp_path, [
        click("Add croissant to cart"), type_("Name", "Test User"),
        type_("Email", "test@example.com"), click("Place order"),
    ])
    assert any("HTTP 501" in t and "/api/orders" in t for t in listener_bugs(r))


# Logic bugs give no error signal; only someone reading the page can notice them.
# Each case: bug id, script, text on the buggy page, text on the clean page.
LOGIC_BUGS = [
    ("total", [click("Add croissant to cart"), click("Add croissant to cart")],
     "Total: $3.00", "Total: $6.00"),
    ("coupon_rate", [click("Add croissant to cart"), type_("Coupon code", "HELLO"), click("Apply coupon")],
     "Total: $2.97", "Total: $2.70"),
    ("coffee_price", [click("Add coffee to cart")], "Total: $5.00", "Total: $4.00"),
    ("remove_noop", [click("Add coffee to cart"), click("Remove coffee")],
     "coffee × 1", "Your cart is empty."),
    ("empty_checkout", [type_("Name", "Test User"), type_("Email", "test@example.com"), click("Place order")],
     "Order placed!", "Your cart is empty. Add something"),
    ("email_validation", [click("Add croissant to cart"), type_("Email", "not-an-email"), click("Place order")],
     "Order placed!", "Please enter a valid email address."),
]


@pytest.mark.parametrize("bug,script,buggy_text,clean_text", LOGIC_BUGS, ids=[c[0] for c in LOGIC_BUGS])
def test_logic_bug_shows_on_page_only_when_enabled(demo_url, bug, script, buggy_text, clean_text):
    assert buggy_text in page_text(f"{demo_url}?bugs={bug}", script)
    assert clean_text in page_text(f"{demo_url}?bugs=none", script)


def test_logic_bugs_are_invisible_to_listeners(demo_url, tmp_path):
    r = run(demo_url + "?bugs=total", tmp_path, [click("Add croissant to cart"), click("Add croissant to cart")])
    assert listener_bugs(r) == []


# ---------------------------------------------------------------- agent loop

def test_one_turn_can_hold_several_actions(demo_url, tmp_path):
    r = run(demo_url + "?bugs=none", tmp_path, [
        click("Add croissant to cart"),
        [type_("Name", "Test User"), type_("Email", "test@example.com"), click("Place order")],
    ])
    assert len(r.steps) == 5 and r.turns == 3          # 1 + 3 actions, then the finish turn
    assert [s.turn for s in r.steps] == [1, 2, 2, 2, 3]


def test_failed_action_skips_the_rest_of_its_turn(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [
        [Action("click", {"element_id": 999}), click("Add croissant to cart")],
        click("Add croissant to cart"),
    ])
    assert not r.steps[0].ok and "Timeout" in r.steps[0].error
    assert r.steps[1].turn == 2 and r.steps[1].ok       # the 2nd action of turn 1 never ran


def test_model_reported_bugs_are_recorded(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [Action("report_bug", {"title": "Total wrong", "expected": "$6", "actual": "$3",
                                                       "severity": "high"})])
    assert r.bugs[0]["source"] == "model" and r.bugs[0]["title"] == "Total wrong"


def test_outputs_are_written(demo_url, tmp_path):
    run(demo_url, tmp_path, [click("Add croissant to cart")])
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "steps.json").exists()
    assert (tmp_path / "screenshots" / "step_01.png").exists()
    assert "page.click('#add-croissant')" in (tmp_path / "replay_test.py").read_text()


def _run_replay(path):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)],
                          capture_output=True, text=True)


def test_replay_reproduces_the_bug(demo_url, tmp_path):
    run(demo_url + "?bugs=coupon_crash", tmp_path, [type_("Coupon code", "NOPE"), click("Apply coupon")])
    proc = _run_replay(tmp_path / "replay_test.py")
    assert proc.returncode != 0 and "Bug reproduced" in proc.stdout


def test_replay_passes_when_there_is_no_bug(demo_url, tmp_path):
    run(demo_url + "?bugs=none", tmp_path, [click("Add croissant to cart")])
    assert _run_replay(tmp_path / "replay_test.py").returncode == 0


def test_tool_schemas_are_valid_gemini_declarations():
    decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                       parameters_json_schema=t["parameters"]) for t in TOOL_SCHEMAS]
    assert [d.name for d in decls] == ["navigate", "click", "type_text", "report_bug", "finish"]


def test_finish_in_the_same_turn_as_a_click_is_deferred(demo_url, tmp_path):
    """The model must see what its click did before it may finish."""
    r = run(demo_url, tmp_path, [
        [click("Add croissant to cart"), Action("finish", {"status": "pass", "summary": "blind"})],
        Action("finish", {"status": "pass", "summary": "seen"}),
    ])
    assert r.summary == "seen" and r.turns == 2
    assert [s.action.name for s in r.steps] == ["click", "finish"]


def test_finish_after_only_bug_reports_is_allowed(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [[Action("report_bug", {"title": "x", "expected": "a", "actual": "b",
                                                        "severity": "low"}),
                                  Action("finish", {"status": "fail", "summary": "done"})]])
    assert r.summary == "done" and r.turns == 1
