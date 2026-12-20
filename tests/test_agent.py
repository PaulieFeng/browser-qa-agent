"""End-to-end tests with a scripted planner, so no API key is needed."""

import subprocess
import sys

from google.genai import types

from qa_agent import Action, run_journey
from qa_agent.browser import Browser
from qa_agent.planner import TOOL_SCHEMAS, ScriptedPlanner

# Element numbers on the demo page, in page order.
ADD_CROISSANT, ADD_COFFEE, COUPON, APPLY, NAME, EMAIL, PLACE_ORDER = range(1, 8)


def run(demo_url, tmp_path, actions):
    return run_journey(demo_url, "test goal", ScriptedPlanner(actions), out_dir=tmp_path, max_steps=15)


def listener_bugs(result):
    return [b["title"] for b in result.bugs if b["source"] == "listener"]


def test_observe_numbers_the_interactive_elements(demo_url):
    with Browser() as b:
        b.navigate(demo_url)
        obs = b.observe()
    labels = {e["id"]: e["label"] for e in obs.elements}
    assert labels[ADD_CROISSANT] == "Add croissant to cart"
    assert labels[PLACE_ORDER] == "Place order"
    assert "Coupon code" in labels[COUPON]
    assert "[7] button \"Place order\"" in obs.to_prompt()


def test_happy_path_has_no_bugs(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [
        Action("click", {"element_id": ADD_CROISSANT}),
        Action("type_text", {"element_id": COUPON, "text": "HELLO"}),
        Action("click", {"element_id": APPLY}),
    ])
    assert r.bugs == [] and r.status == "pass"


def test_bug2_unknown_coupon_is_caught_by_page_error_listener(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [
        Action("type_text", {"element_id": COUPON, "text": "NOPE"}),
        Action("click", {"element_id": APPLY}),
    ])
    assert any("page_error" in t and "TypeError" in t for t in listener_bugs(r))
    assert r.status == "fail"


def test_bug3_order_request_failure_is_caught_by_http_listener(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [
        Action("click", {"element_id": ADD_CROISSANT}),
        Action("type_text", {"element_id": NAME, "text": "Test User"}),
        Action("type_text", {"element_id": EMAIL, "text": "test@example.com"}),
        Action("click", {"element_id": PLACE_ORDER}),
    ])
    assert any("HTTP 501" in t and "/api/orders" in t for t in listener_bugs(r))


def test_bug1_wrong_total_is_invisible_to_listeners(demo_url, tmp_path):
    """Bug 1 is a pure logic bug. Only the model reading the page text can catch it."""
    r = run(demo_url, tmp_path, [Action("click", {"element_id": ADD_CROISSANT}),
                                 Action("click", {"element_id": ADD_CROISSANT})])
    assert listener_bugs(r) == []
    with Browser() as b:
        b.navigate(demo_url)
        b.observe()                       # assigns the element numbers
        b.click(ADD_CROISSANT)
        b.click(ADD_CROISSANT)
        text = b.observe().text
    assert "croissant × 2" in text and "Total: $3.00" in text   # should be $6.00


def test_model_reported_bugs_are_recorded(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [Action("report_bug", {"title": "Total wrong", "expected": "$6", "actual": "$3",
                                                       "severity": "high"})])
    assert r.bugs[0]["source"] == "model" and r.bugs[0]["title"] == "Total wrong"


def test_failed_click_is_recorded_and_run_continues(demo_url, tmp_path):
    r = run(demo_url, tmp_path, [Action("click", {"element_id": 999}), Action("click", {"element_id": ADD_CROISSANT})])
    assert not r.steps[0].ok and "Timeout" in r.steps[0].error
    assert r.steps[1].ok


def test_outputs_are_written(demo_url, tmp_path):
    run(demo_url, tmp_path, [Action("click", {"element_id": ADD_CROISSANT})])
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "steps.json").exists()
    assert (tmp_path / "screenshots" / "step_01.png").exists()
    assert "page.click('#add-croissant')" in (tmp_path / "replay_test.py").read_text()


def _run_replay(path):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)],
                          capture_output=True, text=True)


def test_replay_reproduces_the_bug(demo_url, tmp_path):
    run(demo_url, tmp_path, [Action("type_text", {"element_id": COUPON, "text": "NOPE"}),
                             Action("click", {"element_id": APPLY})])
    proc = _run_replay(tmp_path / "replay_test.py")
    assert proc.returncode != 0 and "Bug reproduced" in proc.stdout


def test_replay_passes_when_there_is_no_bug(demo_url, tmp_path):
    run(demo_url, tmp_path, [Action("click", {"element_id": ADD_CROISSANT})])
    assert _run_replay(tmp_path / "replay_test.py").returncode == 0


def test_tool_schemas_are_valid_gemini_declarations():
    decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                       parameters_json_schema=t["parameters"]) for t in TOOL_SCHEMAS]
    assert [d.name for d in decls] == ["navigate", "click", "type_text", "report_bug", "finish"]
