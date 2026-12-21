"""Checks the Gemini planner's message handling with a fake model (no network, no key)."""

from google.genai import types

from qa_agent import run_journey
from qa_agent.planner import GeminiPlanner


def _turn(*calls):
    """A model response containing one or more function calls, each (name, args)."""
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
        role="model", parts=[types.Part.from_function_call(name=n, args=a) for n, a in calls]))])


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    def generate_content(self, model, contents, config):
        self.seen.append(list(contents))
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def _planner(monkeypatch, responses):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    planner = GeminiPlanner(model="test-model")
    planner.client = FakeClient(responses)
    return planner


def test_gemini_planner_drives_a_batched_run(demo_url, tmp_path, monkeypatch):
    planner = _planner(monkeypatch, [
        # one request, two actions: type the bad code and click Apply (elements 3 and 4)
        _turn(("type_text", {"element_id": 3, "text": "NOPE"}), ("click", {"element_id": 4})),
        _turn(("report_bug", {"title": "Coupon crashes", "expected": "error message", "actual": "nothing",
                              "severity": "high"}),
              ("finish", {"status": "fail", "summary": "Coupon is broken"})),
    ])
    r = run_journey(demo_url + "?bugs=coupon_crash", "Apply coupon NOPE", planner, out_dir=tmp_path)

    assert [s.action.name for s in r.steps] == ["type_text", "click", "report_bug", "finish"]
    assert r.turns == 2 and r.status == "fail" and r.summary == "Coupon is broken"
    assert {b["source"] for b in r.bugs} == {"listener", "model"}

    # The 2nd request answers both calls; the page snapshot and caught error go with the last one.
    second = planner.client.models.seen[1]
    replies = [p.function_response for p in second[-1].parts]
    assert [x.name for x in replies] == ["type_text", "click"]
    assert replies[0].response["result"] == "ok"
    assert "TypeError" in replies[1].response["result"] and "Interactive elements" in replies[1].response["result"]
    assert "Goal: Apply coupon NOPE" in second[0].parts[0].text


def test_calls_after_a_failure_are_answered_as_skipped(demo_url, tmp_path, monkeypatch):
    planner = _planner(monkeypatch, [
        _turn(("click", {"element_id": 999}), ("click", {"element_id": 1})),
        _turn(("finish", {"status": "pass", "summary": "done"})),
    ])
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path)
    replies = [p.function_response for p in planner.client.models.seen[1][-1].parts]
    assert replies[0].response["result"].startswith("failed:")
    assert replies[1].response["result"].startswith("skipped")
    assert len(r.steps) == 2      # the failed click, then finish; the skipped click never ran


def test_no_tool_call_ends_the_run(demo_url, tmp_path, monkeypatch):
    planner = _planner(monkeypatch, [types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part.from_text(text="I am done")]))])])
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path)
    assert r.status == "fail" and "no tool call" in r.summary


class BrokenModels:
    def generate_content(self, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")


def test_api_error_ends_the_run_and_is_flagged(demo_url, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    planner = GeminiPlanner(model="test-model")
    planner.client = type("C", (), {"models": BrokenModels()})()
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path)
    assert r.status == "fail" and r.api_error and "429 RESOURCE_EXHAUSTED" in r.summary


def test_thinking_level_defaults_to_low_and_can_be_changed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    assert GeminiPlanner(model="m").config.thinking_config.thinking_level.lower() == "low"
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "")
    assert GeminiPlanner(model="m").config.thinking_config is None
