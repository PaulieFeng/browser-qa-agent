"""Checks the Gemini planner's message handling with a fake model (no network, no key)."""

from google.genai import types

from qa_agent import run_journey
from qa_agent.planner import GeminiPlanner


def _call(name, **args):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(
        role="model", parts=[types.Part.from_function_call(name=name, args=args)]))])


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    def generate_content(self, model, contents, config):
        self.seen.append(list(contents))
        return self.responses.pop(0)


def test_gemini_planner_drives_a_run(demo_url, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    planner = GeminiPlanner(model="test-model")
    planner.client = FakeClient([
        _call("type_text", element_id=3, text="NOPE"),
        _call("click", element_id=4),
        _call("report_bug", title="Coupon crashes", expected="error message", actual="nothing", severity="high"),
        _call("finish", status="fail", summary="Coupon is broken"),
    ])
    r = run_journey(demo_url, "Apply coupon NOPE", planner, out_dir=tmp_path)

    assert [s.action.name for s in r.steps] == ["type_text", "click", "report_bug", "finish"]
    assert r.status == "fail" and r.summary == "Coupon is broken"
    assert {b["source"] for b in r.bugs} == {"listener", "model"}

    # The 3rd request must contain the tool result for the click, including the caught error.
    third = planner.client.models.seen[2]
    reply = third[-1].parts[0].function_response
    assert reply.name == "click" and "TypeError" in reply.response["result"]
    # First message carries the goal and the numbered page.
    assert "Goal: Apply coupon NOPE" in third[0].parts[0].text


def test_no_tool_call_ends_the_run(demo_url, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    planner = GeminiPlanner(model="test-model")
    planner.client = FakeClient([types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part.from_text(text="I am done")]))])])
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path)
    assert r.status == "fail" and "no tool call" in r.summary


class BrokenModels:
    def generate_content(self, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")


def test_api_error_ends_the_run_with_a_message(demo_url, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    planner = GeminiPlanner(model="test-model")
    planner.client = type("C", (), {"models": BrokenModels()})()
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path)
    assert r.status == "fail" and "429 RESOURCE_EXHAUSTED" in r.summary
