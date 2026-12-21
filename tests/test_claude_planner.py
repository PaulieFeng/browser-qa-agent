"""Checks the Claude planner's message handling with a fake client (no network, no key)."""

import inspect

from anthropic.resources.messages import Messages
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

from qa_agent import run_journey
from qa_agent.planner import ClaudePlanner, GeminiPlanner, make_planner

_ids = iter(range(1, 1000))


def _turn(*calls, text=None, usage=(1000, 50), cache_read=0):
    """A Claude response with tool_use blocks, each (name, input)."""
    content = ([TextBlock(type="text", text=text)] if text else []) + [
        ToolUseBlock(type="tool_use", id=f"toolu_{next(_ids)}", name=n, input=i) for n, i in calls]
    return Message(id="msg_1", type="message", role="assistant", model="claude-haiku-5-5", content=content,
                   stop_reason="tool_use" if calls else "end_turn", stop_sequence=None,
                   usage=Usage(input_tokens=usage[0], output_tokens=usage[1], cache_read_input_tokens=cache_read))


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    REAL_PARAMS = set(inspect.signature(Messages.create).parameters)

    def create(self, **kwargs):
        # Fail like the real SDK would on an argument it does not accept (e.g. temperature).
        unknown = set(kwargs) - self.REAL_PARAMS
        assert not unknown, f"messages.create() does not accept {unknown}"
        self.seen.append({**kwargs, "messages": list(kwargs["messages"])})   # snapshot, as the SDK sends it
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)


def _planner(monkeypatch, responses):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    planner = ClaudePlanner(model="claude-haiku-5-5")
    planner.client = FakeClient(responses)
    return planner


def test_claude_planner_drives_a_batched_run(demo_url, tmp_path, monkeypatch):
    planner = _planner(monkeypatch, [
        _turn(("type_text", {"element_id": 3, "text": "NOPE"}), ("click", {"element_id": 4}),
              text="Trying an invalid coupon."),
        _turn(("report_bug", {"title": "Coupon crashes", "expected": "error message", "actual": "nothing",
                              "severity": "high"}),
              ("finish", {"status": "fail", "summary": "Coupon is broken"}), usage=(500, 80), cache_read=1000),
    ])
    r = run_journey(demo_url + "?bugs=coupon_crash", "Apply coupon NOPE", planner, out_dir=tmp_path)

    assert [s.action.name for s in r.steps] == ["type_text", "click", "report_bug", "finish"]
    assert r.turns == 2 and r.summary == "Coupon is broken"
    assert {b["source"] for b in r.bugs} == {"listener", "model"}
    assert r.model == "claude-haiku-5-5"
    assert r.usage == {"requests": 2, "input_tokens": 1500, "output_tokens": 130,
                       "cache_write_tokens": 0, "cache_read_tokens": 1000}

    second = planner.client.messages.seen[1]
    assert second["tool_choice"] == {"type": "any"} and second["tools"][1]["name"] == "click"
    assert second["cache_control"] == {"type": "ephemeral"}      # automatic prompt caching on by default
    # history: goal, assistant (text + 2 tool_use), user (2 tool_result with matching ids)
    msgs = second["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    tool_ids = [b["id"] for b in msgs[1]["content"] if b["type"] == "tool_use"]
    results = msgs[2]["content"]
    assert [b["tool_use_id"] for b in results] == tool_ids
    assert results[0]["content"] == "ok"
    assert "TypeError" in results[1]["content"] and "Interactive elements" in results[1]["content"]


def test_claude_no_tool_call_and_api_error(demo_url, tmp_path, monkeypatch):
    planner = _planner(monkeypatch, [_turn(text="I am done")])
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path / "a")
    assert r.status == "fail" and "no tool call" in r.summary

    class Broken:
        def create(self, **kwargs):
            raise RuntimeError("Your credit balance is too low")
    planner.client = type("C", (), {"messages": Broken()})()
    r = run_journey(demo_url, "anything", planner, out_dir=tmp_path / "b")
    assert r.api_error and "credit balance" in r.summary


def test_make_planner_switches_on_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    assert isinstance(make_planner(), ClaudePlanner)
    assert isinstance(make_planner("gemini"), GeminiPlanner)
    monkeypatch.delenv("LLM_PROVIDER")
    assert isinstance(make_planner(), GeminiPlanner)


def test_cached_tokens_are_priced_lower():
    from qa_agent.pricing import estimate_cost
    plain = estimate_cost("claude-haiku-5-5", {"input_tokens": 1_000_000})
    cached = estimate_cost("claude-haiku-5-5", {"cache_read_tokens": 1_000_000})
    assert round(plain, 4) == 0.10 and round(cached, 4) == 0.01
