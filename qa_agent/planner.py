"""Planners decide the next action. Anything with a next_action() method works.

ScriptedPlanner replays a fixed list (used by the tests, no API key needed).
GeminiPlanner asks Gemini through function calling.
"""

import os
import time

from .actions import Action

SYSTEM_PROMPT = """You are a meticulous QA tester driving a real web browser.
You are given a user goal. Work toward it one action at a time by calling exactly one tool per turn.

After every action you receive the updated page: its visible text, a numbered list of
interactive elements, and any errors the browser caught (JavaScript errors, failed or
4xx/5xx network requests).

While you work, check that the page behaves correctly, not only that the goal can be reached:
- Do numbers add up (prices, quantities, totals)?
- Does each action produce the visible result a user would expect?
- Does a success message appear even though a request failed?
Call report_bug for every problem you find, then keep going if the goal is still reachable.
Call finish when the goal is done or clearly cannot be done.
Refer to elements only by their [number]."""

TOOL_SCHEMAS = [
    {"name": "navigate", "description": "Open a URL.",
     "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
    {"name": "click", "description": "Click the element with this [number].",
     "parameters": {"type": "object", "properties": {"element_id": {"type": "integer"}}, "required": ["element_id"]}},
    {"name": "type_text", "description": "Replace the contents of an input field with text.",
     "parameters": {"type": "object", "properties": {"element_id": {"type": "integer"}, "text": {"type": "string"}},
                    "required": ["element_id", "text"]}},
    {"name": "report_bug", "description": "Record a bug you observed.",
     "parameters": {"type": "object", "properties": {
         "title": {"type": "string", "description": "One-line summary"},
         "expected": {"type": "string"}, "actual": {"type": "string"},
         "severity": {"type": "string", "enum": ["low", "medium", "high"]}},
         "required": ["title", "expected", "actual", "severity"]}},
    {"name": "finish", "description": "End the test run.",
     "parameters": {"type": "object", "properties": {
         "status": {"type": "string", "enum": ["pass", "fail"]},
         "summary": {"type": "string"}}, "required": ["status", "summary"]}},
]


class ScriptedPlanner:
    """Returns a fixed list of actions in order, then finishes."""

    def __init__(self, actions):
        self.actions = list(actions)

    def start(self, goal, observation_text):
        pass

    def next_action(self, observation_text):
        if self.actions:
            return self.actions.pop(0)
        return Action("finish", {"status": "pass", "summary": "Script complete."})


class GeminiPlanner:
    """Keeps a running chat with Gemini; each turn the model calls one tool."""

    def __init__(self, model=None):
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            # 60 s per request; retry rate-limit (429) and server errors a few times with backoff.
            http_options=types.HttpOptions(timeout=60_000, retry_options=types.HttpRetryOptions(
                attempts=4, initial_delay=2.0, max_delay=30.0)),
        )
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.7-flash")
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"])
                for t in TOOL_SCHEMAS])],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        self.history = []
        self._pending_calls = []
        # Free-tier keys allow only a few requests per minute. GEMINI_RPM spaces calls evenly
        # so the run never stalls on rate-limit retries. 0 means no limit.
        rpm = float(os.environ.get("GEMINI_RPM", "0") or 0)
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last_call = 0.0

    def start(self, goal, observation_text):
        self.history = [self.types.Content(role="user", parts=[self.types.Part.from_text(
            text=f"Goal: {goal}\n\nCurrent page:\n{observation_text}")])]

    def next_action(self, observation_text):
        t = self.types
        if self._pending_calls:
            # Answer every tool call from the last turn. Only the first one was executed.
            parts = [t.Part.from_function_response(name=self._pending_calls[0], response={"result": observation_text})]
            parts += [t.Part.from_function_response(name=n, response={"result": "Skipped: one action per turn."})
                      for n in self._pending_calls[1:]]
            self.history.append(t.Content(role="user", parts=parts))

        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()
        try:
            resp = self.client.models.generate_content(model=self.model, contents=self.history, config=self.config)
        except Exception as exc:
            self._pending_calls = []
            return Action("finish", {"status": "fail",
                                     "summary": f"Gemini API error: {type(exc).__name__}: {exc}"[:500]})

        parts = (resp.candidates[0].content.parts or []) if resp.candidates and resp.candidates[0].content else []
        text = "".join(p.text for p in parts if getattr(p, "text", None))   # avoids the SDK's resp.text warning
        if not resp.function_calls:
            self._pending_calls = []
            return Action("finish", {"status": "fail", "summary": f"Model returned no tool call: {text!r}"})

        call = resp.function_calls[0]
        self.history.append(resp.candidates[0].content)
        self._pending_calls = [c.name for c in resp.function_calls]
        return Action(call.name, dict(call.args or {}), reasoning=text)
