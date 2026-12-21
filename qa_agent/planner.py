"""Planners decide what to do next. Anything with start() and next_actions() works.

Each call to next_actions() is one "turn" and may return several actions, which the
agent performs in order. For GeminiPlanner one turn is one API request, so batching
independent actions (fill name, fill email, click submit) saves rate-limited quota.

ScriptedPlanner replays fixed turns (used by the tests and the eval harness checks).
GeminiPlanner and ClaudePlanner ask a model through function calling (tool use).
make_planner() picks one from LLM_PROVIDER in .env, so switching models is a config change.
"""

import hashlib
import os
import re
import time

from .actions import Action

MAX_ACTIONS_PER_TURN = 5

SYSTEM_PROMPT = """You are a meticulous QA tester driving a real web browser.
You are given a user goal. Work toward it by calling tools.

Each turn you see the page: its visible text, a numbered list of interactive elements,
and any errors the browser caught (JavaScript errors, failed or 4xx/5xx requests).

Batch actions to save turns: when several actions do not depend on seeing the page in
between (for example filling in several fields and then clicking submit), call them all
in the same turn. Use element numbers from the latest page only.

While you work, check that the page behaves correctly, not only that the goal can be reached:
- Do the numbers add up (prices, quantities, discounts, totals)?
- Does each action produce the visible result a user would expect?
- Are invalid inputs rejected with a clear message?
- Does a success message appear even though a request failed?
If an action does not produce the expected change, do not retry it more than once: report it.
Call report_bug once for each distinct problem, with concrete expected and actual values,
then keep going if the goal is still reachable. Call finish when the goal is done or
clearly cannot be done. Refer to elements only by their [number].

Two rules about finish:
- Never call finish in the same turn as click, type_text or navigate. Look at the result first.
- The finish summary is not a bug report. Every problem you mention in it must already have
  its own report_bug call; if you notice a new problem while finishing, report it first."""

# Short fingerprint of the prompt, stored with every eval run so results from different
# prompt versions are never mixed up.
PROMPT_VERSION = hashlib.sha1(SYSTEM_PROMPT.encode()).hexdigest()[:6]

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

_ELEMENT_LINE = re.compile(r'^\s*\[(\d+)\] \S+ "(.*)"$', re.M)


def element_id_for_label(observation_text, label):
    """Find an element number by its label in a page snapshot (exact match first)."""
    found = _ELEMENT_LINE.findall(observation_text)
    for num, text in found:
        if text == label:
            return int(num)
    for num, text in found:
        if label.lower() in text.lower():
            return int(num)
    raise LookupError(f"No element labelled {label!r}")


class ScriptedPlanner:
    """Replays fixed turns, then finishes.

    `turns` is a list whose items are an Action or a list of Actions (one turn).
    An action may give {"label": "Place order"} instead of an element_id; the label is
    looked up in the current page, so scripts survive element renumbering.
    """

    def __init__(self, turns):
        self.turns = [t if isinstance(t, list) else [t] for t in turns]

    def start(self, goal, observation_text):
        pass

    def next_actions(self, observation_text, outcomes=None):
        if not self.turns:
            return [Action("finish", {"status": "pass", "summary": "Script complete."})]
        resolved = []
        for a in self.turns.pop(0):
            args = dict(a.args)
            if "label" in args:
                args["element_id"] = element_id_for_label(observation_text, args.pop("label"))
            resolved.append(Action(a.name, args, a.reasoning))
        return resolved


class _ModelPlanner:
    """Shared by the model-backed planners: request pacing and token accounting."""

    def _init_common(self, rpm_env):
        # Free tiers allow only a few requests per minute. <PROVIDER>_RPM spaces calls evenly
        # so a run never stalls on rate-limit retries. 0 means no pacing.
        rpm = float(os.environ.get(rpm_env, "0") or 0)
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last_call = 0.0
        self._pending = []   # the tool calls from the last turn, still to be answered
        # input_tokens = uncached input; cache_* = input written to / read from the prompt cache
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0,
                      "cache_write_tokens": 0, "cache_read_tokens": 0}

    def _pace(self):
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _results_for_pending(self, observation_text, outcomes):
        """One result string per pending call; the page snapshot rides on the last one."""
        outcomes = list(outcomes or [])
        outcomes += ["skipped: an earlier action in this turn failed or ended the run"] * (
            len(self._pending) - len(outcomes))
        last = len(self._pending) - 1
        return [o if i < last else f"{o}\n\n{observation_text}" for i, o in enumerate(outcomes[:len(self._pending)])]

    def _add_usage(self, input_tokens, output_tokens, cache_write=0, cache_read=0):
        self.usage["requests"] += 1
        self.usage["input_tokens"] += int(input_tokens or 0)
        self.usage["output_tokens"] += int(output_tokens or 0)
        self.usage["cache_write_tokens"] += int(cache_write or 0)
        self.usage["cache_read_tokens"] += int(cache_read or 0)

    @staticmethod
    def _api_error(provider, exc):
        return [Action("finish", {"status": "fail", "api_error": True,
                                  "summary": f"{provider} API error: {type(exc).__name__}: {exc}"[:500]})]


class GeminiPlanner(_ModelPlanner):
    """Keeps a running chat with Gemini. Each turn is one API request."""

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
        # Thinking depth: "low" answers fastest and is enough to pick the next click. Higher levels
        # think longer and, on the free tier, can hit 504 DEADLINE_EXCEEDED. Empty = model default.
        self.thinking_level = os.environ.get("GEMINI_THINKING_LEVEL", "low").strip()
        self.config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level) if self.thinking_level else None,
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
        self._init_common("GEMINI_RPM")

    def start(self, goal, observation_text):
        self.history = [self.types.Content(role="user", parts=[self.types.Part.from_text(
            text=f"Goal: {goal}\n\nCurrent page:\n{observation_text}")])]
        self._pending = []

    def next_actions(self, observation_text, outcomes=None):
        t = self.types
        if self._pending:
            results = self._results_for_pending(observation_text, outcomes)
            self.history.append(t.Content(role="user", parts=[
                t.Part.from_function_response(name=name, response={"result": r})
                for name, r in zip(self._pending, results)]))

        self._pace()
        try:
            resp = self.client.models.generate_content(model=self.model, contents=self.history, config=self.config)
        except Exception as exc:
            self._pending = []
            return self._api_error("Gemini", exc)

        um = getattr(resp, "usage_metadata", None)
        if um is not None:   # thinking tokens are billed as output
            self._add_usage(um.prompt_token_count, (um.candidates_token_count or 0) + (um.thoughts_token_count or 0))
        else:
            self._add_usage(0, 0)

        parts = (resp.candidates[0].content.parts or []) if resp.candidates and resp.candidates[0].content else []
        text = "".join(p.text for p in parts if getattr(p, "text", None))   # avoids the SDK's resp.text warning
        if not resp.function_calls:
            self._pending = []
            return [Action("finish", {"status": "fail", "summary": f"Model returned no tool call: {text!r}"})]

        self.history.append(resp.candidates[0].content)
        calls = list(resp.function_calls)
        self._pending = [c.name for c in calls]
        # Act on at most MAX_ACTIONS_PER_TURN; the rest are answered as skipped next turn.
        return [Action(c.name, dict(c.args or {}), reasoning=text) for c in calls[:MAX_ACTIONS_PER_TURN]]


class ClaudePlanner(_ModelPlanner):
    """Same loop through Anthropic's Messages API and tool use. Each turn is one API request."""

    def __init__(self, model=None):
        import anthropic

        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=4, timeout=60.0)
        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                      for t in TOOL_SCHEMAS]
        self.messages = []
        # Automatic prompt caching: each turn resends the whole conversation, so the repeated
        # prefix is read from cache at 0.1x the input price. CLAUDE_CACHE=0 turns it off.
        self.cache = os.environ.get("CLAUDE_CACHE", "1").strip() not in ("0", "false", "no")
        self._init_common("CLAUDE_RPM")

    def start(self, goal, observation_text):
        self.messages = [{"role": "user", "content": f"Goal: {goal}\n\nCurrent page:\n{observation_text}"}]
        self._pending = []

    def next_actions(self, observation_text, outcomes=None):
        if self._pending:
            # Every tool_use block must be answered by a tool_result with the same id.
            results = self._results_for_pending(observation_text, outcomes)
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tool_id, "content": r}
                for tool_id, r in zip(self._pending, results)]})

        self._pace()
        try:
            extra = {"cache_control": {"type": "ephemeral"}} if self.cache else {}
            resp = self.client.messages.create(
                model=self.model, max_tokens=1024, system=SYSTEM_PROMPT, tools=self.tools,
                tool_choice={"type": "any"},   # always act through a tool, like Gemini's mode="ANY"
                messages=self.messages, **extra)
        except Exception as exc:
            self._pending = []
            return self._api_error("Claude", exc)

        u = resp.usage
        self._add_usage(u.input_tokens, u.output_tokens,
                        cache_write=getattr(u, "cache_creation_input_tokens", 0),
                        cache_read=getattr(u, "cache_read_input_tokens", 0))

        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            self._pending = []
            return [Action("finish", {"status": "fail", "summary": f"Model returned no tool call: {text!r}"})]

        # Send back exactly the blocks the model produced, so the next request sees its own tool calls.
        self.messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input} if b.type == "tool_use"
            else {"type": "text", "text": b.text} for b in resp.content if b.type in ("tool_use", "text")]})
        self._pending = [b.id for b in calls]
        return [Action(b.name, dict(b.input or {}), reasoning=text) for b in calls[:MAX_ACTIONS_PER_TURN]]


PROVIDERS = {"gemini": GeminiPlanner, "claude": ClaudePlanner}


def make_planner(provider=None, model=None):
    """Build the planner named by `provider` or LLM_PROVIDER in .env (default: gemini)."""
    name = (provider or os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
    if name not in PROVIDERS:
        raise SystemExit(f"Unknown LLM_PROVIDER {name!r}. Choose one of: {', '.join(PROVIDERS)}")
    return PROVIDERS[name](model)
