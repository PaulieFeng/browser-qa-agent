"""The agent loop: observe -> plan -> act -> record, until finish or max_turns.

A turn is one call to the planner (one LLM request for GeminiPlanner). A turn may
contain several actions; they run in order and the page is observed again after them.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .actions import ACTION_NAMES, Action
from .browser import Browser
from .report import write_outputs


@dataclass
class Step:
    index: int                    # action number across the whole run
    turn: int                     # planner turn this action came from
    action: Action
    ok: bool
    error: str = ""
    selector: str = ""            # stable CSS selector, used by the replay script
    signals: list = field(default_factory=list)
    screenshot: str = ""


@dataclass
class RunResult:
    goal: str
    url: str
    status: str = "fail"
    summary: str = ""
    steps: list = field(default_factory=list)
    bugs: list = field(default_factory=list)
    out_dir: str = ""
    turns: int = 0                # planner calls (= LLM requests for GeminiPlanner)
    api_error: bool = False       # the run ended because the model API failed (e.g. quota)
    model: str = ""               # which model planned the run ("" for scripted runs)
    usage: dict = field(default_factory=dict)   # requests, input_tokens, output_tokens


def _selector_for(observation, element_id):
    for e in observation.elements:
        if e["id"] == element_id:
            return e["selector"]
    return ""


def _perform(b, obs, action, step, result):
    """Run one action in the browser. Raises on failure."""
    if action.name == "navigate":
        b.navigate(action.args["url"])
    elif action.name == "click":
        eid = int(action.args["element_id"])
        step.selector = _selector_for(obs, eid)
        b.click(eid)
    elif action.name == "type_text":
        eid = int(action.args["element_id"])
        step.selector = _selector_for(obs, eid)
        b.type_text(eid, str(action.args["text"]))
    elif action.name == "report_bug":
        result.bugs.append({"source": "model", "step": step.index, **action.args})
    elif action.name == "finish":
        result.status = action.args.get("status", "fail")
        result.summary = action.args.get("summary", "")
        result.api_error = bool(action.args.get("api_error"))


def run_journey(url, goal, planner, out_dir=None, max_turns=15, headed=False, verbose=False):
    out = Path(out_dir or Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    (out / "screenshots").mkdir(parents=True, exist_ok=True)
    result = RunResult(goal=goal, url=url, out_dir=str(out))
    log = print if verbose else (lambda *a, **k: None)

    with Browser(headed=headed) as b:
        b.navigate(url)
        obs = b.observe()
        planner.start(goal, obs.to_prompt())
        feedback, outcomes, finished = obs.to_prompt(), [], False
        n = 0

        for turn in range(1, max_turns + 1):
            log(f"[turn {turn}] asking the planner...", flush=True)
            t0 = time.monotonic()
            actions = planner.next_actions(feedback, outcomes) or [
                Action("finish", {"status": "fail", "summary": "Planner returned no actions."})]
            result.turns = turn
            log(f"[turn {turn}] planner answered in {time.monotonic() - t0:.1f}s", flush=True)
            outcomes, caught, acted = [], [], False

            for action in actions:
                if action.name not in ACTION_NAMES:
                    action = Action("finish", {"status": "fail", "summary": f"Unknown action {action.name}"})
                if action.name == "finish" and acted and not action.args.get("api_error"):
                    # The model has not seen what its clicks/typing in this turn did yet: show it
                    # the page first instead of letting it finish blind.
                    log(f"[turn {turn}] finish deferred: actions in this turn not yet observed", flush=True)
                    outcomes.append("not done: look at the page after your actions before calling finish")
                    break
                acted = acted or action.name in ("click", "type_text", "navigate")
                n += 1
                step = Step(index=n, turn=turn, action=action, ok=True)
                log(f"[turn {turn}] {action.name} {action.args}", flush=True)
                seen = len(b.signals)
                try:
                    _perform(b, obs, action, step, result)
                except Exception as exc:          # a failed click is information, not a crash
                    step.ok, step.error = False, f"{type(exc).__name__}: {exc}".splitlines()[0]
                    log(f"         failed: {step.error}", flush=True)

                new_signals = b.signals[seen:]
                caught += new_signals
                step.signals = [asdict(s) for s in new_signals]
                for s in new_signals:             # listeners file bugs even if the model misses them
                    log(f"         caught {s.kind}: {s.message}", flush=True)
                    result.bugs.append({"source": "listener", "step": n, "title": f"{s.kind}: {s.message}",
                                        "severity": "high"})
                shot = out / "screenshots" / f"step_{n:02d}.png"
                b.screenshot(str(shot))
                step.screenshot = str(shot.relative_to(out))
                result.steps.append(step)
                outcomes.append("ok" if step.ok else f"failed: {step.error}")

                if action.name == "finish":
                    finished = True
                    break
                if not step.ok:                   # don't run later actions planned on a stale page
                    break

            if finished:
                break
            obs = b.observe()
            feedback = obs.to_prompt()
            if caught:
                feedback = "Browser caught errors during your last actions:\n" + "\n".join(
                    f"- {s.kind}: {s.message}" for s in caught) + "\n\n" + feedback
        else:
            result.summary = f"Stopped after {max_turns} turns without finishing."

    result.model = getattr(planner, "model", "")
    result.usage = dict(getattr(planner, "usage", {}) or {})
    if result.bugs and result.status == "pass":
        result.status = "fail"
    write_outputs(result)
    (out / "steps.json").write_text(json.dumps(
        [{**asdict(s), "action": asdict(s.action)} for s in result.steps], indent=2))
    return result
