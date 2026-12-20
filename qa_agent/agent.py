"""The agent loop: observe -> plan -> act -> record, until finish or max_steps."""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .actions import ACTION_NAMES, Action
from .browser import Browser
from .report import write_outputs


@dataclass
class Step:
    index: int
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


def _selector_for(observation, element_id):
    for e in observation.elements:
        if e["id"] == element_id:
            return e["selector"]
    return ""


def run_journey(url, goal, planner, out_dir=None, max_steps=20, headed=False, verbose=False):
    out = Path(out_dir or Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    (out / "screenshots").mkdir(parents=True, exist_ok=True)
    result = RunResult(goal=goal, url=url, out_dir=str(out))

    with Browser(headed=headed) as b:
        b.navigate(url)
        obs = b.observe()
        planner.start(goal, obs.to_prompt())
        feedback = obs.to_prompt()

        for i in range(1, max_steps + 1):
            if verbose:
                print(f"[step {i}] asking the planner...", flush=True)
            action = planner.next_action(feedback)
            if verbose:
                print(f"[step {i}] {action.name} {action.args}", flush=True)
            if action.name not in ACTION_NAMES:
                action = Action("finish", {"status": "fail", "summary": f"Unknown action {action.name}"})

            seen = len(b.signals)
            step = Step(index=i, action=action, ok=True)
            try:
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
                    result.bugs.append({"source": "model", "step": i, **action.args})
                elif action.name == "finish":
                    result.status = action.args.get("status", "fail")
                    result.summary = action.args.get("summary", "")
            except Exception as exc:          # a failed click is information, not a crash
                step.ok, step.error = False, f"{type(exc).__name__}: {exc}".splitlines()[0]

            new_signals = b.signals[seen:]
            if verbose:
                if not step.ok:
                    print(f"         failed: {step.error}", flush=True)
                for sig in new_signals:
                    print(f"         caught {sig.kind}: {sig.message}", flush=True)
            step.signals = [asdict(s) for s in new_signals]
            for s in new_signals:             # listeners file bugs even if the model misses them
                result.bugs.append({"source": "listener", "step": i, "title": f"{s.kind}: {s.message}",
                                    "severity": "high"})
            shot = out / "screenshots" / f"step_{i:02d}.png"
            b.screenshot(str(shot))
            step.screenshot = str(shot.relative_to(out))
            result.steps.append(step)

            if action.name == "finish":
                break

            obs = b.observe()
            feedback = obs.to_prompt()
            if not step.ok:
                feedback = f"Your last action failed: {step.error}\n\n" + feedback
            if new_signals:
                feedback = "Browser caught errors after your last action:\n" + "\n".join(
                    f"- {s.kind}: {s.message}" for s in new_signals) + "\n\n" + feedback
        else:
            result.summary = f"Stopped after {max_steps} steps without finishing."

    if result.bugs and result.status == "pass":
        result.status = "fail"
    write_outputs(result)
    (out / "steps.json").write_text(json.dumps(
        [{**asdict(s), "action": asdict(s.action)} for s in result.steps], indent=2))
    return result
