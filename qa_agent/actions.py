"""The actions the agent can take, shared by every planner."""

from dataclasses import dataclass, field


@dataclass
class Action:
    """One step chosen by a planner.

    name is one of: navigate, click, type_text, report_bug, finish.
    args holds that action's arguments, e.g. {"element_id": 3}.
    """

    name: str
    args: dict = field(default_factory=dict)
    reasoning: str = ""


ACTION_NAMES = {"navigate", "click", "type_text", "report_bug", "finish"}
