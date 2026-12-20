"""AI Browser QA Agent: an LLM drives a real browser through a user journey and reports bugs."""

from .actions import Action
from .agent import run_journey

__all__ = ["Action", "run_journey"]
