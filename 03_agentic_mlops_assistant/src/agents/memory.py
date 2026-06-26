"""Agent memory / conversation state (placeholder)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentMemory:
    """Short-term memory for agent sessions."""

    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def add_tool_call(self, tool_name: str, result: dict[str, Any]) -> None:
        self.tool_calls.append({"tool": tool_name, "result": result})
