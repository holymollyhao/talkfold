"""Shared LLM backend protocol and TurnResult contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, TypedDict


class TurnResult(TypedDict, total=False):
    ok: bool
    text: str
    session_id: str | None
    usage: dict[str, Any]
    duration_s: float
    zero_tool_ok: bool
    error: str
    tool_events: list[dict[str, Any]]


class LLMBackend(Protocol):
    backend_id: str
    model: str
    effort: str
    native_tools: bool
    cumulative_usage: bool

    def step(
        self,
        prompt: str,
        *,
        cwd: Path,
        session_id: str | None = None,
        timeout_s: int = 300,
        py_bin_dir: Path | None = None,
    ) -> TurnResult:
        ...

    def release_workspace(self, cwd: Path) -> None:
        ...

    def close(self) -> None:
        ...
