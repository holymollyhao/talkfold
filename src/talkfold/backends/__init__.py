"""LLM backend factory and exports."""

from __future__ import annotations

from pathlib import Path

from talkfold.backends.agy_cli import AgyBackend
from talkfold.backends.api_sdk import APIBackend
from talkfold.backends.base import LLMBackend, TurnResult
from talkfold.backends.claude_cli import ClaudeBackend
from talkfold.backends.codex_cli import CodexBackend


def make_backend(
    backend: str,
    model: str = "",
    *,
    effort: str = "",
    api_provider: str = "google-genai",
    api_key_env: str = "",
    cli_bin: str | Path | None = None,
    py_exe: Path | None = None,
) -> LLMBackend:
    """Instantiate an isolated LLM backend by name."""
    name = backend.strip().lower()
    if name == "codex":
        return CodexBackend(
            model=model,
            reasoning_effort=effort or "medium",
            cli_bin=cli_bin,
            py_exe=py_exe,
        )
    if name == "agy":
        return AgyBackend(
            model=model,
            cli_bin=cli_bin,
            effort=effort,
            py_exe=py_exe,
        )
    if name == "claude":
        return ClaudeBackend(
            model=model,
            effort=effort,
            cli_bin=cli_bin,
            py_exe=py_exe,
        )
    if name == "api":
        return APIBackend(
            provider=api_provider,
            model=model,
            api_key_env=api_key_env,
            effort=effort,
            py_exe=py_exe,
        )
    raise ValueError(f"Unknown backend {backend!r}; expected one of codex, agy, claude, api.")


__all__ = [
    "AgyBackend",
    "APIBackend",
    "ClaudeBackend",
    "CodexBackend",
    "LLMBackend",
    "TurnResult",
    "make_backend",
]
