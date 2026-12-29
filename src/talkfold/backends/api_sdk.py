"""Stateless direct SDK backend for OpenAI, Google GenAI (Gemini), and Anthropic.

Keeps full conversation history strictly client-side (zero persistent threads,
assistants, or server-side tools). Fenced Python blocks emitted by the model
are executed inside ``bwrap --unshare-net`` via ``exec_in_bwrap``.
"""

from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from talkfold.backends.base import TurnResult
from talkfold.isolation import build_clean_env, exec_in_bwrap

_DEFAULT_API_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "google-genai": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def _normalize_provider(provider: str) -> str:
    p = provider.strip().lower()
    if p in ("gemini", "google-genai", "google"):
        return "google-genai"
    if p in ("openai", "anthropic"):
        return p
    raise ValueError(f"Unsupported API provider {provider!r}; expected one of openai, gemini, google-genai, anthropic.")


class APIBackend:
    """Stateless direct API SDK backend paired with ``bwrap --unshare-net`` Python execution."""

    backend_id: str = "api"
    cumulative_usage: bool = False
    native_tools: bool = False

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        api_key_env: str = "",
        effort: str = "",
        max_output_tokens: int = 8192,
        py_exe: Path | None = None,
        client: Any | None = None,
    ) -> None:
        self.provider = _normalize_provider(provider)
        self.model = model
        self.api_key_env = api_key_env.strip()
        self.effort = effort
        self.max_output_tokens = int(max_output_tokens)
        self._py_exe = Path(py_exe) if py_exe is not None else Path(sys.executable)
        self._client = client
        self._lock = threading.Lock()
        self._histories: dict[str, list[dict[str, str]]] = {}
        self._ws_sessions: dict[str, str] = {}

    def _resolve_api_key(self) -> str:
        candidates = (self.api_key_env,) if self.api_key_env else _DEFAULT_API_KEY_ENVS[self.provider]
        env_slice = build_clean_env(extra_allowed=candidates)
        for name in candidates:
            val = env_slice.get(name, "")
            if val:
                return val
        joined = ", ".join(candidates)
        raise RuntimeError(f"Missing API key environment variable for provider {self.provider!r}: set one of {joined}")

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._resolve_api_key()
        if self.provider == "openai":
            try:
                import openai  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("OpenAI SDK not installed; install optional dependency: pip install 'talkfold[api]'") from exc
            self._client = openai.OpenAI(api_key=api_key)
        elif self.provider == "google-genai":
            try:
                from google import genai  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("Google GenAI SDK not installed; install optional dependency: pip install 'talkfold[api]'") from exc
            self._client = genai.Client(api_key=api_key)
        elif self.provider == "anthropic":
            try:
                import anthropic  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("Anthropic SDK not installed; install optional dependency: pip install 'talkfold[api]'") from exc
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def exec_python_sandbox(
        self,
        code: str,
        ws_dir: Path,
        *,
        timeout_s: float = 60.0,
        max_output_chars: int = 2500,
    ) -> tuple[bool, str, float]:
        """Execute a fenced Python block strictly inside ``bwrap --unshare-net``."""
        return exec_in_bwrap(code, ws_dir, self._py_exe, timeout_s=timeout_s, max_output_chars=max_output_chars)

    def _call_openai(self, history: list[dict[str, str]], timeout_s: int) -> tuple[str, dict[str, Any]]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in history],
            "timeout": timeout_s,
            "store": False,
        }
        if self.effort:
            kwargs["reasoning_effort"] = self.effort
        resp = client.chat.completions.create(**kwargs)
        text = ""
        if getattr(resp, "choices", None):
            msg = resp.choices[0].message
            text = str(getattr(msg, "content", "") or "")
        usage_obj = getattr(resp, "usage", None)
        usage = {
            "input_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
        }
        return text, usage

    def _call_google_genai(self, history: list[dict[str, str]], timeout_s: int) -> tuple[str, dict[str, Any]]:
        del timeout_s  # configured on SDK HTTP layer if needed
        client = self._get_client()
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in history
        ]
        cfg: dict[str, Any] = {"max_output_tokens": self.max_output_tokens}
        resp = client.models.generate_content(model=self.model, contents=contents, config=cfg)
        text = str(getattr(resp, "text", "") or "")
        meta = getattr(resp, "usage_metadata", None)
        usage = {
            "input_tokens": int(getattr(meta, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(meta, "candidates_token_count", 0) or 0),
        }
        return text, usage

    def _call_anthropic(self, history: list[dict[str, str]], timeout_s: int) -> tuple[str, dict[str, Any]]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": [{"role": m["role"], "content": m["content"]} for m in history],
            "timeout": timeout_s,
        }
        resp = client.messages.create(**kwargs)
        parts: list[str] = []
        for block in getattr(resp, "content", []) or []:
            btxt = getattr(block, "text", None)
            if btxt is not None:
                parts.append(str(btxt))
        text = "\n".join(parts).strip()
        usage_obj = getattr(resp, "usage", None)
        usage = {
            "input_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
        }
        return text, usage

    def step(
        self,
        prompt: str,
        *,
        cwd: Path,
        session_id: str | None = None,
        timeout_s: int = 300,
        py_bin_dir: Path | None = None,
    ) -> TurnResult:
        del py_bin_dir
        sid = session_id or uuid.uuid4().hex
        ws_key = str(Path(cwd).resolve())
        with self._lock:
            self._ws_sessions[ws_key] = sid
            history = list(self._histories.get(sid, []))
            history.append({"role": "user", "content": prompt})

        t0 = time.time()
        try:
            if self.provider == "openai":
                text, usage = self._call_openai(history, timeout_s)
            elif self.provider == "google-genai":
                text, usage = self._call_google_genai(history, timeout_s)
            else:
                text, usage = self._call_anthropic(history, timeout_s)
        except Exception as exc:
            return {
                "ok": False,
                "text": "",
                "session_id": sid,
                "usage": {},
                "duration_s": round(time.time() - t0, 2),
                "zero_tool_ok": True,
                "error": f"{type(exc).__name__}: {exc}",
            }

        elapsed = round(time.time() - t0, 2)
        if not text.strip():
            return {
                "ok": False,
                "text": "",
                "session_id": sid,
                "usage": usage,
                "duration_s": elapsed,
                "zero_tool_ok": True,
                "error": "empty API response text",
            }

        with self._lock:
            history.append({"role": "assistant", "content": text})
            self._histories[sid] = history
        return {
            "ok": True,
            "text": text,
            "session_id": sid,
            "usage": usage,
            "duration_s": elapsed,
            "zero_tool_ok": True,
            "error": "",
        }

    def release_workspace(self, cwd: Path) -> None:
        ws_key = str(Path(cwd).resolve())
        with self._lock:
            sid = self._ws_sessions.pop(ws_key, None)
            if sid is not None:
                self._histories.pop(sid, None)

    def close(self) -> None:
        with self._lock:
            self._histories.clear()
            self._ws_sessions.clear()
