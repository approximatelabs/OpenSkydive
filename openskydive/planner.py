"""Optional OpenAI-compatible vision planner client for the control loop."""

from __future__ import annotations

import base64
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests

from .protocol import MOUSE_BUTTONS, Action, format_hint, thought_signals_done

DEFAULT_PLANNER_MAX_TOKENS = 4096

TERMINAL_KEYS = MOUSE_BUTTONS | frozenset(
    {"enter", "esc", "tab", "pageup", "pagedown", "ctrl", "ctrlright", "alt", "altright"}
)

_SYSTEM_PROMPT = (
    "You steer the OpenSkydive fast mouse+keyboard motor on a live desktop.\n"
    "Inspect the screenshot and the objective, then call the `handoff` tool once "
    "with the next concrete, single-step physical directive.\n"
    "- Use `mode=\"ACT\"` for the next action, with normalized `point: [x, y]` in "
    "[0.0, 1.0] when clicking or targeting a control.\n"
    "- Use `mode=\"DONE_QUIET\"` with `complete=true` once the objective is visibly "
    "finished on screen; put a short summary in `directive`.\n"
    "- Refer to the left mouse button as LB. Keep directives short and observable.\n"
    "- Only perform actions needed for the user's objective."
)

_HANDOFF_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "handoff",
        "description": "Emit the next single-step directive for the motor, or finish with DONE_QUIET.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["ACT", "DONE_QUIET"]},
                "directive": {"type": "string"},
                "until": {"type": "string"},
                "point": {
                    "type": ["array", "null"],
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "complete": {"type": "boolean"},
            },
            "required": ["mode", "directive"],
        },
    },
}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class PlannerError(RuntimeError):
    """The planner endpoint is unreachable or returned an unusable response."""


def chat_completions_url(url: str) -> str:
    """Normalize a base URL or full endpoint into a chat completions URL."""
    raw = str(url or "").strip().rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise PlannerError(f"invalid planner URL: {raw!r}")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        new_path = path
    elif not path:
        new_path = "/v1/chat/completions"
    else:
        new_path = f"{path}/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, ""))


@dataclass(frozen=True)
class PlannerReply:
    """One validated directive from the vision planner."""

    mode: str
    directive: str
    until: str = ""
    point: Optional[Tuple[float, float]] = None
    complete: bool = False
    latency_ms: float = 0.0

    @property
    def hint(self) -> Optional[str]:
        if self.complete:
            return None
        return format_hint(self.directive, self.point, self.until)


def parse_handoff(args: Any) -> Tuple[str, str, str, Optional[Tuple[float, float]], bool]:
    """Strictly validate a ``handoff`` payload."""
    if not isinstance(args, dict):
        raise PlannerError("handoff payload must be an object")
    mode = args.get("mode")
    if mode not in ("ACT", "DONE_QUIET"):
        raise PlannerError(f"invalid handoff mode: {mode!r}")

    complete_raw = args.get("complete")
    if complete_raw is not None and not isinstance(complete_raw, bool):
        raise PlannerError("handoff complete must be a boolean")
    if mode == "DONE_QUIET" and complete_raw is False:
        raise PlannerError("DONE_QUIET cannot have complete=false")
    if mode == "ACT" and complete_raw is True:
        raise PlannerError("ACT cannot have complete=true")
    complete = mode == "DONE_QUIET"

    directive_raw = args.get("directive")
    if not isinstance(directive_raw, str):
        raise PlannerError("handoff directive must be a string")
    directive = directive_raw.strip()
    if mode == "ACT" and not directive:
        raise PlannerError("ACT handoff requires a non-empty directive")

    until_raw = args.get("until")
    if until_raw is not None and not isinstance(until_raw, str):
        raise PlannerError("handoff until must be a string")
    until = (until_raw or "").strip()

    point_raw = args.get("point")
    point: Optional[Tuple[float, float]] = None
    if point_raw is not None:
        if mode == "DONE_QUIET":
            raise PlannerError("DONE_QUIET handoff must not include point")
        if not isinstance(point_raw, (list, tuple)) or len(point_raw) != 2:
            raise PlannerError("handoff point must be a [x, y] pair in [0, 1]")
        coords: List[float] = []
        for value in point_raw:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PlannerError("handoff point coordinates must be numbers")
            num = float(value)
            if not math.isfinite(num) or num < 0.0 or num > 1.0:
                raise PlannerError(f"handoff point coordinate out of [0, 1]: {value!r}")
            coords.append(num)
        point = (coords[0], coords[1])

    return mode, directive, until, point, complete


class DirectiveBudget:
    """Decides when the motor has finished executing one planner directive.

    Terminal clicks and shortcuts spend the directive immediately so the planner
    sees the new screen state. Plain character typing is allowed to continue
    across consecutive chunks so words and URLs finish before re-planning.
    """

    def __init__(
        self,
        *,
        max_steps: int = 6,
        max_typed_chunks: int = 12,
        max_drag_steps: int = 12,
    ) -> None:
        self.max_steps = max_steps
        self.max_typed_chunks = max_typed_chunks
        self.max_drag_steps = max_drag_steps
        self.steps = 0
        self.typed_chunks = 0

    def reset(self) -> None:
        self.steps = 0
        self.typed_chunks = 0

    def step(self, action: Action, mode: str) -> bool:
        """Record one executed motor chunk and return True when spent."""
        self.steps += 1
        if action.is_noop and thought_signals_done(action.thought):
            return True
        if mode in ("drag_start", "drag_continue"):
            return self.steps >= self.max_drag_steps
        pressed = frozenset().union(*action.keys)
        if pressed & TERMINAL_KEYS:
            return True
        if pressed:
            self.typed_chunks += 1
            return self.typed_chunks >= self.max_typed_chunks
        return self.typed_chunks > 0 or self.steps >= self.max_steps


def _extract_handoff_args(message: Dict[str, Any]) -> Dict[str, Any]:
    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        fn = first.get("function") if isinstance(first, dict) else None
        raw_args = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise PlannerError(f"invalid handoff JSON arguments: {exc}") from exc
            if isinstance(parsed, dict):
                return parsed
        raise PlannerError("planner returned an unreadable tool call")

    content = message.get("content")
    if isinstance(content, str):
        text = content.strip()
        match = _CODE_FENCE_RE.match(text)
        if match:
            text = match.group(1).strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise PlannerError(f"planner returned invalid JSON content: {exc}") from exc
            if isinstance(parsed, dict):
                return parsed
    raise PlannerError("planner reply did not contain a handoff tool call")


class PlannerClient:
    """Talks to one OpenAI-compatible vision chat completions endpoint.

    Only the current user message carries an image; prior turns are stored as
    text-only tool exchanges so single-image vision servers work across long
    episodes without accumulating screenshots.
    """

    def __init__(
        self,
        url: str,
        model: str,
        *,
        api_key: str = "",
        max_tokens: int = DEFAULT_PLANNER_MAX_TOKENS,
        timeout_s: float = 45.0,
        max_history_turns: int = 6,
    ) -> None:
        self.endpoint = chat_completions_url(url)
        clean_model = str(model or "").strip()
        if not clean_model:
            raise PlannerError("planner model must not be empty")
        self.model = clean_model
        self.max_tokens = max(256, int(max_tokens))
        self.timeout_s = float(timeout_s)
        self.max_history_turns = max(1, int(max_history_turns))
        self._session = requests.Session()
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"
        self._turn = 0
        self._history: List[Dict[str, Any]] = []
        self._notes: List[str] = []

    def reset(self) -> None:
        """Clear prior turn history before a new episode."""
        self._turn = 0
        self._history = []
        self._notes = []

    def check(self) -> float:
        """Send a minimal text ping and return round-trip latency in ms."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 16,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            resp = self._session.post(self.endpoint, json=payload, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise PlannerError(f"planner not reachable at {self.endpoint}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("choices"), list) or not data["choices"]:
            raise PlannerError(f"unexpected planner check response from {self.endpoint}")
        return (time.perf_counter() - t0) * 1000.0

    def plan(
        self,
        frame_jpeg: bytes,
        objective: str,
        *,
        step: int = 0,
        desktop: str = "desktop",
        cursor_norm: Optional[Tuple[float, float]] = None,
    ) -> PlannerReply:
        """Ask the planner for the next directive from the current frame."""
        self._turn += 1
        turn = self._turn
        cursor_text = (
            f"[{cursor_norm[0]:.3f}, {cursor_norm[1]:.3f}]" if cursor_norm is not None else "unknown"
        )
        recent = " | ".join(self._notes[-4:]) if self._notes else "(none yet)"
        user_text = (
            f"Turn {turn} (motor_step={step}, desktop={desktop}, cursor={cursor_text})\n"
            f"Objective: {objective}\n"
            f"Recent directives: {recent}\n"
            "Inspect the screenshot and call `handoff` once."
        )
        image_url = "data:image/jpeg;base64," + base64.b64encode(frame_jpeg).decode("ascii")
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            *self._history,
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": [_HANDOFF_TOOL],
            "max_tokens": self.max_tokens,
            "temperature": 0.2,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            resp = self._session.post(self.endpoint, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise PlannerError(f"planner request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PlannerError("unexpected planner response shape") from exc
        if not isinstance(message, dict):
            raise PlannerError("unexpected planner message shape")

        raw_args = _extract_handoff_args(message)
        mode, directive, until, point, complete = parse_handoff(raw_args)

        call_id = f"call_{turn}"
        tool_calls = message.get("tool_calls") or []
        if isinstance(tool_calls, list) and tool_calls and isinstance(tool_calls[0], dict):
            call_id = str(tool_calls[0].get("id") or call_id)
        if directive:
            self._notes.append(f"t{turn}:{directive[:90]}")
        self._history.extend(
            [
                {"role": "user", "content": user_text},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "handoff",
                                "arguments": json.dumps(raw_args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": f"handoff accepted turn={turn} mode={mode}",
                },
            ]
        )
        limit = self.max_history_turns * 3
        if len(self._history) > limit:
            self._history = self._history[-limit:]

        return PlannerReply(
            mode=mode,
            directive=directive,
            until=until,
            point=point,
            complete=complete,
            latency_ms=latency_ms,
        )
