"""Tests for the optional OpenAI-compatible vision planner."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from openskydive.cli import _build_planner, build_parser
from openskydive.desktop.base import Desktop
from openskydive.motor import MotorReply
from openskydive.planner import (
    DirectiveBudget,
    PlannerClient,
    PlannerError,
    PlannerReply,
    chat_completions_url,
    parse_handoff,
)
from openskydive.protocol import Action
from openskydive.runner import RunConfig, run

S, P, E = "<|action_start|>", "<|action_sep|>", "<|action_end|>"


def chunk(header, *groups, thought=""):
    groups = list(groups) + [""] * (6 - len(groups))
    prefix = f"<|thought_start|>{thought}<|thought_end|>" if thought else ""
    return prefix + S + header + "".join(P + g for g in groups) + E


class FakeDesktop(Desktop):
    name = "fake"

    def __init__(self, size=(1920, 1080), cursor=(960, 540)):
        self.size = size
        self.cursor = cursor
        self.events = []

    def screen_size(self):
        return self.size

    def cursor_pos(self):
        return self.cursor

    def grab(self):
        return Image.new("RGB", self.size, (40, 60, 80))

    def move_to(self, x, y):
        self.cursor = (x, y)
        self.events.append(("move", x, y))

    def button(self, name, down):
        self.events.append(("button", name, down))

    def key(self, name, down):
        self.events.append(("key", name, down))

    def scroll(self, clicks):
        self.events.append(("scroll", clicks))


class ScriptedMotor:
    url = "fake://motor"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.resets = 0
        self.hints = []

    def health(self):
        return {"status": "ok"}

    def reset(self):
        self.resets += 1

    def act(self, frame_jpeg, objective, *, hint=None, action_only=False):
        self.hints.append(hint)
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return MotorReply(text=reply, latency_ms=1.0)


class ScriptedPlanner:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.resets = 0

    def reset(self):
        self.resets += 1

    def plan(self, frame_jpeg, objective, *, step=0, desktop="desktop", cursor_norm=None):
        assert frame_jpeg[:2] == b"\xff\xd8"
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


def test_chat_completions_url_normalization():
    assert chat_completions_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080/v1/chat/completions"
    assert chat_completions_url("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080/v1/chat/completions"
    assert chat_completions_url("https://api.example.com/v1/chat/completions") == (
        "https://api.example.com/v1/chat/completions"
    )
    for bad in ("", "ftp://host/v1", "/relative/path", "http://"):
        with pytest.raises(PlannerError):
            chat_completions_url(bad)


def test_parse_handoff_valid_and_invalid():
    mode, directive, until, point, complete = parse_handoff(
        {"mode": "ACT", "directive": " Click Save ", "until": " dialog closes ", "point": [0.25, 0.5]}
    )
    assert (mode, directive, until, point, complete) == (
        "ACT",
        "Click Save",
        "dialog closes",
        (0.25, 0.5),
        False,
    )
    done = parse_handoff({"mode": "DONE_QUIET", "directive": "Saved", "complete": True})
    assert done == ("DONE_QUIET", "Saved", "", None, True)

    for bad in (
        "not a dict",
        {"mode": "PAUSE", "directive": "wait"},
        {"mode": "ACT", "directive": "  "},
        {"mode": "ACT", "directive": "go", "complete": True},
        {"mode": "DONE_QUIET", "directive": "done", "complete": False},
        {"mode": "DONE_QUIET", "directive": "done", "point": [0.5, 0.5]},
        {"mode": "ACT", "directive": "go", "point": [1.2, 0.5]},
        {"mode": "ACT", "directive": "go", "point": [True, 0.5]},
    ):
        with pytest.raises(PlannerError):
            parse_handoff(bad)


def test_directive_budget_releases_on_terminal_and_allows_typing():
    b = DirectiveBudget(max_steps=6, max_typed_chunks=12)
    # Plain typing continues across chunks.
    assert not b.step(Action(0, 0, 0, tuple([frozenset({"h"})] + [frozenset()] * 5)), "move_or_key")
    assert not b.step(Action(0, 0, 0, tuple([frozenset({"i"})] + [frozenset()] * 5)), "move_or_key")
    # Enter ends the directive immediately.
    assert b.step(Action(0, 0, 0, tuple([frozenset({"enter"})] + [frozenset()] * 5)), "move_or_key")

    b.reset()
    # Motor sub-step DONE ends the current directive so the planner re-checks.
    assert b.step(Action(0, 0, 0, tuple([frozenset()] * 6), thought="Done clicking. DONE"), "move_or_key")

    b.reset()
    # Pure mouse move stops at max_steps.
    for _ in range(5):
        assert not b.step(Action(10, 0, 0, tuple([frozenset()] * 6)), "move_or_key")
    assert b.step(Action(10, 0, 0, tuple([frozenset()] * 6)), "move_or_key")


def test_planner_client_single_image_history_and_json_fallback():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append((self.path, self.headers.get("Authorization"), body))
            if len(seen) == 1:
                reply = {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "handoff",
                                    "arguments": json.dumps({
                                        "mode": "ACT",
                                        "directive": "Click Save",
                                        "point": [0.5, 0.5],
                                    }),
                                },
                            }],
                        }
                    }]
                }
            else:
                reply = {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": '```json\n{"mode":"DONE_QUIET","directive":"Saved","complete":true}\n```',
                        }
                    }]
                }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        client = PlannerClient(
            f"http://127.0.0.1:{srv.server_address[1]}/v1",
            "vision-model",
            api_key="test-token",
            max_tokens=2048,
        )
        r1 = client.plan(b"\xff\xd8first", "Save file", step=0, cursor_norm=(0.1, 0.2))
        assert r1.mode == "ACT" and not r1.complete
        assert r1.hint == "Next step: Click Save | Target location: (50% from left, 50% from top)"

        r2 = client.plan(b"\xff\xd8second", "Save file", step=2)
        assert r2.mode == "DONE_QUIET" and r2.complete and r2.hint is None

        assert seen[0][0] == "/v1/chat/completions"
        assert seen[0][1] == "Bearer test-token"
        assert seen[0][2]["max_tokens"] == 2048

        # Turn 2 keeps only the current message's image.
        images = 0
        for msg in seen[1][2]["messages"]:
            if isinstance(msg.get("content"), list):
                images += sum(1 for p in msg["content"] if p.get("type") == "image_url")
        assert images == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_runner_releases_slice5_hold_and_completes_on_planner_done(tmp_path):
    desktop = FakeDesktop()
    motor = ScriptedMotor([
        chunk("10 0 0", "", "", "", "", "", " LB"),          # held on slice 5
        chunk("0 0 0", thought="Clicked button. DONE"),        # motor sub-step DONE
        chunk("0 0 0", " A"),                                  # typing continues
        chunk("0 0 0", " Enter"),                              # terminal key ends directive
    ])
    planner = ScriptedPlanner([
        PlannerReply(mode="ACT", directive="Click Save", point=(0.5, 0.5)),
        PlannerReply(mode="ACT", directive="Wait briefly"),
        PlannerReply(mode="ACT", directive="Type A and press Enter"),
        PlannerReply(mode="DONE_QUIET", directive="Task finished", complete=True),
    ])
    cfg = RunConfig(
        objective="Save the document",
        countdown_s=0,
        settle_s=0,
        planner_settle_s=0,
        slice_s=0.0,
        max_seconds=5,
        run_dir=tmp_path,
    )
    result = run(desktop, motor, cfg, planner=planner, log=lambda _m: None)
    assert result.reason == "planner_done"
    assert result.steps == 4
    assert planner.resets == 1
    assert planner.calls == 4
    # Motor resets once at start plus once per subsequent directive (turns 2 and 3).
    assert motor.resets == 3
    # Slice-5 button hold was released immediately when the click directive finished.
    button_events = [e for e in desktop.events if e[0] == "button"]
    assert button_events == [("button", "LMB", True), ("button", "LMB", False)]
    # Trace records plan events alongside steps.
    events = [json.loads(line)["event"] for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert events.count("plan") == 4
    assert events[-1] == "stop"


def test_cli_build_planner_reads_env_key(monkeypatch):
    parser = build_parser()
    monkeypatch.setenv("MY_KEY", "secret-val")
    args = parser.parse_args([
        "run",
        "Open Notes",
        "--planner-url",
        "http://127.0.0.1:8080/v1",
        "--planner-model",
        "test-vision",
        "--planner-api-key-env",
        "MY_KEY",
    ])
    planner = _build_planner(args)
    assert planner is not None
    assert planner.endpoint == "http://127.0.0.1:8080/v1/chat/completions"
    assert planner.model == "test-vision"
    assert planner._session.headers["Authorization"] == "Bearer secret-val"

    missing_model = parser.parse_args(["run", "Open Notes", "--planner-url", "http://127.0.0.1:8080/v1"])
    with pytest.raises(PlannerError):
        _build_planner(missing_model)
