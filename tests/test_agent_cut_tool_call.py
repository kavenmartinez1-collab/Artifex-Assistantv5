"""A tool call cut off by max_tokens (2026-12-11).

A desktop agent run on Qwen4 wrote a whole game page in one write_file call.
The Qt agent view used the chat mode's 2-4K completion budget, the reply ran
out mid-file, and llama-server answered HTTP 500 "Failed to parse tool call
arguments as JSON". The run ended with that error. Now the agent views get
the API's budget, and a cut-off call is retried with a note to write the file
in parts.
"""

import json

import pytest

from core.agent_loop import (
    AgentRunner, AutonomyLevel, Decision, RunConfig, AGENT_REPLY_TOKENS,
    _is_cut_tool_call, agent_reply_tokens,
)
from core.sandbox import clear_policy_hooks

CUT_ERROR = RuntimeError(
    'llama-server error (500): {"error":{"code":500,"message":"Failed to parse '
    "tool call arguments as JSON: [json.exception.parse_error.101] parse error "
    "at line 1, column 4443: syntax error while parsing value - invalid string: "
    'missing closing quote","type":"server_error"}}')


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_policy_hooks()
    yield
    clear_policy_hooks()


def _call(name, **args):
    return {"id": f"id_{name}", "name": name, "arguments": json.dumps(args)}


class ScriptedEngine:
    """Native-tools engine; a script entry that is an exception is raised."""
    native_tools = True

    def __init__(self, script):
        self.script = list(script)
        self.seen_messages = []
        self.max_tokens_seen = []
        self._last_gen_stats = {}

    def get_context_size(self):
        return 8192

    def generate_streaming(self, messages, max_tokens=0, temperature=0.0,
                           on_token=None, tools=None, **kw):
        self.seen_messages.append([dict(m) for m in messages])
        self.max_tokens_seen.append(max_tokens)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        text, calls = step
        self._last_gen_stats = {"tool_calls": calls}
        if on_token and text:
            on_token(text)
        return text


def _runner(engine, monkeypatch, ran):
    def fake_run(a, **kw):
        ran.append(a)
        return True, f"out:{a.display}"
    monkeypatch.setattr("core.agent_loop.run_agent_action", fake_run)
    cfg = RunConfig.default(AutonomyLevel.FULL_AUTO)
    cfg.max_rounds = 8
    events = []
    r = AgentRunner(engine, build_system_prompt=lambda: "sys",
                    emit=events.append,
                    request_approval=lambda a, d, rr: Decision.APPROVE, config=cfg)
    return r, events


def test_detects_the_llama_server_message():
    assert _is_cut_tool_call(str(CUT_ERROR))
    assert not _is_cut_tool_call("llama-server error (500): boom")
    assert not _is_cut_tool_call("")


def test_reply_budget_matches_the_api_and_respects_the_window():
    assert AGENT_REPLY_TOKENS == 12288
    assert agent_reply_tokens() == 12288            # window not known yet
    assert agent_reply_tokens(98304) == 12288
    assert agent_reply_tokens(16384) == 8192        # half of a small window
    assert agent_reply_tokens(-1) == 12288


def test_cut_call_is_retried_with_a_write_in_parts_note(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    engine = ScriptedEngine([
        CUT_ERROR,
        ("", [_call("write_file", path="game.html", content="<html>part 1")]),
        ("", [_call("finish", summary="wrote it in parts")]),
    ])
    ran = []
    runner, events = _runner(engine, monkeypatch, ran)
    result = runner.run("write a game", [])

    assert result.status == "done"
    assert [a.type for a in ran] == ["edit_file"]
    retry = [e for e in events if e.kind == "format_retry"]
    assert retry and "cut off" in retry[0].reason
    # The multi-KB server error is not shown while a retry can still fix it.
    assert not [e for e in events if e.kind == "error"]
    # The retry round saw the note.
    notes = [m["content"] for m in engine.seen_messages[1] if m["role"] == "user"]
    assert any("TOOL CALL CUT OFF" in n and "edit_file" in n for n in notes)


def test_cut_call_gives_up_after_two_retries(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    engine = ScriptedEngine([CUT_ERROR, CUT_ERROR, CUT_ERROR])
    ran = []
    runner, events = _runner(engine, monkeypatch, ran)
    result = runner.run("write a game", [])

    assert result.status == "stopped:error:RuntimeError"
    assert ran == []
    assert len([e for e in events if e.kind == "format_retry"]) == 2
    errors = [e for e in events if e.kind == "error"]
    assert len(errors) == 1 and "cut off" in errors[0].reason


def test_other_engine_errors_still_stop_at_once(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    engine = ScriptedEngine([RuntimeError("llama-server error (500): boom")])
    runner, events = _runner(engine, monkeypatch, [])
    result = runner.run("goal", [])
    assert result.status == "stopped:error:RuntimeError"
    assert not [e for e in events if e.kind == "format_retry"]
    assert [e.reason for e in events if e.kind == "error"] == [
        "llama-server error (500): boom"]
