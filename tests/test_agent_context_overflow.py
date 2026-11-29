"""Tests for the agent's context-overflow handling (2026-11-04).

The failure these guard against: a long native-tools agent run on Strata
(no /tokenize) grew past 131072 real tokens while the chars/4 estimate,
which skipped tool-call arguments, still said it fit. Compaction never
fired, the engine answered 400, and every follow-up message failed the same
way because the run ended instead of folding its history.
"""

import pytest

from core.agent_loop import (
    AgentRunner, RunConfig, AutonomyLevel, _overflow_prompt_tokens,
)
from core.inference import (
    _count_tokens, context_input_budget, ensure_context_fit,
)
from core.sandbox import clear_policy_hooks


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_policy_hooks()
    AgentRunner._TOK_SCALE_BY_MODEL.clear()   # the learned scale is per process
    yield
    clear_policy_hooks()
    AgentRunner._TOK_SCALE_BY_MODEL.clear()


class TestCountsToolCalls:
    def test_tool_call_arguments_are_counted(self):
        script = "print('x')\n" * 400        # 4400 chars ~ 1100 tok
        msg = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "run_python",
                          "arguments": '{"code": %r}' % script}}]}
        assert _count_tokens([msg]) >= 1100

    def test_dict_arguments_are_counted(self):
        msg = {"role": "assistant", "content": "ok", "tool_calls": [
            {"function": {"name": "write_file",
                          "arguments": {"content": "y" * 4000}}}]}
        assert _count_tokens([msg]) >= 1000

    def test_plain_messages_unchanged(self):
        assert _count_tokens([{"role": "user", "content": "a" * 400}]) == 100


class TestOverflowParse:
    def test_strata_message(self):
        err = ('llama-server error (400): {"error": {"type": '
               '"invalid_request_error", "message": "request exceeds the '
               'context window: prompt (131239 tokens) leaves no room to '
               'answer in the context (131072); requests are never truncated"}}')
        assert _overflow_prompt_tokens(err) == 131239

    def test_llama_server_message(self):
        err = ('llama-server error (400): {"error": {"code": 400, "message": '
               '"the request exceeds the available context size, try '
               'increasing it", "type": "exceed_context_size_error", '
               '"n_prompt_tokens": 40100, "n_ctx": 32768}}')
        assert _overflow_prompt_tokens(err) == 40100

    def test_other_errors(self):
        assert _overflow_prompt_tokens("HTTP Error 500: boom") == 0
        assert _overflow_prompt_tokens('{"n_prompt_tokens": 5}') == 0
        assert _overflow_prompt_tokens("") == 0


class TestScaledPreflight:
    def test_scale_trims_what_the_heuristic_lets_through(self):
        ctx, mt = 32768, 2048
        budget = context_input_budget(ctx, mt)
        msgs = [{"role": "system", "content": "sys"}] + [
            {"role": "user" if i % 2 else "assistant",
             "content": "w" * int(budget * 0.9 * 4 / 20)} for i in range(20)]
        _, info = ensure_context_fit(msgs, ctx, mt)
        assert not info["trimmed"]                 # fits by chars/4
        out, info = ensure_context_fit(msgs, ctx, mt, scale=1.5)
        assert info["trimmed"]
        assert _count_tokens(out) * 1.5 <= budget


class UndercountingEngine:
    """Counts the prompt 1.6x what chars/4 says, like Strata on a native
    run, and refuses anything that leaves no room to answer."""
    RATIO = 1.6

    def __init__(self, ctx):
        self.ctx = ctx
        self.agent_calls = 0
        self.refused = 0

    def get_context_size(self):
        return self.ctx

    def generate_streaming(self, messages, max_tokens=0, temperature=0.0,
                           on_token=None, **kw):
        real = int(_count_tokens(messages) * self.RATIO)
        if real + max_tokens > self.ctx:
            self.refused += 1
            raise RuntimeError(
                'llama-server error (400): {"error": {"type": '
                '"invalid_request_error", "message": "request exceeds the '
                f'context window: prompt ({real} tokens) leaves no room to '
                f'answer in the context ({self.ctx}); requests are never '
                'truncated"}}')
        if max_tokens == 768:   # the compaction synopsis
            r = "- summary of the earlier session: read files, wrote notes.md"
        else:
            self.agent_calls += 1
            r = '@done("recovered")'
        if on_token:
            on_token(r)
        return r


def _long_history(ctx, max_tokens, frac):
    budget = context_input_budget(ctx, max_tokens)
    per = int(budget * frac * 4 / 30)
    hist = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "first goal"}]
    for i in range(30):
        hist.append({"role": "assistant" if i % 2 else "user",
                     "content": f"{i} " + "z" * per})
    return hist


def test_overflow_compacts_and_retries_instead_of_failing():
    ctx = 32768
    cfg = RunConfig(autonomy=AutonomyLevel.FULL_AUTO)
    eng = UndercountingEngine(ctx)
    events = []
    runner = AgentRunner(eng, build_system_prompt=lambda: "sys",
                         emit=events.append, config=cfg)
    # Under the compaction trigger by the estimate, far over ctx for real.
    # (0.65: since the proactive model compaction landed, 0.8 crosses the
    # trigger by the estimate alone and never reaches the engine's refusal.)
    hist = _long_history(ctx, cfg.max_tokens, 0.65)
    res = runner.run("Hi", hist)

    assert res.status == "done"
    assert res.summary == "recovered"
    assert eng.refused == 1
    assert runner._tok_scale >= UndercountingEngine.RATIO
    assert any("COMPACTED SUMMARY" in str(m.get("content")) for m in hist)
    assert any(e.kind == "compacted" and "context overflow" in e.reason
               for e in events)


def test_learned_scale_compacts_before_the_next_overflow():
    ctx = 32768
    cfg = RunConfig(autonomy=AutonomyLevel.FULL_AUTO)
    runner = AgentRunner(UndercountingEngine(ctx),
                         build_system_prompt=lambda: "sys", config=cfg)
    plain = runner._compact_trigger(ctx)
    runner._tok_scale = 1.6
    assert abs(runner._compact_trigger(ctx) - plain / 1.6) <= 1


def test_non_overflow_error_still_stops():
    class Broken:
        def get_context_size(self):
            return 8192

        def generate_streaming(self, *a, **kw):
            raise RuntimeError("HTTP Error 500: boom")

    runner = AgentRunner(Broken(), build_system_prompt=lambda: "sys",
                         config=RunConfig(autonomy=AutonomyLevel.FULL_AUTO))
    res = runner.run("goal", [])
    assert res.status == "stopped:error:RuntimeError"
