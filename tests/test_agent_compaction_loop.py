"""2026-12-01 Inkling bench: a failed model synopsis + a key-point fallback that
folded nothing were retried EVERY round, each a fresh ~37K-token prefill
(~6.5 min on Inkling) - 66 of a 126-minute run. Also a grep alternation
`\\.s14661\\|...` was blocked as a rooted path."""
from core.agent_loop import AgentRunner, AutonomyLevel, RunConfig
from core.inference import _count_tokens
from core.sandbox.fs_sandbox import _path_candidates

SUMMARY = "- summary line that is long enough to be accepted as a synopsis"


class Eng:
    model_name = "fake"

    def __init__(self, replies, ctx=98304, reasoning_always=False):
        self.replies = list(replies)
        self.ctx = ctx
        self.calls = []
        self._last_gen_stats = {}
        self._reasoning_always = reasoning_always

    def get_context_size(self):
        return self.ctx

    def generate_streaming(self, messages, max_tokens=0, temperature=0.0,
                           on_token=None, **kw):
        self.calls.append({"messages": list(messages), "max_tokens": max_tokens, "kw": kw})
        r = self.replies.pop(0) if self.replies else ""
        if on_token and r:
            on_token(r)
        return r


def _hist(n=12, size=20000):
    h = [{"role": "system", "content": "s"}, {"role": "user", "content": "goal"}]
    h += [{"role": "assistant" if i % 2 else "user", "content": "y" * size} for i in range(n)]
    return h


def _runner(eng):
    return AgentRunner(eng, build_system_prompt=lambda: "sys",
                       config=RunConfig(max_tokens=12288))


def test_synopsis_is_the_next_turn_of_the_cached_prompt():
    eng = Eng([SUMMARY])
    r = _runner(eng)
    last = _hist()[:-1]
    r._last_active = last
    r._last_gen_kwargs = {"tools": ["t"], "enable_thinking": True}
    out = r._model_compact(_hist(), 98304)
    assert out is not None and SUMMARY in out[2]["content"]
    assert len(eng.calls) == 1
    call = eng.calls[0]
    assert call["messages"][:-1] == last                 # same prefix -> prompt cache
    assert "CONTEXT COMPACTION" in call["messages"][-1]["content"]
    assert call["kw"] == {"tools": ["t"], "enable_thinking": True}
    assert call["max_tokens"] == 12288                   # room for a think block


def test_think_only_cached_reply_falls_back_to_transcript():
    eng = Eng(["<think>long reasoning, no answer</think>", SUMMARY])
    r = _runner(eng)
    r._last_active = _hist()[:-1]
    out = r._model_compact(_hist(), 98304)
    assert out is not None and len(eng.calls) == 2
    assert "Summarize this earlier portion" in eng.calls[1]["messages"][-1]["content"]


def test_reasoning_always_engine_gets_extra_summary_room():
    plain, always = Eng([SUMMARY]), Eng([SUMMARY], reasoning_always=True)
    _runner(plain)._model_compact(_hist(), 98304)
    _runner(always)._model_compact(_hist(), 98304)
    assert always.calls[0]["max_tokens"] == plain.calls[0]["max_tokens"] + 2048


def test_failed_compaction_is_not_retried_every_round():
    eng = Eng([])                 # every synopsis comes back empty
    r = _runner(eng)
    # few, huge messages: over the trigger, but key points have nothing to fold
    hist = _hist(n=3, size=120000)
    new, did = r._compact_if_needed(hist, 98304, 15)
    assert not did and new == hist
    first = len(eng.calls)
    assert first >= 1 and r._compact_hold > _count_tokens(hist)
    for _ in range(5):            # the next rounds, history barely grown
        hist = hist + [{"role": "user", "content": "z" * 400}]
        r._compact_if_needed(hist, 98304, 15)
    assert len(eng.calls) == first
    # once the history has grown past the hold, it tries again
    hist = hist + [{"role": "user", "content": "z" * (r._compact_hold * 4)}]
    r._compact_if_needed(hist, 98304, 15)
    assert len(eng.calls) > first


def test_successful_compaction_clears_the_hold():
    eng = Eng([SUMMARY])
    r = _runner(eng)
    r._compact_hold = 1
    hist = _hist(n=20)            # over the trigger (~70K of a 98K window)
    new, did = r._compact_if_needed(hist, 98304, 15)
    assert did and r._compact_hold == 0
    assert _count_tokens(new) < _count_tokens(hist)


def test_round_records_prompt_for_the_cached_synopsis():
    eng = Eng(['@done("ok")'])
    r = AgentRunner(eng, build_system_prompt=lambda: "sys",
                    config=RunConfig(autonomy=AutonomyLevel.FULL_AUTO))
    r.run("Hi", [{"role": "system", "content": "sys"}, {"role": "user", "content": "goal"}])
    assert r._last_active and r._last_active[-1]["role"] == "user"


def test_grep_alternation_escape_is_not_a_rooted_path():
    assert not [c for c in _path_candidates('grep -rn "\\.s14661\\|\\.s26051" .')
                if c[:1] in "/\\"]


def test_rooted_path_before_a_pipe_still_found():
    assert "\\Windows\\win.ini\\" in _path_candidates("cat \\Windows\\win.ini\\|x")
