"""Context bar: the shared arithmetic, and the agent loop's per-round event."""
from core import context_meter as cm
from core.agent_loop import AgentRunner, AutonomyLevel, Decision, RunConfig


def test_measure_and_wording():
    m = cm.measure(12_595, 65_536)
    assert m["left"] == 65_536 - 12_595 and abs(m["frac"] - 12_595 / 65_536) < 1e-9
    assert cm.summary(12_595, 65_536) == "Context 12.3K / 64K (19%) - 51.7K left"
    assert cm.summary(900, 32_768, estimated=True).startswith("Context ~900 / 32K")
    assert cm.measure(5, 0)["frac"] is None
    assert "window unknown" in cm.summary(5, 0)
    assert cm.measure(70_000, 65_536)["left"] == 0          # over the window: 0 left, bar full
    assert cm.measure(70_000, 65_536)["frac"] == 1.0


def test_fmt_tokens():
    assert [cm.fmt_tokens(n) for n in (0, 850, 1024, 12_595, 65_536, 131_072, 262_144, 2_097_152)] == \
        ["0", "850", "1K", "12.3K", "64K", "128K", "256K", "2.0M"]


def test_turn_used_prefers_the_servers_context_tokens():
    assert cm.turn_used({"prompt_tokens": 1000, "completion_tokens": 50}) == 1050
    # The API's summed prompt_tokens counts the history once per tool round;
    # context_tokens is the conversation itself.
    assert cm.turn_used({"prompt_tokens": 9000, "completion_tokens": 50, "context_tokens": 3050}) == 3050
    assert cm.turn_used(None) == 0


def test_text_bar_and_levels():
    assert cm.text_bar(50, 100, width=10) == "█████░░░░░"
    assert cm.text_bar(1, 100_000, width=10) == "█░░░░░░░░░"       # never empty with tokens in it
    assert cm.text_bar(0, 100, width=4) == "░░░░"
    assert cm.text_bar(10, 0) == ""
    assert [cm.level(f) for f in (None, 0.1, 0.6, 0.85, 1.0)] == ["ok", "ok", "warn", "full", "full"]


class _Engine:
    def __init__(self, replies, stats=None, ctx=16384):
        self.replies, self.stats, self.ctx = list(replies), stats, ctx

    def get_context_size(self):
        return self.ctx

    def generate_streaming(self, messages, max_tokens=0, temperature=0.0, on_token=None):
        r = self.replies.pop(0) if self.replies else '@done("x")'
        if self.stats is not None:
            self._last_gen_stats = dict(self.stats)
        if on_token:
            on_token(r)
        return r


def _run(engine, monkeypatch, context_window=0):
    monkeypatch.setattr("core.agent_loop.run_agent_action", lambda a, **k: (True, "ok"))
    cfg = RunConfig.default(AutonomyLevel.FULL_AUTO)
    cfg.max_rounds = 4
    cfg.context_window = context_window
    events = []
    AgentRunner(engine, build_system_prompt=lambda: "SYS", emit=events.append,
                request_approval=lambda a, d, r: Decision.APPROVE,
                config=cfg).run("go", [{"role": "system", "content": "x"}])
    return [e for e in events if e.kind == "context"]


def test_every_round_reports_measured_context(monkeypatch):
    eng = _Engine(['```bash\nls\n```', '@done("ok")'],
                  stats={"prompt_tokens": 4000, "completion_tokens": 96})
    ev = _run(eng, monkeypatch)
    assert [e.round for e in ev] == [1, 2]
    assert ev[0].stats == {"used": 4096, "window": 16384, "left": 12288, "estimated": False}


def test_estimated_when_the_engine_reports_nothing_and_capped_by_the_run(monkeypatch):
    ev = _run(_Engine(['@done("ok")']), monkeypatch, context_window=8192)
    assert len(ev) == 1
    s = ev[0].stats
    assert s["estimated"] is True and s["used"] > 0 and s["window"] == 8192
    assert s["left"] == 8192 - s["used"]


def test_ollama_reports_counts_and_the_most_its_window_can_grow_to(monkeypatch):
    from core.engine_ollama import OllamaEngine
    seen = {}

    def fake_ctx(model, est, cfg):
        seen["est"] = est
        return 32768
    monkeypatch.setattr("core.ollama_ctx.compute_safe_ctx", fake_ctx)
    eng = OllamaEngine.__new__(OllamaEngine)
    eng.model_name = "m"
    st = eng._done_stats({"prompt_eval_count": 3000, "eval_count": 120, "done_reason": "stop"}, 2800, {})
    assert st == {"prompt_tokens": 3000, "completion_tokens": 120, "finish_reason": "stop",
                  "context_window": 32768}
    assert seen["est"] > 1_000_000          # asked for the ceiling, not this prompt's bucket
    # A prompt served mostly from Ollama's cache counts only the new tokens.
    assert eng._done_stats({"prompt_eval_count": 40, "eval_count": 5}, 2800, {})["prompt_tokens"] == 2800
