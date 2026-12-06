"""RunConfig.keep_reasoning_chars: each round's thinking goes back with its
assistant turn as reasoning_content (model entry key "keep_reasoning")."""
import pytest

from core.inference import _count_tokens, strip_think_blocks


def _run(tmp_path, monkeypatch, keep, replies, preserve=None):
    from core.agent_loop import AgentRunner, AutonomyLevel, Decision, RunConfig
    from core.sandbox import clear_policy_hooks
    clear_policy_hooks()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("core.agent_loop.run_agent_action", lambda a, **kw: (True, "ok"))
    seen = []

    class Eng:
        stream_starts_in_think = False
        if preserve is not None:
            keep_reasoning = preserve

        def get_context_size(self):
            return 32768

        def generate_streaming(self, messages, max_tokens=0, temperature=0.0, on_token=None, **kw):
            seen.append([dict(m) for m in messages])
            r = replies.pop(0) if replies else '@done("x")'
            if on_token:
                on_token(r)
            return strip_think_blocks(r)   # as LlamaCppEngine returns it

    cfg = RunConfig.default(AutonomyLevel.FULL_AUTO)
    cfg.max_rounds = 4
    cfg.auto_verify = False
    cfg.keep_reasoning_chars = keep
    runner = AgentRunner(Eng(), build_system_prompt=lambda: "SYS", emit=lambda e: None,
                         request_approval=lambda a, d, r: Decision.APPROVE, config=cfg)
    runner.run("do it", [])
    clear_policy_hooks()
    return seen


def _assistants(msgs):
    return [m for m in msgs if m.get("role") == "assistant"]


@pytest.mark.parametrize("keep", [0, 8000])
def test_thinking_goes_back_only_when_on(tmp_path, monkeypatch, keep):
    seen = _run(tmp_path, monkeypatch, keep,
                ["<think>plan: list files first</think>```bash\necho hi\n```", '@done("ok")'])
    prev = _assistants(seen[1])
    assert prev and "plan:" not in prev[-1]["content"]
    if keep:
        assert prev[-1]["reasoning_content"] == "plan: list files first"
    else:
        assert "reasoning_content" not in prev[-1]


def test_round_without_thinking_adds_no_key(tmp_path, monkeypatch):
    seen = _run(tmp_path, monkeypatch, 8000, ["```bash\necho hi\n```", '@done("ok")'])
    assert "reasoning_content" not in _assistants(seen[1])[-1]


def test_long_thinking_keeps_head_and_tail(tmp_path, monkeypatch):
    long = "HEAD " + "x" * 5000 + " TAIL-DECISION"
    seen = _run(tmp_path, monkeypatch, 1000,
                [f"<think>{long}</think>```bash\necho hi\n```", '@done("ok")'])
    kept = _assistants(seen[1])[-1]["reasoning_content"]
    assert len(kept) <= 1000
    assert kept.startswith("HEAD ") and kept.endswith("TAIL-DECISION")
    assert "shortened" in kept


@pytest.mark.parametrize("preserve,kept", [(True, True), (False, False), (None, False)])
def test_default_follows_the_model_entry(tmp_path, monkeypatch, preserve, kept):
    """keep_reasoning_chars None (the default) = on only for an engine whose
    entry sets keep_reasoning; an engine without the attribute = off."""
    from core.agent_loop import RunConfig
    assert RunConfig().keep_reasoning_chars is None
    seen = _run(tmp_path, monkeypatch, None,
                ["<think>plan A</think>```bash\necho hi\n```", '@done("ok")'], preserve=preserve)
    prev = _assistants(seen[1])[-1]
    assert (prev.get("reasoning_content") == "plan A") is kept


def test_explicit_zero_beats_the_model_entry(tmp_path, monkeypatch):
    seen = _run(tmp_path, monkeypatch, 0,
                ["<think>plan A</think>```bash\necho hi\n```", '@done("ok")'], preserve=True)
    assert "reasoning_content" not in _assistants(seen[1])[-1]


def test_engine_reads_the_entry_key():
    from core.engine_llama_cpp import LlamaCppEngine
    assert LlamaCppEngine("t", {"path": "/fake/m.gguf", "keep_reasoning": True}).keep_reasoning is True
    assert LlamaCppEngine("t", {"path": "/fake/m.gguf"}).keep_reasoning is False


def test_catalog_turns_it_on_for_the_thinking_models():
    import json
    import pathlib
    cat = json.loads((pathlib.Path(__file__).parent.parent / "installer" / "catalog.json")
                     .read_text(encoding="utf-8"))
    # Every catalog chat model is a Qwen3.5+ or Inkling 2 build, whose
    # templates render earlier thinking (checked 2026-12-06 from the GGUFs).
    # A model whose template ignores it (Gemma 4) must not be switched on.
    off = [m["id"] for m in cat["chat_models"]
           if not (m.get("engine") or {}).get("keep_reasoning")]
    assert off == []
    assert not any("gemma" in m["id"] for m in cat["chat_models"])


def test_reasoning_counts_toward_context():
    plain = {"role": "assistant", "content": "ok"}
    withr = {**plain, "reasoning_content": "r" * 4000}
    assert _count_tokens([withr]) >= _count_tokens([plain]) + 900
