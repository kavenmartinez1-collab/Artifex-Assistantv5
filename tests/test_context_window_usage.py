"""The window beside the token count: x_usage.context_window on the chat
stream's last chunk, and the context reading kept with a server-side chat
session (the web clients' context bars)."""
import asyncio
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import chat_jobs, server
from api.session_api import clean_context, register_session_routes, write_session


def _last_usage(monkeypatch, engine, usage):
    def fake_stream(engine_, messages, max_tokens, temperature, out_queue, *a, **k):
        out_queue.put(("content", "Hello."))
        out_queue.put(("usage", usage))
        server._finish_queue(out_queue)

    monkeypatch.setattr(server, "_stream_transformers_raw", fake_stream)
    monkeypatch.setattr(server, "_get_engine", lambda *a, **k: engine)
    monkeypatch.setattr(server, "_clamp_max_tokens", lambda m, mt, b, c: mt)

    async def run():
        out = []
        async for chunk in server._stream_with_tools(
                [{"role": "user", "content": "hi"}], "m", 64, 0.7, {}, False, "llama_cpp"):
            out.append(chunk)
        return out

    chunks = asyncio.run(run())
    final = [json.loads(c[6:]) for c in chunks
             if c.startswith("data: {") and "x_usage" in c]
    assert final, chunks
    return final[-1]["x_usage"]


class _Engine:
    native_tools = False

    def __init__(self, cap, loaded):
        self._configured_num_ctx = cap
        self._loaded = loaded

    def get_context_size(self):
        return self._loaded


def test_stream_usage_reports_the_configured_cap_as_the_window(monkeypatch):
    # Loaded at a 32K tier, configured cap 64K: the window is the cap, the
    # same number /v1/models gives as x_context_length.
    us = _last_usage(monkeypatch, _Engine(65536, 32768),
                     {"prompt_tokens": 1000, "completion_tokens": 200})
    assert us["context_window"] == 65536
    assert us["context_tokens"] == 1200


def test_stream_usage_falls_back_to_the_loaded_size(monkeypatch):
    us = _last_usage(monkeypatch, _Engine(None, 16384),
                     {"prompt_tokens": 10, "completion_tokens": 5})
    assert us["context_window"] == 16384


def test_ollama_window_is_the_most_num_ctx_can_grow_to(monkeypatch):
    # The per-request num_ctx is sized to the prompt (x1.3, next bucket), so
    # it would show a nearly full bar on a window that can still grow.
    asked = {}

    def fake(model, est, cfg):
        asked["est"] = est
        return 32768
    monkeypatch.setattr("core.ollama_ctx.compute_safe_ctx", fake)
    assert server._ollama_window("m", {}) == 32768 and asked["est"] > 1_000_000
    assert server._usage_context_window("ollama", {"context_window": 32768}) == 32768
    assert server._usage_context_window("ollama", {}) == 0


def test_session_keeps_a_clean_context_reading(tmp_path):
    app = FastAPI()
    register_session_routes(app, check_auth=lambda r: True, session_dir=str(tmp_path))
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    with TestClient(app) as c:
        ctx = {"used": 1200, "window": 65536, "messages": 2, "model": "q", "junk": "x"}
        assert c.put("/v1/sessions/abcdef12", json={"messages": msgs, "context": ctx}).status_code == 200
        got = c.get("/v1/sessions/abcdef12").json()["context"]
        assert got == {"used": 1200, "window": 65536, "messages": 2, "model": "q", "estimated": False}
        # Malformed or absent: no context key, the session still saves.
        c.put("/v1/sessions/abcdef12", json={"messages": msgs, "context": {"used": "lots"}})
        assert "context" not in c.get("/v1/sessions/abcdef12").json()
    assert clean_context(None) is None and clean_context({"used": True}) is None


def test_a_finished_chat_job_saves_its_context_reading(tmp_path):
    chat_jobs._jobs.clear()
    app = FastAPI()

    async def prepare(req):
        return "test-model"

    def stream_factory(req, model):
        async def gen():
            yield "data: " + json.dumps({"choices": [{"delta": {"content": "ok"}}]}) + "\n\n"
            yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                                         "x_usage": {"prompt_tokens": 900, "completion_tokens": 50,
                                                     "context_tokens": 950,
                                                     "context_window": 32768}}) + "\n\n"
        return gen()

    chat_jobs.register_chat_job_routes(app, check_auth=lambda r: True, prepare=prepare,
                                       stream_factory=stream_factory, session_dir=str(tmp_path))
    try:
        with TestClient(app) as c:
            job = c.post("/v1/chat/jobs", json={"messages": [{"role": "user", "content": "hi"}],
                                                "session_id": "abcdef12"}).json()["job_id"]
            import time
            for _ in range(250):
                if c.get(f"/v1/chat/jobs/{job}").json()["status"] != "running":
                    break
                time.sleep(0.02)
            for _ in range(250):          # the session write follows the status
                p = tmp_path / "api" / "abcdef12.json"
                if p.exists():
                    break
                time.sleep(0.02)
        data = json.loads((tmp_path / "api" / "abcdef12.json").read_text(encoding="utf-8"))
        assert data["context"]["used"] == 950
        assert data["context"]["window"] == 32768
        assert data["context"]["messages"] == 2
    finally:
        for j in chat_jobs._jobs.values():
            j._stop.set()
        chat_jobs._jobs.clear()


def test_write_session_without_context_has_no_context_key(tmp_path):
    assert write_session(str(tmp_path), "abcdef12", [{"role": "user", "content": "hi"}])
    data = json.loads((tmp_path / "api" / "abcdef12.json").read_text(encoding="utf-8"))
    assert "context" not in data
