"""Tests for llama.cpp engine — P1 features: grammar, cache_prompt, tokenize,
enable_thinking, configurable health timeout.
"""

import json
import os
import unittest
from unittest.mock import patch, MagicMock


class TestHealthTimeoutConfig(unittest.TestCase):
    """P1-T10: HEALTH_TIMEOUT is configurable via env var and per-model config."""

    def test_default_timeout_is_120(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARTIFEX_HEALTH_TIMEOUT", None)
            import importlib
            import core.engine_llama_cpp as mod
            importlib.reload(mod)
            self.assertEqual(mod.DEFAULT_HEALTH_TIMEOUT, 120)

    def test_env_var_overrides_default(self):
        with patch.dict(os.environ, {"ARTIFEX_HEALTH_TIMEOUT": "300"}):
            import importlib
            import core.engine_llama_cpp as mod
            importlib.reload(mod)
            self.assertEqual(mod.HEALTH_TIMEOUT, 300)

    def test_per_model_config_overrides_module(self):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {
            "path": "/fake/model.gguf",
            "health_timeout": 240,
        })
        self.assertEqual(engine._health_timeout, 240)

    def test_per_model_falls_back_to_module(self):
        from core.engine_llama_cpp import LlamaCppEngine, HEALTH_TIMEOUT
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        self.assertEqual(engine._health_timeout, HEALTH_TIMEOUT)


class TestDllDirs(unittest.TestCase):
    """dll_dirs reach llama-server's PATH no matter which shell launched us
    (a CUDA+ROCm split lost ROCm0 when the ROCm runtime was off PATH)."""

    def test_existing_dirs_prepended_in_order_missing_skipped(self):
        import tempfile
        from core.engine_llama_cpp import LlamaCppEngine
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            missing = os.path.join(a, "nope")
            engine = LlamaCppEngine("test", {
                "path": "/fake/model.gguf", "dll_dirs": [a, missing, b],
            })
            env = {"PATH": "orig"}
            engine._prepend_dll_dirs(env)
            self.assertEqual(env["PATH"], os.pathsep.join([a, b, "orig"]))

    def test_no_dll_dirs_leaves_path_alone(self):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        env = {"PATH": "orig"}
        engine._prepend_dll_dirs(env)
        self.assertEqual(env["PATH"], "orig")

    def test_global_dll_dirs_merged_per_model_wins(self):
        import core.config as cfgmod
        cfg = {"dll_dirs": ["G"], "models": {
            "plain": {"path": "x"}, "own": {"path": "y", "dll_dirs": ["M"]}}}
        with patch.object(cfgmod, "_load_llama_cpp_config", return_value=cfg):
            self.assertEqual(cfgmod.get_llama_cpp_model_config("plain")["dll_dirs"], ["G"])
            self.assertEqual(cfgmod.get_llama_cpp_model_config("own")["dll_dirs"], ["M"])


class TestGrammarPayload(unittest.TestCase):
    """P1-T6: Grammar and response_format pass through to llama-server payload."""

    def _make_engine(self):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        return engine

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_grammar_in_payload(self, mock_urlopen):
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "user", "content": "test"}],
            max_tokens=100, temperature=0.7,
            grammar='root ::= "yes" | "no"',
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        self.assertEqual(body["grammar"], 'root ::= "yes" | "no"')
        self.assertTrue(body["cache_prompt"])

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_response_format_in_payload(self, mock_urlopen):
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"{}"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        fmt = {"type": "json_object"}
        engine.generate_streaming(
            [{"role": "user", "content": "test"}],
            max_tokens=100, temperature=0.7,
            response_format=fmt,
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        self.assertEqual(body["response_format"], {"type": "json_object"})

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_no_grammar_when_none(self, mock_urlopen):
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "user", "content": "test"}],
            max_tokens=100, temperature=0.7,
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        self.assertNotIn("grammar", body)
        self.assertNotIn("response_format", body)


class TestMidStreamServerError(unittest.TestCase):
    """An error sent after the stream started must raise, not read as an empty reply."""

    def _engine_with_stream(self, mock_urlopen, lines):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter(lines))
        mock_urlopen.return_value = mock_resp
        return engine

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_error_chunk_raises(self, mock_urlopen):
        # llama-server's shape when a slot throws mid-generation
        engine = self._engine_with_stream(mock_urlopen, [
            b'data: {"error":{"code":500,"message":"got exception: Unexpected empty grammar stack '
            b'after accepting piece: ? (30)","type":"server_error"}}\n',
        ])
        with self.assertRaises(RuntimeError) as ctx:
            engine.generate_streaming([{"role": "user", "content": "hi"}],
                                      max_tokens=50, temperature=0.7)
        self.assertIn("empty grammar stack", str(ctx.exception))
        self.assertEqual(mock_urlopen.call_count, 1)  # not re-sent

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_error_after_tokens_raises(self, mock_urlopen):
        engine = self._engine_with_stream(mock_urlopen, [
            b'data: {"choices":[{"delta":{"content":"Let me"}}]}\n',
            b'data: {"error":"boom"}\n',
        ])
        with self.assertRaises(RuntimeError) as ctx:
            engine.generate_streaming([{"role": "user", "content": "hi"}],
                                      max_tokens=50, temperature=0.7)
        self.assertIn("boom", str(ctx.exception))

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_normal_stream_unaffected(self, mock_urlopen):
        engine = self._engine_with_stream(mock_urlopen, [
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}\n',
            b'data: [DONE]\n',
        ])
        out = engine.generate_streaming([{"role": "user", "content": "hi"}],
                                        max_tokens=50, temperature=0.7)
        self.assertEqual(out, "ok")


class TestEnableThinking(unittest.TestCase):
    """enable_thinking=False is passed to llama-server via chat_template_kwargs."""

    def _make_engine(self):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        return engine

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_thinking_disabled_sets_chat_template_kwargs(self, mock_urlopen):
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "hi"}],
            max_tokens=100, temperature=0.7,
            enable_thinking=False,
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        # enable_thinking goes through chat_template_kwargs, not a /no_think
        # text injection — the system message must be left untouched.
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["reasoning_format"], "none")
        self.assertEqual(body["messages"][0]["content"], "Be helpful.")

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_thinking_disabled_does_not_inject_system_message(self, mock_urlopen):
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=100, temperature=0.7,
            enable_thinking=False,
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        # No synthetic system message — the user message stays first.
        self.assertEqual(body["messages"][0]["role"], "user")
        self.assertEqual(body["messages"][0]["content"], "hi")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_thinking_enabled_no_injection(self, mock_urlopen):
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "hi"}],
            max_tokens=100, temperature=0.7,
            enable_thinking=True,
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        # Thinking enabled: no enable_thinking injection and no reasoning_format
        # override; only the default reasoning effort rides along.
        self.assertEqual(body["messages"][0]["content"], "Be helpful.")
        self.assertNotIn("enable_thinking", body.get("chat_template_kwargs", {}))
        self.assertNotIn("reasoning_format", body)

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_reasoning_effort_in_chat_template_kwargs(self, mock_urlopen):
        """A valid reasoning_effort rides along in chat_template_kwargs."""
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=100, temperature=0.7,
            enable_thinking=True,
            reasoning_effort="medium",
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        self.assertEqual(body["chat_template_kwargs"],
                         {"reasoning_effort": "medium"})
        # Thinking is still on — no reasoning_format override.
        self.assertNotIn("reasoning_format", body)

    def _stream_body(self, engine, **kwargs):
        """Run generate_streaming against a mocked server; return the request body."""
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        with patch("core.engine_llama_cpp.urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
            engine.generate_streaming([{"role": "user", "content": "hi"}],
                                      max_tokens=100, temperature=0.7, **kwargs)
        return json.loads(mock_urlopen.call_args[0][0].data.decode())

    def test_default_reasoning_effort_is_medium(self):
        """Without a caller choice, thinking requests are bounded at medium
        instead of the template's xhigh."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARTIFEX_REASONING_EFFORT", None)
            body = self._stream_body(self._make_engine(), enable_thinking=True)
        self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "medium"})

    def test_reasoning_effort_env_override_and_none(self):
        """$ARTIFEX_REASONING_EFFORT replaces the default; "none" sends nothing."""
        with patch.dict(os.environ, {"ARTIFEX_REASONING_EFFORT": "low"}):
            body = self._stream_body(self._make_engine(), enable_thinking=True)
        self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "low"})
        with patch.dict(os.environ, {"ARTIFEX_REASONING_EFFORT": "none"}):
            body = self._stream_body(self._make_engine(), enable_thinking=True)
        self.assertNotIn("chat_template_kwargs", body)

    def test_reasoning_effort_model_config_and_request_precedence(self):
        """A model entry's reasoning_effort beats the env; an explicit request beats both."""
        engine = self._make_engine()
        engine._configured_reasoning_effort = "xhigh"
        with patch.dict(os.environ, {"ARTIFEX_REASONING_EFFORT": "low"}):
            body = self._stream_body(engine, enable_thinking=True)
            self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "xhigh"})
            body = self._stream_body(engine, enable_thinking=True, reasoning_effort="medium")
            self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "medium"})

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_reasoning_effort_does_not_clobber_disabled_thinking(self, mock_urlopen):
        """With thinking off, the enable_thinking kwarg wins — there is no
        think block left to budget."""
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=100, temperature=0.7,
            enable_thinking=False,
            reasoning_effort="low",
        )

        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["reasoning_format"], "none")

    def test_entry_sampling_overrides_caller_preset(self):
        """An entry's "sampling" (the release's recommended settings) wins over
        the default and over a caller preset; keys it does not name pass through."""
        from core.engine_llama_cpp import LlamaCppEngine
        from core.sampling import get_preset

        def make(cfg):
            eng = LlamaCppEngine("test", cfg)
            eng._loaded = True
            eng._base_url = "http://localhost:8081"
            eng._is_server_healthy = lambda: True
            return eng

        def body_for(eng, **kwargs):
            mock_resp = MagicMock()
            mock_resp.__enter__ = MagicMock(return_value=mock_resp)
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_resp.__iter__ = MagicMock(return_value=iter([
                b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
                b'data: [DONE]\n']))
            with patch("core.engine_llama_cpp.urllib.request.urlopen", return_value=mock_resp) as m:
                eng.generate_streaming([{"role": "user", "content": "hi"}],
                                       max_tokens=100, temperature=0.7, **kwargs)
            return json.loads(m.call_args[0][0].data.decode())

        release = {"temperature": 1.0, "top_k": 50, "top_p": 1.0, "min_p": 0.0}
        eng = make({"path": "/fake/model.gguf", "sampling": release})
        for kwargs in ({}, {"sampling": get_preset("agent", seed=7)}):
            body = body_for(eng, **kwargs)
            for k, v in release.items():
                self.assertEqual(body[k], v, (k, kwargs))
        self.assertEqual(body["seed"], 7)  # not named by the entry: the caller's value stays

        # without the key nothing changes: the default preset and the positional temperature apply
        body = body_for(make({"path": "/fake/model.gguf"}))
        self.assertEqual((body["temperature"], body["top_k"], body["top_p"]), (0.7, 40, 0.9))

    def test_reasoning_always_thinking_off_drops_reasoning(self):
        """An entry with reasoning_always (the template ignores enable_thinking)
        asks for effort "none", keeps the reasoning parser on and returns only
        the answer when thinking is off; thinking-on is unchanged."""
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf", "reasoning_always": True})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        chunks = [
            b'data: {"choices":[{"delta":{"reasoning_content":"17*23 = 391."}}]}\n',
            b'data: {"choices":[{"delta":{"content":"391"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]

        def run(**kwargs):
            mock_resp = MagicMock()
            mock_resp.__enter__ = MagicMock(return_value=mock_resp)
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_resp.__iter__ = MagicMock(return_value=iter(list(chunks)))
            with patch("core.engine_llama_cpp.urllib.request.urlopen", return_value=mock_resp) as m:
                out = engine.generate_streaming([{"role": "user", "content": "hi"}],
                                                max_tokens=100, temperature=0.7, **kwargs)
            return out, json.loads(m.call_args[0][0].data.decode())

        toks = []
        out, body = run(enable_thinking=False, on_token=toks.append)
        self.assertEqual(body["chat_template_kwargs"],
                         {"enable_thinking": False, "reasoning_effort": "none"})
        self.assertNotIn("reasoning_format", body)
        self.assertEqual(out, "391")
        self.assertEqual("".join(toks), "391")
        toks = []
        out, body = run(enable_thinking=True, reasoning_effort="medium", on_token=toks.append)
        self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "medium"})
        self.assertEqual("".join(toks), "<think>17*23 = 391.</think>391")

    def test_reasoning_levels_map_to_what_the_template_accepts(self):
        """Qwen4's template accepts only off/low/high/xhigh: "medium" (Artifex's
        default) and "none" raise a template error, HTTP 500 on every request."""
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf", "reasoning_always": True,
                                         "reasoning_levels": ["off", "low", "high", "xhigh"]})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True

        def kwargs_for(**kwargs):
            mock_resp = MagicMock()
            mock_resp.__enter__ = MagicMock(return_value=mock_resp)
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_resp.__iter__ = MagicMock(return_value=iter([
                b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
                b'data: [DONE]\n']))
            with patch("core.engine_llama_cpp.urllib.request.urlopen", return_value=mock_resp) as m:
                engine.generate_streaming([{"role": "user", "content": "hi"}], max_tokens=10,
                                          temperature=0.7, **kwargs)
            return json.loads(m.call_args[0][0].data.decode())["chat_template_kwargs"]

        self.assertEqual(kwargs_for(enable_thinking=False),
                         {"enable_thinking": False, "reasoning_effort": "off"})
        for asked, sent in (("medium", "high"), ("minimal", "low"), ("low", "low"),
                            ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh")):
            self.assertEqual(kwargs_for(enable_thinking=True, reasoning_effort=asked),
                             {"reasoning_effort": sent}, asked)
        # The default (no effort asked) is "medium" unless configured: sent as "high".
        self.assertEqual(kwargs_for(enable_thinking=True), {"reasoning_effort": "high"})

    def test_reasoning_off_level_for_templates_without_off(self):
        """Muse Glimmer 1.5's template accepts only low/medium/high/xhigh and
        defaults to xhigh: a thinking-off request asks for the configured
        lightest level instead of "none" (template error) or nothing (xhigh)."""
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf", "reasoning_always": True,
                                         "reasoning_off_level": "low",
                                         "reasoning_levels": ["low", "medium", "high", "xhigh"]})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        chunks = [
            b'data: {"choices":[{"delta":{"reasoning_content":"quick check"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]

        def run(**kwargs):
            mock_resp = MagicMock()
            mock_resp.__enter__ = MagicMock(return_value=mock_resp)
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_resp.__iter__ = MagicMock(return_value=iter(list(chunks)))
            with patch("core.engine_llama_cpp.urllib.request.urlopen", return_value=mock_resp) as m:
                out = engine.generate_streaming([{"role": "user", "content": "hi"}], max_tokens=10,
                                                temperature=0.7, **kwargs)
            return out, json.loads(m.call_args[0][0].data.decode())["chat_template_kwargs"]

        out, kw = run(enable_thinking=False)
        self.assertEqual(kw, {"enable_thinking": False, "reasoning_effort": "low"})
        self.assertEqual(out, "ok")
        out, kw = run(enable_thinking=True, reasoning_effort="medium")
        self.assertEqual(kw, {"reasoning_effort": "medium"})

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_reasoning_content_wrapped_in_think_tags(self, mock_urlopen):
        """When llama-server emits reasoning_content, on_token receives <think> tags."""
        engine = self._make_engine()
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        mock_urlopen.return_value = mock_resp

        tokens = []
        result = engine.generate_streaming(
            [{"role": "user", "content": "test"}],
            max_tokens=100, temperature=0.7,
            on_token=lambda t: tokens.append(t),
        )
        raw = "".join(tokens)
        self.assertIn("<think>", raw)
        self.assertIn("hmm", raw)
        self.assertIn("</think>", raw)
        self.assertIn("answer", raw)
        self.assertIn("answer", result)
        self.assertNotIn("<think>", result)


class TestDryPenaltyLastNCompat(unittest.TestCase):
    """dry_penalty_last_n=-1 must not reach current llama-server builds.

    -1 is llama.cpp's "scan the whole context" sentinel and is what
    core.sampling ships as the neutral value, but current builds validate
    the field as 0 <= n and reject -1 with HTTP 400.  Because the neutral
    base always sends the key, an unresolved -1 fails *every* request, not
    just ones using DRY.
    """

    def _make_engine(self, num_ctx=32768):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        engine._num_ctx = num_ctx
        return engine

    def _mock_resp(self):
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter([
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]))
        return mock_resp

    def _body(self, mock_urlopen):
        return json.loads(mock_urlopen.call_args[0][0].data.decode())

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_sentinel_resolved_to_ctx(self, mock_urlopen):
        engine = self._make_engine(num_ctx=32768)
        mock_urlopen.return_value = self._mock_resp()
        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=10, temperature=0.7,
            sampling={"dry_penalty_last_n": -1},
        )
        self.assertEqual(self._body(mock_urlopen)["dry_penalty_last_n"], 32768)

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_default_sampling_never_sends_negative(self, mock_urlopen):
        """The shipped neutral base must survive a round trip."""
        engine = self._make_engine()
        mock_urlopen.return_value = self._mock_resp()
        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=10, temperature=0.7,
        )
        self.assertGreaterEqual(self._body(mock_urlopen)["dry_penalty_last_n"], 0)

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_explicit_positive_value_preserved(self, mock_urlopen):
        """Only the sentinel is rewritten; a real range passes through."""
        engine = self._make_engine()
        mock_urlopen.return_value = self._mock_resp()
        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=10, temperature=0.7,
            sampling={"dry_penalty_last_n": 256},
        )
        self.assertEqual(self._body(mock_urlopen)["dry_penalty_last_n"], 256)

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_zero_disable_preserved(self, mock_urlopen):
        """0 means 'disabled' to llama.cpp and must not be rewritten."""
        engine = self._make_engine()
        mock_urlopen.return_value = self._mock_resp()
        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=10, temperature=0.7,
            sampling={"dry_penalty_last_n": 0},
        )
        self.assertEqual(self._body(mock_urlopen)["dry_penalty_last_n"], 0)

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_creative_preset_keeps_dry_armed(self, mock_urlopen):
        """The one preset that arms DRY must still get a usable range.

        Guards the tempting-but-wrong fix of flattening the sentinel to 0
        in core.sampling, which would disarm DRY's range for 'creative'.
        """
        from core.sampling import get_preset
        engine = self._make_engine()
        mock_urlopen.return_value = self._mock_resp()
        engine.generate_streaming(
            [{"role": "user", "content": "hi"}],
            max_tokens=10, temperature=0.7,
            sampling=get_preset("creative"),
        )
        body = self._body(mock_urlopen)
        self.assertGreater(body["dry_multiplier"], 0.0)
        self.assertGreater(body["dry_penalty_last_n"], 0)


class TestCountTokens(unittest.TestCase):
    """P1-T8: count_tokens uses llama-server /tokenize when available."""

    def test_fallback_heuristic(self):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        self.assertEqual(engine.count_tokens("hello world test"), len("hello world test") // 4)

    @patch("core.engine_llama_cpp.urllib.request.urlopen")
    def test_uses_server_tokenize(self, mock_urlopen):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True

        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.read.return_value = json.dumps({"tokens": [1, 2, 3, 4, 5]}).encode()
        mock_urlopen.return_value = mock_resp

        count = engine.count_tokens("hello world test")
        self.assertEqual(count, 5)


class TestNeedsReloadDocumented(unittest.TestCase):
    """P1-T11: needs_reload() has per-engine docstrings."""

    def test_llama_cpp_docstring(self):
        from core.engine_llama_cpp import LlamaCppEngine
        self.assertIn("False", LlamaCppEngine.needs_reload.__doc__)

    def test_ollama_docstring(self):
        from core.engine_ollama import OllamaEngine
        self.assertIn("False", OllamaEngine.needs_reload.__doc__)

    def test_transformers_docstring(self):
        from core.engine_transformers import TransformersEngine
        self.assertIn("True", TransformersEngine.needs_reload.__doc__)


class TestAdoptedServerUnload(unittest.TestCase):
    """Regression: unload() must terminate the underlying server even when
    load() adopted a process we didn't spawn. Without this, a model/ctx-tier
    switch can be a no-op at the OS level even though the queue thinks it
    succeeded — the next adoption re-grabs the same orphan."""

    def _make_engine(self):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True
        return engine

    def test_kill_process_calls_listener_kill_when_no_subprocess(self):
        """When adopted (self._process is None) and a healthy server
        exists, _kill_process must fall through to _kill_listener_on_port."""
        engine = self._make_engine()
        engine._process = None
        engine._is_server_healthy = lambda: True
        called = {"n": 0}
        engine._kill_listener_on_port = lambda: called.update(n=called["n"] + 1)
        engine._kill_process()
        self.assertEqual(called["n"], 1)
        self.assertIsNone(engine._process)

    def test_kill_process_skips_listener_kill_when_no_server(self):
        """If no server is healthy, no PID lookup is attempted (avoids
        killing unrelated processes that may be on the port)."""
        engine = self._make_engine()
        engine._process = None
        engine._is_server_healthy = lambda: False
        called = {"n": 0}
        engine._kill_listener_on_port = lambda: called.update(n=called["n"] + 1)
        engine._kill_process()
        self.assertEqual(called["n"], 0)

    def test_kill_process_uses_subprocess_when_we_own_it(self):
        """When we have a Popen handle, _kill_listener_on_port is NOT
        called — terminate the subprocess directly."""
        engine = self._make_engine()
        proc = MagicMock()
        proc.poll.return_value = None  # still running
        engine._process = proc
        engine._is_server_healthy = lambda: True  # would trip listener path if reached
        called = {"n": 0}
        engine._kill_listener_on_port = lambda: called.update(n=called["n"] + 1)
        engine._kill_process()
        self.assertEqual(called["n"], 0)
        proc.terminate.assert_called_once()
        self.assertIsNone(engine._process)

    def test_kill_listener_on_port_only_kills_llama_server(self):
        """The port-based killer must scope to processes named
        'llama-server' so an unrelated service that happens to bind
        the port is not taken down."""
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/m.gguf", "port": 8081})

        unrelated = MagicMock()
        unrelated.info = {"pid": 100, "name": "node.exe", "exe": "C:/.../node.exe"}
        # Even if it claims the port, executable name must rule it out.
        unrelated.net_connections.return_value = []

        target = MagicMock()
        target.info = {"pid": 200, "name": "llama-server.exe",
                       "exe": "C:/.../llama-server.exe"}
        target.pid = 200
        conn = MagicMock()
        conn.laddr = MagicMock(port=8081)
        import psutil as _psutil
        conn.status = _psutil.CONN_LISTEN
        target.net_connections.return_value = [conn]

        with patch("psutil.process_iter", return_value=[unrelated, target]):
            engine._kill_listener_on_port()

        unrelated.terminate.assert_not_called()
        target.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()


class TestExternalLauncher(unittest.TestCase):
    """external_launcher entries (e.g. Strata): launched instead of llama-server,
    loopback base URL, no GGUF check / VRAM gate, whole tree stopped on unload."""

    def _engine(self):
        from core.engine_llama_cpp import LlamaCppEngine
        return LlamaCppEngine("flash", {
            "path": "/does/not/exist.gguf", "port": 8085, "num_ctx": 32768,
            "health_timeout": 30, "external_launcher": ["launcher.exe", "--x"],
        })

    def test_loopback_base_url(self):
        self.assertEqual(self._engine()._base_url, "http://127.0.0.1:8085")

    def test_load_launches_external_and_skips_gguf_and_gate(self):
        e = self._engine()
        proc = MagicMock(); proc.poll.return_value = None
        with patch("core.engine_llama_cpp.subprocess.Popen", return_value=proc) as popen, \
             patch.object(e, "_is_server_healthy", side_effect=[False, False, True]), \
             patch.object(e, "_served_props", return_value=("x.gguf", 32768)), \
             patch("core.engine_llama_cpp.time.sleep"), \
             patch.object(e, "_vram_gate") as gate:
            e.load()
        self.assertEqual(popen.call_args[0][0], ["launcher.exe", "--x"])
        gate.assert_not_called()
        self.assertTrue(e._loaded)
        self.assertFalse(e._adopted)
        self.assertEqual(e.get_context_size(), 32768)

    def test_takes_over_healthy_server_without_launching(self):
        e = self._engine()
        with patch("core.engine_llama_cpp.subprocess.Popen") as popen, \
             patch.object(e, "_is_server_healthy", return_value=True), \
             patch.object(e, "_served_props", return_value=(None, 65536)):
            e.load()
        popen.assert_not_called()
        self.assertEqual(e.get_context_size(), 65536)

    def test_ctx_placeholder_and_restart_when_too_small(self):
        from core.engine_llama_cpp import LlamaCppEngine
        e = LlamaCppEngine("flash", {"path": "/x.gguf", "port": 8085, "num_ctx": 262144,
                                     "external_launcher": ["l.exe", "-Context", "{ctx}"]})
        e.set_target_tier(128000)
        proc = MagicMock(); proc.poll.return_value = None
        with patch("core.engine_llama_cpp.subprocess.Popen", return_value=proc) as popen, \
             patch.object(e, "_is_server_healthy", side_effect=[True, False, True]), \
             patch.object(e, "_served_props", side_effect=[(None, 32000), (None, 128000)]), \
             patch.object(e, "_kill_external_tree") as kill, \
             patch("core.engine_llama_cpp.time.sleep"):
            e.load()
        kill.assert_called_once()
        self.assertEqual(popen.call_args[0][0], ["l.exe", "-Context", "128000"])
        self.assertEqual(e.get_context_size(), 128000)

    def test_exact_reload_restarts_bigger_server(self):
        e = self._engine()
        e.set_target_tier(16384, exact=True)
        proc = MagicMock(); proc.poll.return_value = None
        with patch("core.engine_llama_cpp.subprocess.Popen", return_value=proc), \
             patch.object(e, "_is_server_healthy", side_effect=[True, False, True]), \
             patch.object(e, "_served_props", side_effect=[(None, 32768), (None, 16384)]), \
             patch.object(e, "_kill_external_tree") as kill, \
             patch("core.engine_llama_cpp.time.sleep"):
            e.load()
        kill.assert_called_once()
        self.assertEqual(e.get_context_size(), 16384)

    def test_unload_kills_tree_even_when_taken_over(self):
        e = self._engine()
        e._loaded = True
        with patch.object(e, "_kill_external_tree") as kill, patch.object(e, "_kill_process") as kp:
            e.unload()
        kill.assert_called_once()
        kp.assert_not_called()
        self.assertFalse(e._loaded)


class TestOrphanReclaimOnGateRefusal(unittest.TestCase):
    """A VRAM refusal first stops orphaned model servers (a leftover Strata
    held the 5060 Ti until the 27B load was refused) and gates the SAME tier
    again; only when nothing was reclaimed does the tier step down."""

    def _load(self, gate_effects, reclaimed):
        from core.engine_llama_cpp import LlamaCppEngine
        e = LlamaCppEngine("27b", {"path": "/m.gguf", "port": 8081, "num_ctx": 73728,
                                   "num_gpu_layers": 99})
        e.set_target_tier(32000)
        ctxs = []

        def gate(pool, idx, wait_timeout):
            ctxs.append(e._num_ctx)
            effect = gate_effects.pop(0)
            if effect:
                raise effect

        with patch("core.engine_llama_cpp.os.path.isfile", return_value=True), \
             patch.object(e, "_is_server_healthy", return_value=False), \
             patch("core.gpu_pool.get_pool", return_value=MagicMock()), \
             patch.object(e, "_resolve_gpu_index", return_value=0), \
             patch.object(e, "_vram_gate", side_effect=gate), \
             patch.object(e, "_reclaim_orphan_servers", return_value=reclaimed) as reclaim, \
             patch("core.services.orpheus_tts.gpu_claimed"), \
             patch("core.engine_llama_cpp.subprocess.Popen", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):    # stop right after the gate
                e.load()
        return ctxs, reclaim

    def test_reclaims_then_retries_same_tier(self):
        ctxs, reclaim = self._load([RuntimeError("refused"), None], reclaimed=1)
        self.assertEqual(ctxs, [32000, 32000])
        reclaim.assert_called_once()

    def test_steps_down_when_nothing_was_orphaned(self):
        ctxs, reclaim = self._load([RuntimeError("refused"), None], reclaimed=0)
        self.assertEqual(ctxs[0], 32000)
        self.assertLess(ctxs[1], 32000)
        reclaim.assert_called_once()

    def test_reclaims_only_once(self):
        ctxs, reclaim = self._load(
            [RuntimeError("refused"), RuntimeError("still"), None], reclaimed=1)
        self.assertEqual(ctxs[:2], [32000, 32000])
        self.assertLess(ctxs[2], 32000)
        reclaim.assert_called_once()

    def test_reclaim_stops_only_orphans_on_other_model_ports(self):
        from core.engine_llama_cpp import LlamaCppEngine
        e = LlamaCppEngine("27b", {"path": "/m.gguf", "port": 8081})
        models = {"a": {}, "b": {"port": 8086}, "c": {"port": 8085}}
        with patch("core.config.get_llama_cpp_models", return_value=models), \
             patch("core.proc_tree.orphan_listeners", return_value=[(8086, 20)]) as scan, \
             patch("core.proc_tree.stop_port_tree") as stop:
            self.assertEqual(e._reclaim_orphan_servers(), 1)
        self.assertEqual(scan.call_args[0][0], {8085, 8086})   # never our own port
        stop.assert_called_once_with(8086)


class TestStreamWatchdog(unittest.TestCase):
    """A stream that sends nothing for STREAM_STALL_S is given up."""

    def _make_engine(self, external=False):
        from core.engine_llama_cpp import LlamaCppEngine
        engine = LlamaCppEngine("test", {"path": "/fake/model.gguf"})
        engine._loaded = True
        engine._base_url = "http://localhost:8081"
        engine._is_server_healthy = lambda: True
        if external:
            engine._external_cmd = ["strata.exe"]
        return engine

    def _resp(self, lines):
        r = MagicMock()
        r.__enter__ = MagicMock(return_value=r)
        r.__exit__ = MagicMock(return_value=False)
        r.__iter__ = MagicMock(return_value=iter(lines))
        return r

    def test_progress_requested_and_short_read_timeout(self):
        from core import engine_llama_cpp as m
        engine = self._make_engine()
        with patch("core.engine_llama_cpp.urllib.request.urlopen",
                   return_value=self._resp([b'data: [DONE]\n'])) as uo:
            engine.generate_streaming([{"role": "user", "content": "x"}], 10, 0.0)
        body = json.loads(uo.call_args[0][0].data.decode())
        self.assertTrue(body["return_progress"])
        self.assertEqual(uo.call_args[1]["timeout"], m.STREAM_STALL_S)

    def test_external_server_keeps_long_timeout(self):
        from core import engine_llama_cpp as m
        engine = self._make_engine(external=True)
        with patch("core.engine_llama_cpp.urllib.request.urlopen",
                   return_value=self._resp([b'data: [DONE]\n'])) as uo:
            engine.generate_streaming([{"role": "user", "content": "x"}], 10, 0.0)
        body = json.loads(uo.call_args[0][0].data.decode())
        self.assertNotIn("return_progress", body)
        self.assertEqual(uo.call_args[1]["timeout"], m.EXTERNAL_STREAM_TIMEOUT_S)

    def test_progress_chunks_are_not_text(self):
        engine = self._make_engine()
        lines = [
            b'data: {"choices":[],"prompt_progress":{"total":9000,"processed":2048}}\n',
            b'data: {"choices":[{"delta":{}}],"prompt_progress":{"total":9000,"processed":9000}}\n',
            b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n',
        ]
        with patch("core.engine_llama_cpp.urllib.request.urlopen",
                   return_value=self._resp(lines)):
            out = engine.generate_streaming([{"role": "user", "content": "x"}], 10, 0.0)
        self.assertEqual(out, "hi")

    def test_stall_on_healthy_server_gives_up_without_killing(self):
        engine = self._make_engine()
        engine._kill_process = MagicMock()
        calls = []

        def stall(*a, **k):
            calls.append(1)
            raise TimeoutError("timed out")
        with patch("core.engine_llama_cpp.urllib.request.urlopen", side_effect=stall):
            with self.assertRaises(ConnectionError) as cm:
                engine.generate_streaming([{"role": "user", "content": "x"}], 10, 0.0)
        self.assertIn("sent nothing", str(cm.exception))
        self.assertEqual(len(calls), 1)            # not retried
        engine._kill_process.assert_not_called()

    def test_stall_on_dead_server_stops_our_child(self):
        engine = self._make_engine()
        engine._is_server_healthy = lambda: False
        engine._process = MagicMock()
        engine._process.poll.return_value = None    # our child, still running
        engine._kill_process = MagicMock()
        with patch("core.engine_llama_cpp.urllib.request.urlopen",
                   side_effect=TimeoutError("timed out")):
            with self.assertRaises(ConnectionError) as cm:
                engine.generate_streaming([{"role": "user", "content": "x"}], 10, 0.0)
        self.assertIn("stopped responding", str(cm.exception))
        engine._kill_process.assert_called_once()
        self.assertFalse(engine._loaded)
