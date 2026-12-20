"""Tests for ctx-tier launch logic and live VRAM baseline measurement.

Covers:
  - core.engine_llama_cpp.pick_ctx_tier — bucket selection with headroom and cap
  - LlamaCppEngine.set_target_tier / _compute_num_ctx — priority order
  - core.model_queue.ModelQueue — tier change triggers relaunch
  - core.gpu_pool.GPUPool.measure_baseline — floor + caching + force refresh
"""

import asyncio
from unittest.mock import patch, MagicMock

import pytest


# ── pick_ctx_tier ──────────────────────────────────────────────────────


class TestPickCtxTier:
    """Tier picker chooses smallest bucket fitting need + headroom, capped."""

    def test_small_request_lands_in_smallest_tier(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # 4K need + 8K headroom = 12K → 32K is smallest tier ≥ 12K
        assert pick_ctx_tier(4_000) == 32_000

    def test_request_near_tier_boundary_snaps_up(self):
        from core.engine_llama_cpp import pick_ctx_tier, TIER_HEADROOM_TOK
        # Need exactly at boundary minus headroom should still land in next tier
        assert pick_ctx_tier(32_000 - TIER_HEADROOM_TOK + 1) == 64_000

    def test_request_well_within_tier_stays(self):
        from core.engine_llama_cpp import pick_ctx_tier, TIER_HEADROOM_TOK
        # 36K need + 8K headroom = 44K → 64K bucket
        assert pick_ctx_tier(36_000) == 64_000

    def test_medium_request_picks_64k(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # 50K + 8K = 58K → 64K
        assert pick_ctx_tier(50_000) == 64_000

    def test_large_request_picks_128k(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # 100K + 8K = 108K → 128K
        assert pick_ctx_tier(100_000) == 128_000

    def test_very_large_request_picks_224k(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # 200K + 8K = 208K → 224K (tier added for qwen3.8; leaner than
        # jumping straight to 256K, which leaves <0.5 GB free on the 4090)
        assert pick_ctx_tier(200_000) == 224_000

    def test_beyond_224k_picks_256k(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # 230K + 8K = 238K → past the 224K tier, next rung is 256K
        assert pick_ctx_tier(230_000) == 256_000

    def test_overflow_returns_largest_tier(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # Anything bigger than 256K cannot fit any tier — return largest
        assert pick_ctx_tier(500_000) == 256_000

    def test_cap_clamps_selection(self):
        from core.engine_llama_cpp import pick_ctx_tier
        # 100K need would normally pick 128K, but capped at 64K → 64K
        assert pick_ctx_tier(100_000, max_cap=64_000) == 64_000

    def test_cap_below_smallest_tier_returns_the_cap(self):
        # A cap below the smallest tier has no representable rung, so the
        # picker returns the CAP, not CTX_TIERS[0].  This test used to
        # assert 32_000 and was left stale when that changed: handing back
        # a tier above the cap overstated the window to the queue and the
        # request estimator (the /v1/engine queue_tier=32000 vs
        # ctx_cap=16384 mismatch).
        from core.engine_llama_cpp import pick_ctx_tier
        assert pick_ctx_tier(10_000, max_cap=20_000) == 20_000

    def test_cap_between_rungs_is_itself_the_top_rung(self):
        # A cap tuned to measured hardware (73728: the largest window the
        # 27B split prefills at full speed) is a legal launch ctx, so a need
        # that outgrows the 64000 rung gets the cap — not the rung below it,
        # which would strand the last 9728 tokens behind a manual reload.
        from core.engine_llama_cpp import pick_ctx_tier
        assert pick_ctx_tier(70_000, max_cap=73_728) == 73_728
        assert pick_ctx_tier(200_000, max_cap=131_072) == 131_072

    def test_cap_between_rungs_still_picks_small_tiers_for_small_needs(self):
        # The extra rung is a ceiling, not a floor: a short request under
        # such a cap must still launch at the cheap tier.
        from core.engine_llama_cpp import pick_ctx_tier
        assert pick_ctx_tier(10_000, max_cap=73_728) == 32_000
        assert pick_ctx_tier(40_000, max_cap=73_728) == 64_000

    def test_zero_or_negative_input_clamped(self):
        from core.engine_llama_cpp import pick_ctx_tier
        assert pick_ctx_tier(0) == 32_000
        assert pick_ctx_tier(-5) == 32_000


# ── set_target_tier / _compute_num_ctx ─────────────────────────────────


class TestEngineTargetTier:
    """set_target_tier sets the launch ctx; _compute_num_ctx prefers it."""

    def _make_engine(self, num_ctx=None):
        from core.engine_llama_cpp import LlamaCppEngine
        cfg = {"path": "/fake/model.gguf"}
        if num_ctx is not None:
            cfg["num_ctx"] = num_ctx
        return LlamaCppEngine("test", cfg)

    def test_set_target_tier_stores_value(self):
        engine = self._make_engine(num_ctx=262_144)
        engine.set_target_tier(64_000)
        assert engine._target_ctx == 64_000

    def test_set_target_tier_caps_at_configured(self):
        engine = self._make_engine(num_ctx=128_000)
        engine.set_target_tier(256_000)
        assert engine._target_ctx == 128_000

    def test_set_target_tier_no_cap_when_unconfigured(self):
        engine = self._make_engine(num_ctx=None)
        engine.set_target_tier(256_000)
        assert engine._target_ctx == 256_000

    def test_set_target_tier_ignores_invalid(self):
        engine = self._make_engine(num_ctx=262_144)
        engine.set_target_tier(0)
        assert engine._target_ctx is None
        engine.set_target_tier(-100)
        assert engine._target_ctx is None
        engine.set_target_tier("64000")  # type: ignore[arg-type]
        assert engine._target_ctx is None

    def test_compute_num_ctx_prefers_target(self):
        engine = self._make_engine(num_ctx=262_144)
        engine.set_target_tier(64_000)
        assert engine._compute_num_ctx() == 64_000

    def test_compute_num_ctx_falls_back_to_configured(self):
        engine = self._make_engine(num_ctx=131_072)
        # No target set
        assert engine._compute_num_ctx() == 131_072

    def test_current_tier_zero_when_unloaded(self):
        engine = self._make_engine(num_ctx=262_144)
        assert engine.current_tier() == 0

    def test_current_tier_reports_loaded_ctx(self):
        engine = self._make_engine(num_ctx=262_144)
        engine._num_ctx = 64_000  # simulate post-load state
        assert engine.current_tier() == 64_000


# ── ModelQueue tier-change detection ───────────────────────────────────


class TestModelQueueCtxTier:
    """Queue treats a ctx_tier change as a relaunch trigger."""

    def _fresh_queue(self):
        # Don't use the singleton — we want isolated state per test.
        from core.model_queue import ModelQueue
        return ModelQueue()

    def test_first_call_records_tier(self):
        q = self._fresh_queue()
        unload_calls = []
        q._engine_unload_fn = lambda: unload_calls.append("unload")

        async def run():
            with patch("core.config.set_active_backend"), \
                 patch("core.config.set_active_model"):
                await q.switch_if_needed("m1", "llama_cpp", ctx_tier=64_000)

        asyncio.run(run())
        assert q.current_ctx_tier == 64_000
        assert unload_calls == []  # nothing to unload yet

    def test_same_model_same_tier_no_unload(self):
        q = self._fresh_queue()
        unload_calls = []
        q._engine_unload_fn = lambda: unload_calls.append("unload")

        async def run():
            with patch("core.config.set_active_backend"), \
                 patch("core.config.set_active_model"):
                await q.switch_if_needed("m1", "llama_cpp", ctx_tier=64_000)
                await q.switch_if_needed("m1", "llama_cpp", ctx_tier=64_000)

        asyncio.run(run())
        assert unload_calls == []

    def test_tier_change_triggers_unload(self):
        q = self._fresh_queue()
        unload_calls = []
        q._engine_unload_fn = lambda: unload_calls.append("unload")

        async def run():
            with patch("core.config.set_active_backend"), \
                 patch("core.config.set_active_model"):
                await q.switch_if_needed("m1", "llama_cpp", ctx_tier=64_000)
                await q.switch_if_needed("m1", "llama_cpp", ctx_tier=128_000)

        asyncio.run(run())
        # Only the second call should unload — the first was a fresh load.
        assert unload_calls == ["unload"]
        assert q.current_ctx_tier == 128_000
        # Both calls count as state transitions: None→m1, then tier 64→128.
        assert q._stats["model_switches"] == 2

    def test_model_change_triggers_unload_regardless_of_tier(self):
        q = self._fresh_queue()
        unload_calls = []
        q._engine_unload_fn = lambda: unload_calls.append("unload")

        async def run():
            with patch("core.config.set_active_backend"), \
                 patch("core.config.set_active_model"):
                await q.switch_if_needed("m1", "llama_cpp", ctx_tier=64_000)
                await q.switch_if_needed("m2", "llama_cpp", ctx_tier=64_000)

        asyncio.run(run())
        assert unload_calls == ["unload"]

    def test_ollama_ignores_tier_changes(self):
        q = self._fresh_queue()
        ollama_unload_calls = []

        async def fake_ollama_unload(model):
            ollama_unload_calls.append(model)

        async def run():
            with patch("core.config.set_active_backend"), \
                 patch("core.config.set_active_model"), \
                 patch.object(q, "_unload_ollama", new=fake_ollama_unload):
                # Ollama doesn't have a fixed launch ctx — a ctx_tier change
                # for the same Ollama model should NOT trigger any unload.
                await q.switch_if_needed("m1", "ollama", ctx_tier=64_000)
                await q.switch_if_needed("m1", "ollama", ctx_tier=128_000)

        asyncio.run(run())
        assert ollama_unload_calls == []

    def test_cross_backend_swap_clears_engine_cache(self):
        """Switching from ollama to llama_cpp must call _unload_engine
        in addition to the ollama HTTP unload.  Without this, the api
        layer's _engine global stays as the OllamaEngine instance and
        the next request silently runs against Ollama instead of the
        new backend."""
        q = self._fresh_queue()
        ollama_unload_calls = []
        engine_unload_calls = []
        q._engine_unload_fn = lambda: engine_unload_calls.append("engine")

        async def fake_ollama_unload(model):
            ollama_unload_calls.append(model)

        async def run():
            with patch("core.config.set_active_backend"), \
                 patch("core.config.set_active_model"), \
                 patch.object(q, "_unload_ollama", new=fake_ollama_unload):
                await q.switch_if_needed("m_olla", "ollama", ctx_tier=None)
                await q.switch_if_needed("m_lcpp", "llama_cpp", ctx_tier=64_000)

        asyncio.run(run())
        assert ollama_unload_calls == ["m_olla"]
        assert engine_unload_calls == ["engine"]


# ── GPU baseline measurement ───────────────────────────────────────────


class TestVramBaseline:
    """measure_baseline floors at VRAM_BASELINE_FLOOR_MB and caches."""

    def _fresh_pool(self):
        # Reset the singleton so each test starts clean.
        from core.gpu_pool import GPUPool
        GPUPool._instance = None
        pool = GPUPool()
        return pool

    def test_floor_when_measured_is_low(self):
        from core.gpu_pool import VRAM_BASELINE_FLOOR_MB
        pool = self._fresh_pool()
        fake_dev = MagicMock(memory_used_mb=200.0)
        with patch.object(pool, "refresh_device", return_value=fake_dev):
            baseline = pool.measure_baseline(force=True)
        assert baseline == float(VRAM_BASELINE_FLOOR_MB)

    def test_uses_measured_when_above_floor(self):
        pool = self._fresh_pool()
        fake_dev = MagicMock(memory_used_mb=3376.0)
        with patch.object(pool, "refresh_device", return_value=fake_dev):
            baseline = pool.measure_baseline(force=True)
        assert baseline == 3376.0

    def test_falls_back_to_floor_when_smi_unavailable(self):
        from core.gpu_pool import VRAM_BASELINE_FLOOR_MB
        pool = self._fresh_pool()
        with patch.object(pool, "refresh_device", return_value=None):
            baseline = pool.measure_baseline(force=True)
        assert baseline == float(VRAM_BASELINE_FLOOR_MB)

    def test_cached_after_first_call(self):
        pool = self._fresh_pool()
        fake_dev = MagicMock(memory_used_mb=2500.0)
        call_count = [0]

        def counting_refresh(_):
            call_count[0] += 1
            return fake_dev

        with patch.object(pool, "refresh_device", side_effect=counting_refresh):
            pool.measure_baseline()
            pool.measure_baseline()
            pool.measure_baseline()
        assert call_count[0] == 1

    def test_force_bypasses_cache(self):
        pool = self._fresh_pool()
        first_dev = MagicMock(memory_used_mb=2000.0)
        second_dev = MagicMock(memory_used_mb=4000.0)

        with patch.object(pool, "refresh_device", return_value=first_dev):
            assert pool.measure_baseline(force=True) == 2000.0
        with patch.object(pool, "refresh_device", return_value=second_dev):
            assert pool.measure_baseline(force=True) == 4000.0

    def test_estimate_uses_baseline_for_reserve(self):
        """estimate_allocation_mb should pick max(SYSTEM_RESERVE_MB, baseline)."""
        from core.gpu_pool import SYSTEM_RESERVE_MB
        pool = self._fresh_pool()
        # Baseline well above the static reserve
        high_baseline = float(SYSTEM_RESERVE_MB) + 1500.0
        fake_dev = MagicMock(memory_used_mb=high_baseline)
        with patch.object(pool, "refresh_device", return_value=fake_dev), \
             patch("core.gpu_pool.read_gguf_kv_params", return_value=None), \
             patch("os.path.getsize", return_value=1024 * 1024 * 100):  # 100 MB
            result = pool.estimate_allocation_mb("/fake.gguf", num_ctx=8192)
        assert result["system_reserve_mb"] == high_baseline


# ── Tensor-split VRAM accounting ───────────────────────────────────────


class TestTensorSplitEstimate:
    """-ts / --tensor-split scales the per-device weight and KV estimate.

    Without this the gate asks one card for the whole model and rejects
    every split launch, which is precisely the case a split exists to serve.
    """

    MODEL_MB = 1024  # 1 GiB file, MODEL_OVERHEAD_FACTOR applied by the pool

    def _fresh_pool(self):
        from core.gpu_pool import GPUPool
        GPUPool._instance = None
        return GPUPool()

    def _estimate(self, extra_flags, device_index=0):
        pool = self._fresh_pool()
        fake_dev = MagicMock(memory_used_mb=0.0)
        with patch.object(pool, "refresh_device", return_value=fake_dev), \
             patch("core.gpu_pool.read_gguf_kv_params", return_value=None), \
             patch("os.path.getsize", return_value=1024 * 1024 * self.MODEL_MB):
            return pool.estimate_allocation_mb(
                "/fake.gguf", num_ctx=8192, extra_flags=extra_flags,
                device_index=device_index,
            )

    def test_no_split_keeps_full_weight(self):
        from core.gpu_pool import MODEL_OVERHEAD_FACTOR
        baseline = self._estimate(["-fa", "on"])
        assert baseline["model_weight_mb"] == pytest.approx(
            self.MODEL_MB * MODEL_OVERHEAD_FACTOR
        )

    def test_split_scales_weight_to_device_share(self):
        """-ts 5,11 on device 0 → 5/16 of the unsplit weight."""
        full = self._estimate(["-fa", "on"])["model_weight_mb"]
        split = self._estimate(["-sm", "layer", "-ts", "5,11"])["model_weight_mb"]
        assert split == pytest.approx(full * (5 / 16))

    def test_split_uses_correct_index_for_second_device(self):
        full = self._estimate(["-ts", "5,11"])["model_weight_mb"]
        second = self._estimate(["-ts", "5,11"], device_index=1)["model_weight_mb"]
        assert second == pytest.approx(full / (5 / 16) * (11 / 16))

    def test_fractional_shares_normalise(self):
        """Relative shares: 0.3125/0.6875 must match 5,11."""
        a = self._estimate(["-ts", "5,11"])["model_weight_mb"]
        b = self._estimate(["-ts", "0.3125,0.6875"])["model_weight_mb"]
        assert a == pytest.approx(b)

    def test_device_beyond_split_list_falls_back_to_max_share(self):
        """Pool may enumerate fewer devices than the split spans."""
        full = self._estimate(["-fa", "on"])["model_weight_mb"]
        out = self._estimate(["-ts", "5,11"], device_index=7)["model_weight_mb"]
        assert out == pytest.approx(full * (11 / 16))

    def test_long_flag_spelling_honoured(self):
        a = self._estimate(["-ts", "5,11"])["model_weight_mb"]
        b = self._estimate(["--tensor-split", "5,11"])["model_weight_mb"]
        assert a == pytest.approx(b)

    def test_malformed_split_leaves_estimate_unscaled(self):
        """Garbage must not silently shrink the gate."""
        full = self._estimate(["-fa", "on"])["model_weight_mb"]
        assert self._estimate(["-ts", "abc"])["model_weight_mb"] == pytest.approx(full)
        assert self._estimate(["-ts"])["model_weight_mb"] == pytest.approx(full)
        assert self._estimate(["-ts", "0,0"])["model_weight_mb"] == pytest.approx(full)

    def test_kv_rides_the_split(self):
        full = self._estimate(["-fa", "on"])["kv_cache_mb"]
        split = self._estimate(["-ts", "5,11"])["kv_cache_mb"]
        assert split == pytest.approx(full * (5 / 16))


# ── launch_ctx_for_choice ──────────────────────────────────────────────


class TestLaunchCtxForChoice:
    """The context a client asks for is a floor under the automatic tier."""

    def test_no_choice_keeps_the_automatic_tier(self):
        from core.engine_llama_cpp import launch_ctx_for_choice
        assert launch_ctx_for_choice(None, 64_000, 131_072) == 64_000
        assert launch_ctx_for_choice(None, None, 131_072) is None

    def test_full_means_the_configured_cap(self):
        from core.engine_llama_cpp import launch_ctx_for_choice
        # A short chat that fits the 64000 tier still loads the whole window.
        assert launch_ctx_for_choice(0, 64_000, 262_144) == 262_144
        assert launch_ctx_for_choice(0, 32_000, 131_072) == 131_072

    def test_a_chosen_size_is_a_floor_not_a_ceiling(self):
        from core.engine_llama_cpp import launch_ctx_for_choice
        assert launch_ctx_for_choice(65_536, 32_000, 262_144) == 65_536
        # The conversation needs more than the choice: it gets what it needs.
        assert launch_ctx_for_choice(32_768, 128_000, 262_144) == 128_000

    def test_choice_above_the_cap_is_clamped(self):
        from core.engine_llama_cpp import launch_ctx_for_choice
        # A rung picked for a big model, sent to a 16384-ctx vision entry.
        assert launch_ctx_for_choice(262_144, 16_384, 16_384) == 16_384

    def test_full_without_a_known_cap_changes_nothing(self):
        from core.engine_llama_cpp import launch_ctx_for_choice
        assert launch_ctx_for_choice(0, 64_000, None) == 64_000
        assert launch_ctx_for_choice(0, 64_000, 0) == 64_000

    def test_negative_choice_is_ignored(self):
        from core.engine_llama_cpp import launch_ctx_for_choice
        assert launch_ctx_for_choice(-1, 64_000, 131_072) == 64_000

    def test_request_models_accept_the_field(self):
        from api.chat_jobs import ChatJobRequest
        from api.server import ChatCompletionRequest
        msgs = [{"role": "user", "content": "hi"}]
        assert ChatJobRequest(messages=msgs).engine_ctx is None
        assert ChatJobRequest(messages=msgs, engine_ctx=0).engine_ctx == 0
        assert ChatCompletionRequest(messages=msgs, engine_ctx=131072).engine_ctx == 131072
        with pytest.raises(Exception):
            ChatJobRequest(messages=msgs, engine_ctx=-5)

    def test_phone_sends_the_engine_choice_with_chat(self):
        """The page must put engine_ctx in both chat request bodies."""
        import pathlib
        html = (pathlib.Path(__file__).resolve().parents[1]
                / "api" / "static" / "app.html").read_text(encoding="utf-8")
        assert "function engineCtxChoice()" in html
        assert html.count("engine_ctx: base.engine_ctx") == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
