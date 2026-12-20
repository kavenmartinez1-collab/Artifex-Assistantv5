"""
Artifex Assistant V5 — llama.cpp server engine.
Manages a llama-server process and streams via its OpenAI-compatible API.
Supports custom forks (TurboQuant, etc.) and fine-grained launch flags.

Unlike Ollama (a persistent system service), this engine owns the server
process lifecycle: load() starts it, unload() kills it.  The server speaks
OpenAI-compatible API natively, so no message format conversion is needed.
"""

import json
import logging
import os
import struct
import subprocess
import sys
import time
import urllib.request
import urllib.error

from core.engine_base import BaseEngine
from core.proc_tree import spawn
from core.inference import _clean_response, strip_think_blocks

_log = logging.getLogger(__name__)

DEFAULT_HEALTH_TIMEOUT = 120
HEALTH_TIMEOUT = int(os.environ.get("ARTIFEX_HEALTH_TIMEOUT", DEFAULT_HEALTH_TIMEOUT))
HEALTH_POLL_INTERVAL = 0.5

# Reasoning effort sent with thinking requests whose caller didn't choose one.
# Qwen3.8's template defaults to "xhigh"; on real Artifex coding tasks (bench,
# 2026-10-01) medium solved 6 of 6 in 2-5K tokens, while xhigh solved 0 of 2
# runs of the same bug report after ~20 min each, reasoning its way to a
# confident wrong fix.  Templates that don't read the variable ignore it.
# Override with ARTIFEX_REASONING_EFFORT ("none" sends nothing, leaving the
# template's own default) or a model entry's "reasoning_effort" key.
DEFAULT_REASONING_EFFORT = "medium"

_KV_QUANT_BPE = {
    "f16": 2.0, "f32": 4.0,
    "q8_0": 1.0625, "q4_0": 0.5625, "q4_1": 0.625,
    "q5_0": 0.6875, "q5_1": 0.75,
}

# ── Context tier configuration ─────────────────────────────────────────
# Discrete launch-context buckets for llama-server.  Smaller tiers reserve
# much less KV cache but require relaunch when context grows past the tier;
# finer tiers are right for tight-VRAM cards where wasted KV is the binding
# constraint.  On a 24 GB card with q4_0 KV on a 27B model, the cost per
# tier is roughly 576 / 1152 / 2304 / 4608 MB.
# 224_000 added 2026-08-14 for qwen3.8-27b: probe-measured on the RTX 4090
# at 229376 ctx → 1.26 GB free (vs 0.48 GB at 262144, too thin for prod).
# Without this rung, any num_ctx cap between 128K and 256K silently topped
# out at the 128_000 tier.
CTX_TIERS = (32_000, 64_000, 128_000, 224_000, 256_000)

# Snap-up margin: when the request need is within this many tokens of the
# next tier, choose the next tier.  Buffers in-flight context growth from
# tool rounds and follow-up turns within a session.
TIER_HEADROOM_TOK = 8_000

# Absolute floor for VRAM step-down.  Models whose num_ctx sits below the
# smallest CTX_TIERS rung (the 16384-ctx vision entry) have no lower rung to
# fall back to, so the gate halves instead — but never past this floor: below
# ~4K a multimodal turn cannot hold even one image (~1030 tok) plus a prompt
# and a usable answer, so failing loudly beats loading something useless.
MIN_CTX = 4_096

# Slack allowed when checking that weights+KV actually became resident
# after a load (see _check_resident_after_load).  Absorbs probe noise and
# the weight estimate's own error — file size counts tensors llama.cpp may
# discard, e.g. an MTP/nextn block with spec decoding off (~300 MB on a
# 27B).  An observed real spill overshot by 465 MB, so a genuine one
# still clears this floor while the normal case stays quiet.
SPILL_TOLERANCE_MB = 256

# Pressure margin used while a tier is live: if the next request would
# bring the engine within this many tokens of its tier cap, the request
# router should grow to the next tier instead of risking mid-stream
# overflow.  Looser than the snap-up margin because the engine is already
# carrying a session's worth of context that may itself grow.
ACTIVE_TIER_PRESSURE_TOK = 12_000

# Seconds the VRAM gate waits for free memory to appear once it is known to
# be stable (settle check passed, or a step-down retry).  The long
# DEFAULT_VRAM_WAIT_TIMEOUT is only for memory that is still being reclaimed.
SETTLED_GATE_TIMEOUT = 5

# How long a positive /health answer from a server we did NOT spawn is
# trusted by is_loaded().  The API asks is_loaded() five or six times per
# chat request; for an adopted server each one was an HTTP round trip.
HEALTH_CACHE_S = 1.0

# Stream watchdog: the longest a llama-server we run may send NOTHING before
# the request is given up.  Requests ask for prompt progress
# (return_progress), so the server reports after every prompt batch and a
# long prompt is never silent for long; a server that says nothing for this
# long is hung or stuck behind another client.  It used to be the 600 s
# socket timeout, during which one hung request blocked every caller.
# External servers (Strata) send no progress while reading a prompt, so they
# keep the long timeout.
STREAM_STALL_S = float(os.environ.get("ARTIFEX_STREAM_STALL_S", "120"))
EXTERNAL_STREAM_TIMEOUT_S = 600


class _TokenCallbackError(Exception):
    """Carries an exception raised by the caller's on_token out of the SSE
    read loop, so it can be re-raised untouched instead of being mistaken
    for a transport failure (InterruptedError and friends are OSErrors)."""

    def __init__(self, original: BaseException):
        super().__init__(str(original))
        self.original = original


def pick_ctx_tier(needed_tokens: int, max_cap: int | None = None) -> int:
    """Pick the smallest CTX_TIERS bucket that fits needed_tokens with
    TIER_HEADROOM_TOK of headroom, optionally capped at max_cap.

    Returns the largest selectable tier when the need exceeds even that;
    the VRAM gate downstream handles the truly-too-big case.

    Args:
        needed_tokens: Estimated total context (prompt + completion + buffers).
        max_cap: Optional ceiling — never returns a tier above this (typically
                 model_config['num_ctx'] from llama_cpp_config.json).

    Returns:
        A tier from CTX_TIERS (or the cap-snapped equivalent).
    """
    target = max(0, int(needed_tokens)) + TIER_HEADROOM_TOK
    candidates = CTX_TIERS
    if max_cap and max_cap > 0:
        capped = tuple(t for t in CTX_TIERS if t <= max_cap)
        # The cap is always a legal launch ctx — it is exactly what the
        # config asked for — so it belongs on the ladder as its top rung
        # whenever it is not already a standard one.  Without this, a cap
        # tuned to measured hardware rather than to a round number is
        # unreachable by any implicit load: a 73728-ctx entry topped out at
        # the 64000 rung and the last 9728 tokens of a window that had been
        # benchmarked at full speed could only be had by a manual reload.
        if capped and capped[-1] < max_cap:
            capped += (int(max_cap),)
        # A cap BELOW the smallest tier (the 16384-ctx vision entry) has no
        # representable rung.  Return the cap itself rather than CTX_TIERS[0]:
        # handing back 32000 for a 16384-ctx model overstates the window to
        # the queue and the request estimator, and set_ctx_tier() only has to
        # clamp it straight back down.  That mismatch is what made
        # /v1/engine report queue_tier=32000 against ctx_cap=16384.
        candidates = capped or (int(max_cap),)
    for tier in candidates:
        if tier >= target:
            return tier
    return candidates[-1]


def launch_ctx_for_choice(choice: int | None, auto_tier: int | None,
                          max_cap: int | None = None) -> int | None:
    """Launch ctx for a request whose client named the context it wants.

    The phone's ENGINE setting ("ctx 32k" ... "ctx full") used to matter only
    when Reload was tapped: every chat still got the smallest tier that fit
    it, so a user who had chosen the full window saw a 64000 launch, a
    relaunch (and a re-read of the whole conversation) once the chat outgrew
    it, and the small tier again after every idle unload.

    The choice is a FLOOR, not an exact size: a request that needs more than
    the chosen window still gets the tier that fits it.

    Args:
        choice: None = the client did not say (auto tiers, as before);
                0 = the model's full configured context; N > 0 = at least N.
        auto_tier: What pick_ctx_tier() chose for this request.
        max_cap: The entry's num_ctx; the result never exceeds it.

    Returns:
        The ctx to launch at (auto_tier unchanged when there is no choice).
    """
    if choice is None or choice < 0:
        return auto_tier
    cap = int(max_cap) if max_cap and max_cap > 0 else 0
    if choice == 0:
        if not cap:
            return auto_tier        # "full" of an unknown cap: nothing to pin to
        want = cap
    else:
        want = min(int(choice), cap) if cap else int(choice)
    return max(int(auto_tier or 0), want)


def _read_gguf_kv_params(gguf_path: str) -> dict | None:
    """Read KV-cache-relevant architecture params from a GGUF file header.

    Returns dict with head_count, head_count_kv, key_dim, val_dim,
    block_count, and attn_layer_count (for hybrid models) — or None if
    the file can't be parsed.
    """
    all_wanted = {
        "attention.head_count", "attention.head_count_kv",
        "embedding_length", "block_count",
        "attention.key_length", "attention.value_length",
        "full_attention_interval",
    }
    found = {}
    try:
        with open(gguf_path, "rb") as f:
            magic = struct.unpack("<I", f.read(4))[0]
            if magic != 0x46554747:
                return None
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2:
                return None
            struct.unpack("<Q", f.read(8))  # tensor_count
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def _str():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8")

            def _val(t):
                if t in (0, 7): return struct.unpack("<B", f.read(1))[0]
                if t == 1:  return struct.unpack("<b", f.read(1))[0]
                if t == 2:  return struct.unpack("<H", f.read(2))[0]
                if t == 3:  return struct.unpack("<h", f.read(2))[0]
                if t == 4:  return struct.unpack("<I", f.read(4))[0]
                if t == 5:  return struct.unpack("<i", f.read(4))[0]
                if t == 6:  return struct.unpack("<f", f.read(4))[0]
                if t == 8:  return _str()
                if t == 9:
                    at = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0]
                    return [_val(at) for _ in range(n)]
                if t == 10: return struct.unpack("<Q", f.read(8))[0]
                if t == 11: return struct.unpack("<q", f.read(8))[0]
                if t == 12: return struct.unpack("<d", f.read(8))[0]
                raise ValueError(t)

            for _ in range(kv_count):
                key = _str()
                vtype = struct.unpack("<I", f.read(4))[0]
                value = _val(vtype)
                for suffix in all_wanted:
                    if key.endswith(suffix):
                        found[suffix] = value
                        break
                if len(found) == len(all_wanted):
                    break
    except Exception:
        return None

    if not all(k in found for k in ("attention.head_count", "embedding_length", "block_count")):
        return None

    hc = found["attention.head_count"]
    if isinstance(hc, (list, tuple)):  # per-layer head counts (Inkling 2)
        hc = max((int(h) for h in hc if h), default=0)
        if not hc:
            return None
    default_dim = found["embedding_length"] / hc
    key_dim = found.get("attention.key_length", default_dim)
    block_count = found["block_count"]
    full_attention_interval = found.get("full_attention_interval", 1)

    if full_attention_interval > 1:
        attn_layer_count = block_count // full_attention_interval
    else:
        attn_layer_count = block_count

    from core.gpu_pool import per_layer_kv_heads
    head_count_kv, attn_layer_count = per_layer_kv_heads(
        found.get("attention.head_count_kv", hc), attn_layer_count)

    return {
        "head_count": hc,
        "head_count_kv": head_count_kv,
        "key_dim": key_dim,
        "val_dim": found.get("attention.value_length", key_dim),
        "block_count": block_count,
        "attn_layer_count": attn_layer_count,
        "full_attention_interval": full_attention_interval,
    }


class LlamaCppEngine(BaseEngine):
    """llama.cpp server backend — manages a llama-server process per model."""

    # llama-server thinking arrives as a separate reasoning_content SSE field
    # that generate_streaming re-wraps in explicit <think>...</think> tags, so
    # the stream does NOT begin inside a thinking block.
    stream_starts_in_think = False

    def __init__(self, model_name: str, model_config: dict):
        self.model_name = model_name
        self.model_path = model_config["path"]
        self.port = model_config.get("port", 8081)
        self.num_gpu_layers = model_config.get("num_gpu_layers", 99)
        self.extra_flags = list(model_config.get("extra_flags", []))
        self.server_path = model_config.get("server_path", "llama-server")
        # Fits beside Holo's Orpheus voice server (e.g. a 5060 Ti-only model);
        # a CPU-only server (-ngl 0, the vision helper) never needs its card.
        self._coexists_with_orpheus = bool(model_config.get("coexists_with_orpheus"))             or self.num_gpu_layers == 0
        # Extra DLL/shared-lib dirs prepended to the child's PATH (per-model
        # override > global). A CUDA+ROCm build needs the ROCm runtime here:
        # without it ggml-hip.dll fails to load SILENTLY and "--device ROCm0"
        # dies as an unknown device, depending on which shell launched us.
        self._dll_dirs = list(model_config.get("dll_dirs") or [])
        # Cap from config — the engine will never launch above this, even if
        # set_target_tier is called with a larger value.  Semantics changed
        # with tier-aware launch: this is the upper bound, not the value.
        self._configured_num_ctx = model_config.get("num_ctx")
        self._health_timeout = model_config.get("health_timeout", HEALTH_TIMEOUT)
        # Optional explicit GPU pin. None ⇒ auto-pick the GPU with the most
        # free VRAM at load time (correct on multi-GPU rigs where the lower
        # PCI index is a display card, e.g. 1080 Ti for screens + 4090 for
        # inference).  Per-model override > env var > auto.
        self._configured_gpu_index = model_config.get("gpu_index")
        # Optional explicit share→device mapping for -ts splits: a list of
        # GPU-pool device indices, same order as the -ts shares.  Default
        # (None) maps biggest share → biggest-VRAM card, which matches how
        # split ratios are chosen in practice.
        self._split_gpu_indices = model_config.get("split_gpu_indices")
        # Per-model default reasoning effort; see DEFAULT_REASONING_EFFORT.
        self._configured_reasoning_effort = model_config.get("reasoning_effort")
        # Entry flag: the template cannot switch reasoning off (Inkling 2
        # ignores enable_thinking and still writes a short think block at
        # effort "none").  Thinking-off requests then ask for the lowest
        # effort, keep the server's reasoning parser on, and drop the
        # reasoning from the reply instead of letting it leak into content.
        self._reasoning_always = bool(model_config.get("reasoning_always"))
        # Entry key "reasoning_levels": the efforts the chat template accepts,
        # when it rejects others (Qwen4: off/low/high/xhigh; "medium" and
        # "none" raise a template error = HTTP 500 on every request). A level
        # it lacks goes to the nearest one up (medium -> high), and a
        # thinking-off request on a reasoning_always entry asks for "off".
        self._reasoning_levels = [str(x).lower() for x in model_config.get("reasoning_levels") or []]
        # Entry key "reasoning_off_level": what a thinking-off request asks for
        # when the template has no off switch at all (Muse Glimmer 1.5: only
        # low/medium/high/xhigh, anything else raises, and a missing effort
        # means xhigh).  Use with reasoning_always so the short think block
        # is dropped from the reply.
        self._reasoning_off_level = str(model_config.get("reasoning_off_level") or "").strip().lower() or None
        # Entry key "keep_reasoning": the chat template renders earlier
        # turns' reasoning_content, so the agent loop sends each round's
        # thinking back with its turn (RunConfig.keep_reasoning_chars).
        # Qwen3.5/3.6, LFM3: every turn after the last user message (= an
        # agent run's tool chain); Qwen4, Qwen3.8: every turn, with an EMPTY
        # think block where it is missing; Inkling 2: wherever it is sent.
        # Gemma 4's template ignores it. Measured on llama-server b12973
        # (Qwen4): reasoning_content in a request message is rendered in
        # place; Strata's frontend passes it to the template too.
        self.keep_reasoning = bool(model_config.get("keep_reasoning"))
        # Entry key "sampling": the sampler settings the model's release
        # recommends (e.g. Inkling 2: temp 1.0, top_k 50, top_p 1.0, min_p 0).
        # They override the caller's preset on every request, chat and agent
        # alike: a general preset tuned for another model family (balanced
        # temp 0.7 / top_p 0.9) sends Inkling into repetition loops on long
        # replies. Keys not named here still come from the caller's preset.
        self._model_sampling = dict(model_config.get("sampling") or {})
        # Entry flag: the model calls tools through its trained format, so
        # the chat tool loop sends real tool definitions instead of the
        # @marker prompt (api/web_tools.NATIVE_WEB_TOOLS).
        self.native_tools = bool(model_config.get("native_tools"))
        # Per-device VRAM requirements of the last gate pass, for the
        # launch-retry path: [(pool_device_index, needed_mb)].
        self._gate_requirements: list = []
        # Same pass, for the post-load spill check: weights+KV that must be
        # resident per device, and each device's usage before we launched.
        self._resident_floors: dict = {}
        self._pre_launch_used_mb: dict = {}
        # Tier-driven launch ctx, set by set_target_tier() before load().
        # When None, _compute_num_ctx falls back to the configured cap or the
        # legacy VRAM-fit heuristic.
        self._target_ctx: int | None = None
        self._target_exact = False
        self._num_ctx = None
        self._active_gpu_index: int | None = None
        self._process = None
        self._loaded = False
        # True when load() adopted a server some other process launched
        # (GUI, another API instance, or a machine-level scheduled task
        # that keeps a model warm).  Adopted servers are not ours to
        # terminate on unload.
        self._adopted = False
        # Entry key "external_launcher": a command (list) that starts an
        # OpenAI-compatible server which is NOT llama-server but mimics its
        # API (/health, /props, /v1/chat/completions with reasoning_content
        # and tool_calls) - e.g. Strata for Qwen3.8-Flash-Next.  load() runs
        # it instead of llama-server and skips the GGUF check and VRAM gate
        # (the server plans its own memory); unload() stops its whole process
        # tree, adopted or not, because the port is dedicated to this entry
        # and the server holds a GPU the next model needs.
        self._external_cmd = list(model_config.get("external_launcher") or [])
        # 127.0.0.1, not localhost: on Windows "localhost" tries ::1 first
        # and each new connection paid ~2 s before falling back to IPv4.
        self._base_url = f"http://127.0.0.1:{self.port}"
        self._last_gen_stats = {}
        # GPU-pool device list for the load in progress: the split gate asks
        # for it on every tier it tries, and one enumeration (nvidia-smi +
        # DXGI) per load() is enough.  None = no load in progress (always
        # ask the pool); False = load in progress, not fetched yet.
        self._device_snapshot = None
        # monotonic time of the last positive /health from a server we did
        # not spawn (see HEALTH_CACHE_S).
        self._health_ok_at = float("-inf")

    def set_target_tier(self, tier: int, exact: bool = False) -> None:
        """Set the launch ctx for the next load(), capped at the configured cap.

        Called by the request router (api/server.py) before engine.load() so
        the engine launches with a ctx sized for the actual workload instead
        of the model's max context.  Has no effect on a currently-loaded
        engine; a relaunch (unload + load) is required for the change to
        take effect — the queue handles that on a tier change.

        exact=True (the user's explicit reload-at-N): adoption must match
        the ctx exactly, not merely meet it. Without this a downsize
        request re-adopts the bigger still-running server — "bigger is
        fine" is right for implicit tier picks but wrong when the user is
        deliberately trading window for prefill speed.
        """
        if not isinstance(tier, int) or tier <= 0:
            return
        if self._configured_num_ctx and tier > self._configured_num_ctx:
            tier = self._configured_num_ctx
        self._target_ctx = tier
        self._target_exact = bool(exact)

    def current_tier(self) -> int:
        """The live engine's loaded ctx, or 0 if unloaded."""
        return self._num_ctx or 0

    # =====================================================================
    # BaseEngine — LIFECYCLE
    # =====================================================================

    def _is_server_healthy(self) -> bool:
        try:
            req = urllib.request.Request(f"{self._base_url}/health")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
                return data.get("status") == "ok"
        except Exception:
            return False

    def _served_props(self) -> tuple[str | None, int | None]:
        """(model_path, n_ctx) reported by the server on our port (GET /props).

        Either element is None when it can't be determined — endpoint
        missing, timeout, unexpected shape.  Callers must treat None as
        "unknown", not as a match.
        """
        try:
            req = urllib.request.Request(f"{self._base_url}/props")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
            n_ctx = (data.get("default_generation_settings") or {}).get("n_ctx") \
                or data.get("n_ctx")
            return (data.get("model_path") or None,
                    int(n_ctx) if n_ctx else None)
        except Exception:
            return None, None

    def _get_kv_quant_bpe(self):
        """(bpe_k, bpe_v) from -ctk/-ctv in extra_flags.  Defaults to f16."""
        bpe_k = bpe_v = 2.0
        flags = self.extra_flags
        for i, flag in enumerate(flags):
            if flag == "-ctk" and i + 1 < len(flags):
                bpe_k = _KV_QUANT_BPE.get(flags[i + 1], 2.0)
            elif flag == "-ctv" and i + 1 < len(flags):
                bpe_v = _KV_QUANT_BPE.get(flags[i + 1], 2.0)
        return bpe_k, bpe_v

    _EFFORT_LADDER = ("minimal", "low", "medium", "high", "xhigh", "max")

    def _accepted_effort(self, effort):
        """`effort` as a level the template accepts (see reasoning_levels):
        itself if listed, else the nearest listed level up, else the top one."""
        levels = [lv for lv in self._reasoning_levels if lv not in ("off", "none")]
        if not effort or not levels or effort in levels:
            return effort
        ladder = self._EFFORT_LADDER
        rank = ladder.index(effort) if effort in ladder else ladder.index("medium")
        up = [lv for lv in levels if lv in ladder and ladder.index(lv) >= rank]
        return min(up, key=ladder.index) if up else max(
            (lv for lv in levels if lv in ladder), key=ladder.index, default=levels[-1])

    def _effort_off(self):
        if self._reasoning_off_level:
            return self._reasoning_off_level
        return "off" if "off" in self._reasoning_levels else "none"

    def _default_reasoning_effort(self):
        """Effort for thinking requests that don't set one, or None.

        Model entry "reasoning_effort" > $ARTIFEX_REASONING_EFFORT >
        DEFAULT_REASONING_EFFORT.  "none" (or empty) sends nothing, which
        leaves the chat template's own default in charge.
        """
        value = self._configured_reasoning_effort
        if value is None:
            value = os.environ.get("ARTIFEX_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
        value = (value or "").strip().lower()
        return None if value in ("", "none") else value

    def _get_kv_quant_str(self) -> str:
        """KV quant type name from -ctk / --cache-type-k in extra_flags.
        Defaults to 'f16'."""
        flags = self.extra_flags
        for i, flag in enumerate(flags):
            if flag in ("-ctk", "--cache-type-k") and i + 1 < len(flags):
                return flags[i + 1]
        return "f16"

    def _resolve_gpu_index(self, pool) -> int:
        """Pick the GPU to load on.

        Priority: model_config['gpu_index'] > $ARTIFEX_GPU_INDEX > auto-pick
        (the GPU with the most free VRAM).  Falls back to 0 when nvidia-smi
        is unavailable so single-GPU and headless boxes keep working.
        """
        if self._configured_gpu_index is not None:
            return int(self._configured_gpu_index)

        env_idx = os.environ.get("ARTIFEX_GPU_INDEX")
        if env_idx not in (None, ""):
            try:
                return int(env_idx)
            except ValueError:
                _log.warning(
                    "ARTIFEX_GPU_INDEX=%r is not an int, ignoring", env_idx,
                )

        # find_best_device(0) returns the device with max free VRAM, or None
        # if no devices were enumerated (no nvidia-smi).
        picked = pool.find_best_device(0)
        if picked is None:
            _log.info("No GPUs enumerated; defaulting to device 0")
            return 0
        return picked

    def _prepend_dll_dirs(self, env: dict) -> None:
        """Put configured dll_dirs in front of env["PATH"], in config order.

        Missing dirs are skipped with a warning rather than failing the
        launch: the server may not need them (e.g. a CUDA-only device list).
        """
        present = []
        for d in self._dll_dirs:
            if os.path.isdir(d):
                present.append(d)
            else:
                _log.warning("dll_dirs entry does not exist: %s", d)
        if present:
            env["PATH"] = os.pathsep.join(present + [env.get("PATH", "")])

    def _parse_ts_shares(self) -> list:
        """Relative device shares from -ts / --tensor-split, or []."""
        flags = self.extra_flags
        for i, f in enumerate(flags):
            if f in ("-ts", "--tensor-split") and i + 1 < len(flags):
                try:
                    shares = [float(x)
                              for x in flags[i + 1].replace("/", ",").split(",")
                              if x.strip()]
                except ValueError:
                    return []
                return shares if sum(shares) > 0 else []
        return []

    def _split_assignment(self, pool, shares) -> "list | None":
        """Map -ts share positions onto GPU-pool devices.

        Returns [(share_pos, pool_device_index, fraction)] covering every
        share, or None when the pool knows fewer devices than the split
        has shares (caller falls back to the single-device gate).

        Mapping: config `split_gpu_indices` when given; otherwise greedy —
        largest share to the largest-total-VRAM device.  llama.cpp's own
        device order (Vulkan/CUDA enumeration) is not observable from
        here, but split ratios are in practice written to match card
        sizes, so capacity-greedy reproduces the real assignment; the
        config key covers rigs where it doesn't.
        """
        total = sum(shares)
        if total <= 0:
            return None
        # One enumeration per load(): the step-down loop calls the gate once
        # per tier, and the device LIST does not change between tiers (free
        # VRAM is refreshed per device by the gate itself).
        devices = getattr(self, "_device_snapshot", None)
        if devices is None or devices is False:
            in_load = devices is False
            devices = pool.get_device_status()
            if in_load:
                self._device_snapshot = devices
        if len(devices) < len(shares):
            _log.warning(
                "Split gate: %d -ts shares but only %d known device(s) — "
                "falling back to single-device gating", len(shares), len(devices))
            return None

        if (isinstance(self._split_gpu_indices, (list, tuple))
                and len(self._split_gpu_indices) == len(shares)):
            known = {d["index"] for d in devices}
            if all(idx in known for idx in self._split_gpu_indices):
                return [(pos, int(idx), shares[pos] / total)
                        for pos, idx in enumerate(self._split_gpu_indices)]
            _log.warning("split_gpu_indices %r references unknown devices "
                         "(known: %s) — using capacity-greedy mapping",
                         self._split_gpu_indices, sorted(known))

        by_share = sorted(range(len(shares)), key=lambda p: -shares[p])
        by_capacity = sorted(devices, key=lambda d: -d["memory_total_mb"])
        assignment = [
            (pos, by_capacity[rank]["index"], shares[pos] / total)
            for rank, pos in enumerate(by_share)
        ]
        return sorted(assignment)

    def _vram_gate(self, pool, gpu_index: int, wait_timeout: float) -> None:
        """Verify every device the launch will touch has room; raise if not.

        Split configs (-ts) are gated PER DEVICE: each card only needs its
        own share of weights and KV, and each card must individually have
        that much free — the historical single-device gate saw only the
        share of one (NVIDIA) card and let the other card OOM.

        On a split, EVERY device is charged half the single-device compute
        buffer, primary included.  COMPUTE_BUFFER_MB is calibrated for one
        card holding all the layers; when the model is split no card does,
        so charging the primary the full amount is simply the wrong shape.
        It cost a real feature: at -ts 5.8,10.2 the primary's share of a
        27B plus a flat 1000 MB landed 71 MB over the 8 GB card's free
        VRAM, so every load of that config was refused and silently
        stepped down a tier — while the configuration it refused had been
        measured running at 270 tok/s prefill with ~300 MB to spare.

        Half is still an under-reserve on the layer-heavy side: measured
        on a 2-way Vulkan split of a 27B, graph+staging is ~550 MB on the
        primary and ~880 MB on the secondary that a 5,11 split gives 69%
        of the layers.  It is left under-reserved on purpose — raising it
        to the measured value refuses configs that demonstrably run,
        because the other terms err the same way: weight is taken from
        FILE size, and a GGUF carrying an MTP/nextn block that llama.cpp
        discards when spec decoding is off ("unused tensor
        blk.N.nextn.* -- ignoring") overstates resident weight by ~300 MB.
        The two errors are the same size as the margin being tested, so
        tightening one alone just trades false accepts for false refusals.

        What a split does get on top is SPLIT_PREFILL_HEADROOM_MB of free
        space that must survive the load — prefill's batch-sized buffers
        are allocated above the loaded footprint, and a card with no room
        left for them runs its prefill out of shared system memory while
        decode still looks fine.  Net against the old policy: the primary
        goes 1000 → 750 and secondaries 500 → 750.

        Do not read this gate as a spill guard.  Over-committing a card
        does not OOM on WDDM — the driver demotes the overflow to shared
        system memory, the model loads and answers, and only decode
        speed collapses (measured 35 → 8 tok/s).  The check that catches
        that is _check_resident_after_load, which compares real
        residency against this estimate once the server is up.
        """
        from core.gpu_pool import COMPUTE_BUFFER_MB, SPLIT_PREFILL_HEADROOM_MB
        kv_quant_str = self._get_kv_quant_str()
        requirements = []   # [(device_index, needed_mb)]
        # Weight+KV per device, and what other processes already held when
        # we looked: the two numbers _check_resident_after_load needs to
        # tell "loaded" from "loaded, minus what WDDM paged out".
        floors = {}
        baseline = {}

        shares = self._parse_ts_shares()
        assignment = self._split_assignment(pool, shares) if len(shares) >= 2 else None
        if assignment:
            plan = [(dev_idx, frac, COMPUTE_BUFFER_MB // 2)
                    for _pos, dev_idx, frac in assignment]
            headroom_mb = SPLIT_PREFILL_HEADROOM_MB
        else:
            plan = [(gpu_index, None, None)]
            headroom_mb = 0

        for dev_idx, frac, comp in plan:
            alloc = pool.estimate_allocation_mb(
                self.model_path, self._num_ctx, kv_quant=kv_quant_str,
                device_index=dev_idx, extra_flags=self.extra_flags,
                split_fraction_override=frac,
                compute_buffer_override_mb=comp,
            )
            requirements.append((dev_idx, (
                alloc["model_weight_mb"] + alloc["kv_cache_mb"]
                + alloc["compute_buffer_mb"] + headroom_mb)))
            floors[dev_idx] = alloc["model_weight_mb"] + alloc["kv_cache_mb"]
            dev = pool.refresh_device(dev_idx)
            baseline[dev_idx] = dev.memory_used_mb if dev else None

        self._gate_requirements = requirements
        self._resident_floors = floors
        self._pre_launch_used_mb = baseline
        # Not part of the verdict (see the docstring: tightening one term
        # alone trades false accepts for false refusals on configs that are
        # measured to run), but a refused or spilled load is much easier to
        # read with the number in the log.
        try:
            from core.gpu_pool import mmproj_offload_mb
            mmproj_mb = mmproj_offload_mb(self.extra_flags)
        except Exception:
            mmproj_mb = 0.0
        if mmproj_mb:
            _log.info("VRAM gate: --mmproj is offloaded (~%.0f MB on the "
                      "first device) and is NOT included in the figures below",
                      mmproj_mb)
        for dev_idx, needed_mb in requirements:
            _log.info("VRAM gate: need %.0f MB free on GPU %d (ctx=%d)",
                      needed_mb, dev_idx, self._num_ctx)
            if not pool.wait_for_vram(needed_mb, device_index=dev_idx,
                                      timeout=wait_timeout):
                dev = pool.refresh_device(dev_idx)
                name = f" ({dev.name})" if dev else ""
                free = f", {dev.memory_free_mb:.0f} MB free" if dev else ""
                raise RuntimeError(
                    f"VRAM gate refused ctx={self._num_ctx}: need "
                    f"{needed_mb:.0f} MB free on GPU {dev_idx}{name}{free}. "
                    f"Close GPU-heavy apps or use a smaller context tier."
                )

    def _check_resident_after_load(self, pool) -> None:
        """Warn when part of the model landed in shared system memory.

        WDDM does not refuse an over-committed GPU allocation the way a
        CUDA malloc does: it demotes the overflow to shared system memory.
        llama-server then loads, reports healthy, and answers correctly —
        while every token that touches a demoted page pays a PCIe round
        trip.  Nothing in the launch path can see this.  Residency can:
        weights and KV are allocations that MUST be resident to run at
        speed, so a device holding less than that floor is holding the
        remainder in host RAM.

        The signature is inverted residency — MORE context allocated,
        LESS VRAM resident.  Measured on a 2-way Vulkan split of a 27B
        (5,11 across an 8 GB and a 12 GB card): at 32k ctx the 12 GB card
        holds 11951 MB and decodes 35 tok/s; at 64k ctx it holds 11007 MB
        — 900 MB LESS while needing 400 MB more — and decodes 8 tok/s.

        Warn only.  The tier step-down in load() acts on a refusal from
        the gate, which is arithmetic done before launch; this runs after,
        on a coarse signal, and auto-reloading here would silently throw
        away the context tier the caller just asked for.
        """
        floors = getattr(self, "_resident_floors", None)
        if not floors:
            return
        pre = getattr(self, "_pre_launch_used_mb", {}) or {}
        for dev_idx, floor_mb in floors.items():
            base_mb = pre.get(dev_idx)
            dev = pool.refresh_device(dev_idx)
            if dev is None or base_mb is None:
                continue
            # What THIS server added, net of whatever else was already on
            # the card (desktop compositor, browser, another model).
            resident_mb = dev.memory_used_mb - base_mb
            if resident_mb >= floor_mb - SPILL_TOLERANCE_MB:
                continue
            _log.warning(
                "VRAM SPILL on GPU %d (%s): weights+KV need %.0f MB resident "
                "but only %.0f MB of dedicated VRAM was added by this launch "
                "— roughly %.0f MB is in shared system memory and decode will "
                "be PCIe-bound. Drop the context tier (ctx=%d) or shift -ts "
                "share away from this card.",
                dev_idx, dev.name, floor_mb, resident_mb,
                floor_mb - resident_mb, self._num_ctx,
            )

    def _compute_num_ctx(self) -> int:
        # Tier picker takes priority — set by request router via set_target_tier
        if self._target_ctx:
            return self._target_ctx
        # Configured cap from llama_cpp_config.json — legacy default
        if self._configured_num_ctx:
            return self._configured_num_ctx
        from core.ollama_ctx import (
            _get_total_vram_mb, SYSTEM_RESERVE_MB, MODEL_OVERHEAD_FACTOR,
            STANDARD_BUCKETS, MIN_CTX,
        )
        total_mb = _get_total_vram_mb()
        if not total_mb:
            return 8192
        try:
            file_mb = os.path.getsize(self.model_path) / (1024 ** 2)
        except OSError:
            return 8192
        model_loaded_mb = file_mb * MODEL_OVERHEAD_FACTOR
        available_mb = total_mb - SYSTEM_RESERVE_MB - model_loaded_mb
        if available_mb <= 0:
            return MIN_CTX

        kv_per_token_mb = None
        params = _read_gguf_kv_params(self.model_path)
        if params:
            bpe_k, bpe_v = self._get_kv_quant_bpe()
            attn_layers = params["attn_layer_count"]
            kv_bytes = (
                attn_layers * params["head_count_kv"]
                * (params["key_dim"] * bpe_k + params["val_dim"] * bpe_v)
            )
            kv_per_token_mb = kv_bytes / (1024 ** 2)
            _log.info(
                "GGUF KV sizing: %d attn_layers (of %d total, interval=%d) × %d kv_heads × "
                "(%.0f×%.3f + %.0f×%.3f) → %.4f MB/tok",
                attn_layers, params["block_count"], params["full_attention_interval"],
                params["head_count_kv"],
                params["key_dim"], bpe_k, params["val_dim"], bpe_v,
                kv_per_token_mb,
            )

        if kv_per_token_mb is None:
            kv_per_token_mb = 128 / 1024

        max_tokens = int((available_mb * 0.90) / kv_per_token_mb)
        for bucket in reversed(STANDARD_BUCKETS):
            if bucket <= max_tokens:
                return bucket
        return MIN_CTX

    def load(self, status_callback=None):
        # Our own child that is still running counts as loaded without asking
        # it: generate_streaming calls load() before every request, and one
        # /health answer slower than 3 s used to send a busy server down the
        # relaunch path below - gating against VRAM its own child held and
        # spawning a second server onto the bound port.
        if self._loaded and self.is_loaded():
            return
        # Orpheus (Holo's "tara" voice) borrows the 6700 XT; a model that may
        # need that card gets it back before it loads (and keeps it).
        from core.services import orpheus_tts
        orpheus_tts.gpu_claimed(self.model_name, self._coexists_with_orpheus)
        if self._external_cmd:
            self._load_external(status_callback)
            return

        # Another process (API server, GUI, or a machine-level scheduled
        # task that keeps a model warm) may already have a healthy server
        # on our port — adopt it instead of launching a duplicate.  Verify
        # it serves OUR model first: a stale orphan from a different model
        # config answers /health just as happily, and adopting it blindly
        # would turn a model switch into a no-op that returns wrong-model
        # completions.
        # One-shot: exact matching must not leak into later implicit loads,
        # where adopting a bigger server is correct.  Captured ONCE here for
        # both the adoption check and the VRAM gate: the gate used to re-read
        # the attribute after the adoption block had already cleared it, so
        # an explicit reload that found a server on the port was gated as an
        # implicit one and stepped down silently instead of refusing.
        exact_request = self._target_exact
        self._target_exact = False
        if self._is_server_healthy():
            served, served_ctx = self._served_props()
            ours = os.path.basename(self.model_path).casefold()
            if self._target_ctx and served_ctx and exact_request:
                ctx_ok = served_ctx == self._target_ctx
            else:
                ctx_ok = not (self._target_ctx and served_ctx
                              and served_ctx < self._target_ctx)
            if served and os.path.basename(served).casefold() == ours and ctx_ok:
                self._loaded = True
                self._adopted = True
                # Record the ADOPTED server's real ctx: current_tier() must
                # report what actually serves, and the queue's tier-upgrade
                # comparison is meaningless against a stale/unset value.
                if served_ctx:
                    self._num_ctx = served_ctx
                _log.info(
                    "Adopting existing llama-server on port %d (verified: %s, ctx=%s)",
                    self.port, os.path.basename(served), served_ctx,
                )
                if status_callback:
                    status_callback(f"llama-server already running — {self.model_name}")
                return
            if served and os.path.basename(served).casefold() == ours and not ctx_ok:
                _log.warning(
                    "Healthy llama-server on port %d serves ctx=%s but %d is "
                    "needed — terminating it and relaunching bigger",
                    self.port, served_ctx, self._target_ctx,
                )
                self._reclaim_port_or_raise()
            else:
                # Wrong model, or a build too old to report one (served is
                # None): reclaim the port and launch our own.  This is the
                # stale-orphan path that adopted-server termination used to
                # cover from the unload side.
                _log.warning(
                    "Healthy llama-server on port %d serves %r, not %r — "
                    "terminating it and launching our own",
                    self.port, served, os.path.basename(self.model_path),
                )
                self._reclaim_port_or_raise()

        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Model GGUF not found: {self.model_path}")

        self._num_ctx = self._compute_num_ctx()

        # ── VRAM gate ──
        from core.gpu_pool import get_pool, DEFAULT_VRAM_WAIT_TIMEOUT
        pool = get_pool()

        gpu_index = self._resolve_gpu_index(pool)
        self._active_gpu_index = gpu_index

        # Let any just-freed VRAM finish draining before we allocate into
        # it.  A model switch kills the previous server moments before this
        # point, and launching into a half-reclaimed card puts part of the
        # new model in shared system memory — the load succeeds, the model
        # answers, and decode runs ~3x slow.  Free MB alone cannot see that
        # (it reads plentiful immediately), so this waits on the derivative
        # instead.  Costs two poll intervals (3 s) on an idle box.
        settled = pool.wait_for_vram_settled()

        # Gate the planned tier on EVERY device the launch touches.  On
        # refusal, implicit loads walk DOWN the tier ladder until a tier
        # fits — the conversation-side pre-flight compaction then fits the
        # session into whatever loads — instead of launching into an OOM.
        # Explicit user reloads (exact tier) refuse outright so the caller
        # can restore the previous tier and tell the user.
        #
        # The long first-pass wait exists for WDDM reclaim lag.  When the
        # settle check above has just shown free VRAM is no longer moving,
        # there is no reclaim left to wait out: a tier that does not fit now
        # will not fit in 30 s either, so a refusal only needs a quick look.
        gate_timeout = (SETTLED_GATE_TIMEOUT if settled is True
                        else DEFAULT_VRAM_WAIT_TIMEOUT)
        reclaimed = False
        # -ngl 0 puts nothing on a GPU (a CPU-only helper model), so
        # there is no VRAM to gate. Charging it the GPU estimate would refuse
        # or step down a model that never touches the card.
        self._device_snapshot = False
        while self.num_gpu_layers:
            try:
                self._vram_gate(pool, gpu_index, wait_timeout=gate_timeout)
                break
            except RuntimeError as e:
                # A model server nobody owns any more (left by a closed CLI or
                # GUI, or a crashed API run) is not a reason to step down:
                # stop it and gate the same tier again, once.
                if not reclaimed:
                    reclaimed = True
                    if self._reclaim_orphan_servers(status_callback):
                        pool.wait_for_vram_settled()
                        continue
                lower = max((t for t in CTX_TIERS if t < (self._num_ctx or 0)),
                            default=None)
                # No lower RUNG is not the same as no lower CTX.  A model
                # capped below CTX_TIERS[0] — the 16384-ctx vision entry —
                # used to land here with lower=None and raise on the spot, so
                # any VRAM shortfall became an instant hard failure with no
                # fallback, while the message told the user to "use a smaller
                # context tier" that does not exist.  Halve instead, down to
                # MIN_CTX.  The vision tier walks 16384 → 8192 → 4096, each
                # still large enough for a single image plus a real answer.
                if lower is None:
                    halved = (self._num_ctx or 0) // 2
                    if halved >= MIN_CTX:
                        lower = halved
                if exact_request or lower is None:
                    raise
                _log.warning("%s — stepping down to ctx=%d", e, lower)
                if status_callback:
                    status_callback(
                        f"VRAM tight: stepping context {self._num_ctx} → {lower}")
                self._num_ctx = lower
                # The first pass already waited out any WDDM reclaim lag;
                # retries only need a quick look.
                gate_timeout = SETTLED_GATE_TIMEOUT
        self._device_snapshot = None

        if status_callback:
            status_callback(
                f"Starting llama-server: {self.model_name} "
                f"(port {self.port}, ctx {self._num_ctx})..."
            )

        cmd = [
            self.server_path,
            "-m", self.model_path,
            "--port", str(self.port),
            "-ngl", str(self.num_gpu_layers),
            "-c", str(self._num_ctx),
        ]
        cmd.extend(self.extra_flags)

        # PCI_BUS_ID ordering aligns CUDA's view with nvidia-smi's, so the
        # index we resolved against the pool also points at the same device
        # inside llama-server.  CUDA's default FASTEST_FIRST would otherwise
        # reorder by compute capability and silently flip the indices.
        launch_env = os.environ.copy()
        launch_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        # A -ts split intends MULTIPLE devices — pinning visibility to one
        # card would break a CUDA-build split (Vulkan ignores the var).
        if len(self._parse_ts_shares()) < 2:
            launch_env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

        # llama-server.exe depends on ggml-cuda.dll, which in turn depends on
        # cudart64_12.dll / cublas64_12.dll / cublasLt64_12.dll. If the CUDA
        # Toolkit's bin dir is not on PATH, Windows can't resolve them and the
        # process dies at the loader with exit code 0xC0000135 (DLL_NOT_FOUND)
        # before producing any output. Prepend the newest installed CUDA bin
        # dir to PATH for the child so the launch is self-contained.
        if sys.platform == "win32":
            cuda_root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
            if os.path.isdir(cuda_root):
                versions = sorted(
                    (d for d in os.listdir(cuda_root) if d.startswith("v")),
                    reverse=True,
                )
                for v in versions:
                    cuda_bin = os.path.join(cuda_root, v, "bin")
                    if os.path.isfile(os.path.join(cuda_bin, "cudart64_12.dll")):
                        launch_env["PATH"] = cuda_bin + os.pathsep + launch_env.get("PATH", "")
                        break

        self._prepend_dll_dirs(launch_env)

        _log.info("llama-server cmd: %s  (CUDA_VISIBLE_DEVICES=%d)",
                  " ".join(cmd), gpu_index)

        # Capture llama-server's combined stdout+stderr to a file. Two reasons:
        # (1) llama-server prints model-loading details (and load failures)
        # to STDOUT, not stderr — DEVNULL'ing stdout used to hide the real
        # cause of every launch crash. (2) Python pipe buffers drop the tail
        # of output on abnormal exit, so error messages near the crash often
        # never reached us. A file has no buffer limit and outlives the
        # process for forensic reads.
        launch_log_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "logs",
        )
        os.makedirs(launch_log_dir, exist_ok=True)
        launch_log_path = os.path.join(
            launch_log_dir, f"llama-server-port{self.port}.log"
        )

        max_launch_attempts = 2
        launch_retry_delay = 5.0

        # What we are about to start is OURS, whatever this engine object held
        # before.  A front-end that keeps one engine (GUI, CLI, the vision
        # helper) can have adopted a server that has since died; without this
        # the stale flag made unload() "release" our own child unterminated,
        # leaving it and its VRAM behind.
        self._adopted = False

        for attempt in range(max_launch_attempts):
            launch_log_fh = open(launch_log_path, "wb")
            try:
                self._process = spawn(
                    cmd, stdout=launch_log_fh, stderr=subprocess.STDOUT,
                    env=launch_env,
                )
            except FileNotFoundError:
                launch_log_fh.close()
                raise FileNotFoundError(
                    f"'{self.server_path}' not found. Install llama.cpp or set "
                    f"server_path in llama_cpp_config.json to the full path."
                )
            # Parent doesn't need its handle once the child has inherited it.
            launch_log_fh.close()

            timeout = self._health_timeout
            start = time.monotonic()
            launch_failed = False

            while time.monotonic() - start < timeout:
                if self._process.poll() is not None:
                    try:
                        with open(launch_log_path, "rb") as f:
                            launch_output = f.read().decode("utf-8", errors="replace")
                    except OSError as e:
                        launch_output = f"(could not read {launch_log_path}: {e})"
                    _log.error(
                        "llama-server crashed (attempt %d, code %d). Launch log: %s\n%s",
                        attempt + 1, self._process.returncode,
                        launch_log_path, launch_output,
                    )
                    if attempt < max_launch_attempts - 1:
                        _log.warning(
                            "llama-server crashed on startup (attempt %d/%d, "
                            "code %d) — retrying in %.0fs...",
                            attempt + 1, max_launch_attempts,
                            self._process.returncode, launch_retry_delay,
                        )
                        self._process = None
                        time.sleep(launch_retry_delay)
                        for _dev_idx, _need_mb in (self._gate_requirements
                                                   or [(gpu_index, 0)]):
                            pool.wait_for_vram(_need_mb, device_index=_dev_idx,
                                               timeout=10)
                        launch_failed = True
                        break
                    raise RuntimeError(
                        f"llama-server exited with code {self._process.returncode}.\n"
                        f"Full launch log: {launch_log_path}\n"
                        f"Last 4000 chars:\n{launch_output[-4000:]}"
                    )
                if self._is_server_healthy():
                    self._loaded = True
                    _log.info(
                        "llama-server ready: %s (port %d, ctx %d, ngl %d)",
                        self.model_name, self.port, self._num_ctx, self.num_gpu_layers,
                    )
                    if self.num_gpu_layers:
                        self._check_resident_after_load(pool)
                    if status_callback:
                        status_callback(
                            f"llama-server ready — {self.model_name} (ctx={self._num_ctx})"
                        )
                    return
                time.sleep(HEALTH_POLL_INTERVAL)
            else:
                self._kill_process()
                raise TimeoutError(
                    f"llama-server did not become healthy within {timeout}s.\n"
                    f"Launch log: {launch_log_path}\n"
                    f"Check that the model fits in VRAM and the GGUF is valid."
                )

            if not launch_failed:
                break

    def _on_stream_stall(self, waited: float):
        """A stream sent nothing for `waited` s. Raise a ConnectionError that
        says so; if the server no longer answers /health, stop our own
        child first so the next request launches a fresh one instead of
        adopting or waiting on a dead one."""
        healthy = self._is_server_healthy()
        _log.warning("llama-server on port %d sent nothing for %.0f s "
                     "(healthy=%s) - giving the request up",
                     self.port, waited, healthy)
        if not healthy and self._process is not None:
            self._kill_process()
            self._loaded = False
            raise ConnectionError(
                f"llama-server stopped responding (nothing for {waited:.0f} s) "
                "and was stopped; the next request starts it again.")
        raise ConnectionError(
            f"llama-server sent nothing for {waited:.0f} s, so the request "
            "was given up. It still answers health checks: it may be busy "
            "with another client's request, or stuck (reload the model if "
            "this repeats). ARTIFEX_STREAM_STALL_S sets the limit.")

    def _kill_process(self):
        """Stop the llama-server bound to this engine.

        Three paths, mirroring how load() acquired the server:

        - We spawned it: terminate via our Popen handle.
        - We adopted it: leave it RUNNING and just drop our reference.
          Adopted means another process owns it (the GUI, or a scheduled
          task that keeps a model warm for tailnet clients); the idle
          unload exists to free VRAM *this engine* allocated, and killing
          an externally-owned server turns "release to free VRAM" into a
          machine-wide outage until someone relaunches it.  The stale-
          orphan hazard that adopted-kill used to cover is now handled at
          adoption time: load() verifies the served model via /props and
          reclaims the port on mismatch, so a wrong-model orphan can't be
          silently re-adopted.
        - Neither (state lost, e.g. a previous API run crashed after
          spawning): look up the listener by port and terminate it.
        """
        if self._adopted:
            _log.info(
                "Releasing adopted llama-server on port %d without "
                "terminating it (externally managed)", self.port,
            )
        elif self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
        elif self._is_server_healthy():
            self._kill_listener_on_port()
        self._process = None
        self._adopted = False

    def _reclaim_port_or_raise(self):
        """Stop the server on our port, or refuse to launch next to it.

        Launching anyway ends one of two ways, both worse than an error: our
        llama-server fails to bind and the real cause is buried in a crash
        log, or the health loop sees the OLD server's "ok" first and marks
        this engine loaded on a model it does not serve.
        """
        if self._kill_listener_on_port() is False and self._is_server_healthy():
            raise RuntimeError(
                f"Port {self.port} is held by a healthy server that is not a "
                f"llama-server process Artifex can stop, and it does not "
                f"serve {os.path.basename(self.model_path)} at the context "
                f"needed. Stop it, or give this model entry a different "
                f"\"port\" in llama_cpp_config.json."
            )

    def _kill_listener_on_port(self):
        """Find and terminate a llama-server listening on self.port.

        Returns False when no matching process was found (nothing was
        stopped), True otherwise.

        Used when the port must be reclaimed from a server we did not
        spawn and cannot adopt: a wrong-model orphan found at adoption
        time, or a leftover from a crashed previous run.  Scopes the
        kill to processes whose executable name contains 'llama-server'
        so an unrelated service that happens to bind the port is left
        alone.
        """
        import psutil
        matches: list[psutil.Process] = []
        for proc in psutil.process_iter(["pid", "name", "exe"]):
            try:
                name = (proc.info.get("name") or "").lower()
                exe = (proc.info.get("exe") or "").lower()
                if "llama-server" not in name and "llama-server" not in exe:
                    continue
                conns = proc.net_connections(kind="tcp")
                for conn in conns:
                    if (
                        conn.laddr is not None
                        and conn.laddr.port == self.port
                        and conn.status == psutil.CONN_LISTEN
                    ):
                        matches.append(proc)
                        break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if not matches:
            _log.warning(
                "Adopted server on port %d but no matching llama-server "
                "process found to terminate; orphan may persist",
                self.port,
            )
            return False

        for proc in matches:
            try:
                _log.info(
                    "Terminating llama-server pid=%d holding port %d",
                    proc.pid, self.port,
                )
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except psutil.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                _log.warning("Could not terminate pid=%d: %s", proc.pid, e)

        # Brief settle so the next load()'s health check doesn't race the
        # OS releasing the listening socket.
        time.sleep(0.5)
        return True

    def _load_external(self, status_callback=None):
        """Start (or take over) the external_launcher server on our port.

        The launch ctx follows the same tier rules as llama-server: the
        router's target tier (capped at the entry's num_ctx) or the cap.  A
        "{ctx}" in the launcher command is replaced by it.  A running server
        is taken over only when its ctx fits: at least the target, or exactly
        the target for an explicit user reload; otherwise it is restarted.
        """
        target = self._target_ctx or self._configured_num_ctx
        exact = self._target_exact
        self._target_exact = False
        if self._is_server_healthy():
            _, served_ctx = self._served_props()
            if target and served_ctx and (served_ctx != target if exact else served_ctx < target):
                _log.info("External server on port %d serves ctx=%s, %s needed - restarting it",
                          self.port, served_ctx, target)
                self._kill_external_tree()
            else:
                _log.info("External server already healthy on port %d - taking it over", self.port)
        if not self._is_server_healthy():
            if status_callback:
                status_callback(f"Starting {self.model_name} (external server, port {self.port}, ctx {target})...")
            cmd = [str(a).replace("{ctx}", str(target or "")) for a in self._external_cmd]
            log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"external-server-port{self.port}.log")
            with open(log_path, "wb") as fh:
                self._process = spawn(
                    cmd, stdout=fh, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            start = time.monotonic()
            while not self._is_server_healthy():
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"{self.model_name}: external server exited with code "
                        f"{self._process.returncode} before it was ready (see {log_path})")
                if time.monotonic() - start > self._health_timeout:
                    self._kill_external_tree()
                    raise RuntimeError(
                        f"{self.model_name}: external server not ready after "
                        f"{self._health_timeout}s (see {log_path})")
                time.sleep(2)
        _, served_ctx = self._served_props()
        self._num_ctx = served_ctx or target
        self._adopted = False
        self._loaded = True
        if status_callback:
            status_callback(f"{self.model_name} ready (ctx {self._num_ctx})")

    def _kill_external_tree(self):
        """Stop the external server: our Popen handle and whatever listens on
        the port, each with all of its children (python -> engine exe)."""
        from core.proc_tree import stop_port_tree
        own = self._process.pid if self._process is not None and self._process.poll() is None else None
        stop_port_tree(self.port, [own] if own else [])
        self._process = None
        time.sleep(1.0)

    def _reclaim_orphan_servers(self, status_callback=None) -> int:
        """Stop servers on other configured model ports that no live Artifex
        process owns (see proc_tree.orphan_listeners). Returns how many."""
        from core.config import get_llama_cpp_models, _load_llama_cpp_config
        from core.proc_tree import orphan_listeners, stop_port_tree
        try:
            # An entry without its own "port" runs on the config's
            # default_port (get_llama_cpp_model_config), not on a hardcoded
            # 8081: scan the port its engine actually launched on.
            default_port = (_load_llama_cpp_config() or {}).get("default_port", 8081)
            ports = {int(cfg.get("port", default_port))
                     for cfg in get_llama_cpp_models().values()} - {self.port}
            orphans = orphan_listeners(
                ports, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        except Exception as e:
            _log.warning("Orphan server scan failed: %s", e)
            return 0
        for port, pid in orphans:
            _log.warning("VRAM gate: stopping orphaned model server on port %d "
                         "(pid %d, no live Artifex process owns it)", port, pid)
            if status_callback:
                status_callback(f"Stopping a leftover model server on port {port}...")
            stop_port_tree(port)
        return len(orphans)

    def unload(self, status_callback=None):
        if self._external_cmd:
            self._kill_external_tree()
        else:
            self._kill_process()
        self._loaded = False
        self._health_ok_at = float("-inf")
        from core.services import orpheus_tts
        orpheus_tts.gpu_released(self.model_name)
        if status_callback:
            status_callback("llama-server stopped.")

    def is_loaded(self) -> bool:
        if not self._loaded:
            return False
        if self._process is not None:
            return self._process.poll() is None
        # A server we did not spawn can only be asked.  A positive answer is
        # trusted briefly so one request's worth of is_loaded() calls costs
        # one round trip; a negative one is never cached.
        now = time.monotonic()
        if now - getattr(self, "_health_ok_at", float("-inf")) < HEALTH_CACHE_S:
            return True
        healthy = self._is_server_healthy()
        if healthy:
            self._health_ok_at = now
        return healthy

    def get_context_size(self) -> int:
        return self._num_ctx or self._configured_num_ctx or 0

    def needs_reload(self) -> bool:
        """Always False — model switching kills/restarts the server process."""
        return False

    def periodic_cleanup(self):
        pass

    # =====================================================================
    # BaseEngine — TOKEN COUNTING
    # =====================================================================

    def count_tokens(self, text: str) -> int:
        if self._loaded:
            try:
                body = json.dumps({"content": text}).encode("utf-8")
                req = urllib.request.Request(
                    f"{self._base_url}/tokenize",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read())
                    tokens = data.get("tokens", [])
                    return len(tokens)
            except Exception:
                pass
        return len(text) // 4

    # =====================================================================
    # BaseEngine — STREAMING GENERATION
    # =====================================================================

    def generate_streaming(self, messages, max_tokens, temperature,
                           on_token=None, on_complete=None,
                           enable_thinking=True,
                           grammar=None, response_format=None,
                           raw_output=False,
                           web_tools=False,
                           reasoning_effort=None,
                           on_telemetry=None,
                           sampling=None,
                           tools=None) -> str:
        """Stream from llama-server's OpenAI-compatible /v1/chat/completions.

        Thinking is handled via <think> tags in the content stream (same as
        Transformers path).  The server-side streaming layer applies ThinkFilter.

        sampling: optional dict of llama-server sampler params (core.sampling
        preset or hand-built).  When None, DEFAULT_SAMPLING is sent so the
        full sampler chain is always explicit — llama-server's compiled-in
        request defaults (min_p=0.05, top_k=40, ...) never apply silently.
        A "temperature" key inside sampling overrides the positional arg
        (presets carry their own temperature; plain callers keep theirs).

        web_tools is accepted-and-ignored — local llama.cpp models don't
        have native tool execution; Artifex's @search/@web_read
        post-processor in api/server.py handles tools for this backend.

        tools: OpenAI tool definitions for a native_tools entry. The calls
        the model makes come back in self._last_gen_stats["tool_calls"] as
        [{id, name, arguments}] for the caller to execute.

        reasoning_effort ("low"/"medium"/"high"/"xhigh") rides along in
        chat_template_kwargs for templates that read it.  It only applies
        when thinking is on — with enable_thinking=False there is no think
        block to budget.  When the caller passes none, the model's default
        applies (_default_reasoning_effort: "medium" unless configured).
        """
        from core.sampling import DEFAULT_SAMPLING, SAMPLING_PAYLOAD_KEYS

        self.load()
        self._last_gen_stats = {}

        req_messages = list(messages)

        samp = dict(DEFAULT_SAMPLING) if sampling is None else dict(sampling)
        samp.update(self._model_sampling)
        payload = {
            "model": self.model_name,
            "messages": req_messages,
            "stream": True,
            "temperature": samp.pop("temperature", temperature),
            "cache_prompt": True,
            # llama-server omits token usage from the stream unless asked.
            "stream_options": {"include_usage": True},
        }
        for key in SAMPLING_PAYLOAD_KEYS:
            if key in samp:
                payload[key] = samp[key]

        # dry_penalty_last_n = -1 is llama.cpp's "scan the whole context"
        # sentinel and is what core.sampling ships as the neutral value.
        # Current llama-server builds validate the field as 0 <= n and reject
        # -1 outright with HTTP 400, which fails EVERY request — including
        # ones that never touch DRY, since the neutral base always sends the
        # key.  Resolve the sentinel to the launch ctx here, at the transport
        # boundary, rather than in core.sampling: the platform contract keeps
        # -1 (the WebGPU engine maps it to dryRangeLastN and honours it), and
        # flattening it to 0 in the shared base would silently disarm DRY's
        # range for the one preset that arms it — "creative" runs
        # dry_multiplier 0.8 and inherits this value.
        if payload.get("dry_penalty_last_n") == -1:
            payload["dry_penalty_last_n"] = self._num_ctx or 0
        if not enable_thinking:
            # Qwen3.x chat templates gate the think block on an
            # `enable_thinking` template variable — not a `/no_think` text
            # directive. Pass it via chat_template_kwargs so the model
            # actually skips the block instead of thinking anyway and
            # leaking raw <think>...</think> into the response.
            if self._reasoning_always:
                payload["chat_template_kwargs"] = {"enable_thinking": False,
                                                   "reasoning_effort": self._effort_off()}
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
                payload["reasoning_format"] = "none"
        elif reasoning_effort or self._default_reasoning_effort():
            # Qwen3.8's template defaults reasoning effort to "xhigh", which
            # can deliberate unboundedly on hard structured tasks (measured:
            # 16K reasoning tokens with no answer emitted).  Callers bound it
            # per request with options.reasoning_effort; everyone else gets
            # the model's default rather than the template's.
            payload["chat_template_kwargs"] = {
                "reasoning_effort": self._accepted_effort(
                    reasoning_effort or self._default_reasoning_effort()),
            }
        if max_tokens and max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if grammar:
            payload["grammar"] = grammar
        if response_format:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools
        # Progress chunks while the prompt is read keep the stream watchdog
        # (STREAM_STALL_S) from mistaking a long prompt for a hang. They have
        # no choices, so the reader below skips them.
        external = bool(self._external_cmd)
        if not external:
            payload["return_progress"] = True
        read_timeout = EXTERNAL_STREAM_TIMEOUT_S if external else STREAM_STALL_S

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        full_text = ""
        in_thinking = False
        tool_calls: dict = {}   # stream index -> {id, name, arguments}
        delivered = False       # has the caller's on_token seen anything yet?

        def emit(text):
            # The ONLY way tokens reach the caller.  Whatever on_token raises
            # (a Stop: the GUI's InterruptedError, the agent's
            # GenerationAborted, the API's abandoned-stream signal) leaves
            # the read loop wrapped, so the transport handler below cannot
            # take it for a dropped connection and re-send the request.
            nonlocal delivered
            if not on_token:
                return
            delivered = True
            try:
                on_token(text)
            except Exception as cb_err:
                raise _TokenCallbackError(cb_err) from cb_err

        max_retries = 2
        for attempt in range(max_retries):
            try:
                # The timeout bounds each read, i.e. the longest silence.
                with urllib.request.urlopen(req, timeout=read_timeout) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # A failure after the stream has started (HTTP 200
                        # already sent) arrives as an SSE chunk with "error"
                        # and no choices, then the stream ends. Skipping it
                        # turned a server crash into an empty reply, and the
                        # agent loop nudged the model for an answer it never
                        # got to write. Raise it like an HTTP error instead.
                        err = chunk.get("error")
                        if err:
                            msg = err.get("message") if isinstance(err, dict) else err
                            raise RuntimeError(f"llama-server error (mid-stream): {msg}")

                        # usage/timings arrive in a final chunk whose choices
                        # array is EMPTY — read them before the choices gate
                        # or they are silently skipped.
                        usage = chunk.get("usage")
                        if usage:
                            self._last_gen_stats["prompt_tokens"] = usage.get("prompt_tokens", 0)
                            self._last_gen_stats["completion_tokens"] = usage.get("completion_tokens", 0)
                        timings = chunk.get("timings")
                        if timings:
                            self._last_gen_stats["prompt_per_second"] = timings.get("prompt_per_second")
                            self._last_gen_stats["predicted_per_second"] = timings.get("predicted_per_second")
                            self._last_gen_stats["prompt_n"] = timings.get("prompt_n")
                            self._last_gen_stats["cache_n"] = timings.get("cache_n")

                        choices = chunk.get("choices", [])
                        if not choices:
                            continue

                        delta = choices[0].get("delta", {})

                        reasoning = delta.get("reasoning_content", "")
                        if reasoning and not enable_thinking and self._reasoning_always:
                            continue  # thinking was off: the caller wants no think block
                        if reasoning:
                            if not in_thinking:
                                in_thinking = True
                                full_text += "<think>"
                                emit("<think>")
                            full_text += reasoning
                            emit(reasoning)
                            continue

                        content = delta.get("content", "")
                        if content:
                            if in_thinking:
                                in_thinking = False
                                full_text += "</think>"
                                emit("</think>")
                            full_text += content
                            emit(content)

                        # Streamed tool calls: the name and id arrive once,
                        # the arguments JSON in fragments, keyed by index.
                        for tc in delta.get("tool_calls") or []:
                            slot = tool_calls.setdefault(
                                tc.get("index", len(tool_calls)),
                                {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]

                        finish = choices[0].get("finish_reason")
                        if finish:
                            self._last_gen_stats["finish_reason"] = finish


                break  # success — exit retry loop

            except _TokenCallbackError as cb:
                # The "with" above has already closed the HTTP response, which
                # is what makes llama-server stop generating.  Hand the
                # caller back exactly what its callback raised.
                raise cb.original from None
            except urllib.error.HTTPError as e:
                error_body = e.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"llama-server error ({e.code}): {error_body}")
            except TimeoutError:
                # The watchdog: nothing (not a token, not prompt progress)
                # for read_timeout seconds. Leaving the "with" closed the
                # connection, which cancels the request on a server that is
                # still alive. Not retried: that would double the wait.
                self._on_stream_stall(read_timeout)
            except (urllib.error.URLError, ConnectionResetError, OSError) as e:
                healthy = self._is_server_healthy()
                # Retry only while the caller has seen nothing: a re-sent
                # request starts the answer over, and tokens already handed
                # to on_token cannot be taken back (the stream would carry
                # the opening twice, with a second "<think>").
                if not delivered and attempt < max_retries - 1 and healthy:
                    _log.warning("Connection lost mid-request, retrying: %s", e)
                    time.sleep(2)
                    full_text = ""
                    in_thinking = False
                    tool_calls = {}
                    continue
                if healthy:
                    raise ConnectionError(f"Lost connection to llama-server: {e}")
                raise ConnectionError(
                    "llama-server is not responding — it may have crashed (OOM). "
                    "Restart with a smaller context or check VRAM usage."
                )

        if in_thinking:
            full_text += "</think>"
        if tool_calls:
            self._last_gen_stats["tool_calls"] = [
                tool_calls[k] for k in sorted(tool_calls)]

        if raw_output:
            clean = strip_think_blocks(full_text)
        else:
            # No STOP_STRINGS pass: llama-server applies the chat template's
            # own stop tokens, so a "\nUser:" in the text is part of the
            # answer (a transcript, a dialogue), not a faked turn - cutting
            # there dropped the tail of answers the user had already seen
            # streamed.
            clean = _clean_response(full_text, stop_strings=False)
        if on_complete:
            on_complete(clean)
        return clean
