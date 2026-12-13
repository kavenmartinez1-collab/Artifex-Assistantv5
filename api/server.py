"""
Artifex Assistant V5 — OpenAI-compatible REST API server.
Exposes chat completions, image generation, embeddings, and model listing.
Supports streaming for both Ollama and Transformers backends with optional
web search tool execution via the Docker web-gateway.

Usage:
    python main_api.py --port 8000
    curl http://localhost:8000/v1/models
    curl http://localhost:8000/v1/chat/completions -d '{"messages":[...]}'
"""

import asyncio
import json
import os
import queue
import re
import threading
import time
import uuid
import urllib.request
import urllib.error
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field

from core.config import (
    MODES, get_active_backend, get_active_model_name, get_model_names,
)
from core.engine_factory import create_engine
from core.inference import strip_think_blocks, ThinkFilter, trim_messages_to_context
from core.model_queue import get_model_queue, ModelBusyError
from core.health import run_health_check, format_health_report
from core.logging_config import get_logger
from api.web_tools import (
    extract_web_tools, execute_web_tools, tool_status_labels,
    gateway_available, MAX_TOOL_ROUNDS,
    new_request_state, collapse_repeated_tool_calls, clear_old_tool_results,
    NATIVE_WEB_TOOLS, NATIVE_WEB_TOOL_SYSTEM_PROMPT, native_calls_to_web_tools,
    TOOL_RESULTS_PREFIX,
)

_log = get_logger(__name__)

# Global engine — initialized on server start, protected by lock
_engine = None
_engine_lock = threading.Lock()
# API keys: hashes in ARTIFEX_API_KEYS_FILE (one per device, see
# core.api_keys), plus the legacy plaintext ARTIFEX_API_KEY if one is set.
# _api_key is True when requests must carry a key.
from core.api_keys import store_from_env as _store_from_env, KeyStoreError
_keystore = _store_from_env()
_api_key = _keystore.configured()
# Rate limiting for failed auth attempts
_auth_failures: dict[str, list[float]] = {}  # ip -> list of timestamps
_AUTH_FAIL_WINDOW = 60.0    # seconds
_AUTH_FAIL_MAX = 10         # max failures per window

if not _api_key:
    _log.warning("No API key set (ARTIFEX_API_KEYS_FILE / ARTIFEX_API_KEY) — "
                 "API authentication is DISABLED")


def _env_flag(name: str) -> bool:
    """True when an env var is set to a truthy value (1/true/yes/on)."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def agent_ctx_tier(current: int | None, configured_cap: int | None) -> int | None:
    """The ctx tier an agent run asks for: the model's configured cap, unless
    a bigger window is already loaded (never relaunch downward)."""
    if configured_cap and (current is None or configured_cap > current):
        return configured_cap
    return current


def _get_engine(ctx_tier: int | None = None, exact_ctx: bool = False):
    """Get or create the active engine.

    Args:
        ctx_tier: For llama_cpp only — sets the launch ctx for the next
            load() so the server starts with a tier sized for the actual
            request rather than the model's max ctx.  Ignored for engines
            that don't expose set_target_tier (Ollama, Transformers).
        exact_ctx: Require the loaded server's ctx to EQUAL ctx_tier
            (explicit user reload) instead of merely meeting it — a
            downsize must relaunch smaller, not re-adopt the bigger
            still-running server.
    """
    global _engine
    with _engine_lock:
        if _engine is None or not _engine.is_loaded():
            # Ensure Ollama models are discovered before engine init
            from core.config import get_active_backend, refresh_ollama_models
            if get_active_backend() == "ollama":
                refresh_ollama_models()
            _engine = create_engine()
            if ctx_tier and hasattr(_engine, "set_target_tier"):
                _engine.set_target_tier(ctx_tier, exact=exact_ctx)
            _engine.load(status_callback=lambda msg: _log.info(msg))
        return _engine


def _check_auth(request):
    """Validate the API key, if keys are configured, against the stored
    hashes (constant-time). Rate-limits failures per address. On success the
    matched key's id is left on request.state.api_key_id."""
    if not _keystore.configured():
        return True  # No auth required

    # Rate limit check
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    fails = _auth_failures.get(client_ip, [])
    # Prune old failures outside the window
    fails = [t for t in fails if now - t < _AUTH_FAIL_WINDOW]
    _auth_failures[client_ip] = fails

    auth_header = request.headers.get("Authorization", "")
    key_header = request.headers.get("X-API-Key", "")
    token = auth_header.replace("Bearer ", "") if auth_header.startswith("Bearer ") else key_header
    # The right key always gets in. The limit only stops further GUESSES:
    # checked first, it locked a phone out for a minute after its stale
    # saved key was corrected, along with anything sharing its address.
    hit = _keystore.match(token) if token else None
    if hit is not None:
        try:
            request.state.api_key_id = hit.get("id", "")
        except AttributeError:
            pass
        return True

    if len(fails) >= _AUTH_FAIL_MAX:
        _log.warning("Rate limited auth from %s (%d failures)", client_ip, len(fails))
        return False
    fails.append(now)
    _auth_failures[client_ip] = fails
    return False
    return True


# ── Request models for Swagger docs ─────────────────────────────────────

class ChatMessage(BaseModel):
    role: str = Field(..., example="user")
    content: Union[str, List[dict]] = Field(
        ..., example="What is the capital of France?"
    )

class ChatCompletionRequest(BaseModel):
    model: Optional[str] = Field(None, description="Model name, or omit for auto-selection")
    messages: List[ChatMessage]
    max_tokens: Optional[int] = Field(None, ge=1)
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0)
    stream: Optional[bool] = False
    options: Optional[dict] = None
    web_tools: Optional[bool] = False
    grammar: Optional[str] = Field(None, description="GBNF grammar string for constrained generation (llama.cpp only)")
    response_format: Optional[dict] = Field(None, description="Response format constraint, e.g. {\"type\": \"json_object\"} or {\"type\": \"json_schema\", \"json_schema\": {...}}")
    backend: Optional[Literal["ollama", "transformers", "llama_cpp", "claude_cli"]] = Field(
        None,
        description=(
            "Backend override for this single request. When set, the model "
            "queue switches to this backend (unloading the previous one) "
            "before serving. When omitted, the backend is inferred from "
            "`model` if possible, else falls back to the server-wide active "
            "backend. This enables per-stage model switching within one "
            "task without restarting the server."
        ),
    )

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(..., example="A sunset over mountains")
    negative_prompt: Optional[str] = ""
    width: Optional[int] = Field(512, ge=64, le=2048)
    height: Optional[int] = Field(512, ge=64, le=2048)
    steps: Optional[int] = Field(30, ge=1, le=100)

class ImageEditRequest(BaseModel):
    file_id: str = Field(..., example="a1b2c3d4e5f6")
    prompt: str = Field(..., example="Make the sky more dramatic")
    mode: Optional[str] = Field("img2img", example="img2img")
    strength: Optional[float] = Field(0.75, ge=0.0, le=1.0)
    num_steps: Optional[int] = Field(30, ge=1, le=100)

class VisionAnalyzeRequest(BaseModel):
    file_id: Optional[str] = None
    image_base64: Optional[str] = None
    prompt: str = Field("Describe this image in detail.", example="What is in this image?")
    max_tokens: Optional[int] = Field(512, ge=1, le=4096)
    # Optional model override. For Transformers backend this is a directory
    # name in models/ or an HF repo id; for Ollama it's a tag like
    # "qwen3-vl:8b-instruct". When omitted, the active model is used.
    model: Optional[str] = None
    # Per-request backend override. `llama_cpp` is rejected here because
    # llama.cpp has no vision pipeline in this codebase — vision goes
    # through Ollama (image VLMs) or transformers (full VL family + video).
    backend: Optional[Literal["ollama", "transformers"]] = Field(
        None,
        description=(
            "Backend override. Omit to infer from `model` or fall back to "
            "the active backend. llama_cpp is not supported on this endpoint."
        ),
    )

class AudioSpeechRequest(BaseModel):
    text: str = Field(..., example="Hello, how are you?")
    model: Optional[str] = None

class AudioTranscriptionRequest(BaseModel):
    file_id: str = Field(..., example="a1b2c3d4e5f6")

class MusicGenerationRequest(BaseModel):
    prompt: str = Field(..., example="An upbeat jazz piano melody")
    duration_seconds: Optional[float] = Field(10.0, ge=1.0, le=30.0)

class VideoGenerationRequest(BaseModel):
    prompt: str = Field(..., example="A cat playing with a ball")
    num_frames: Optional[int] = Field(16, ge=4, le=32)
    fps: Optional[int] = Field(8, ge=1, le=30)

class Shape3DGenerationRequest(BaseModel):
    prompt: str = Field(..., example="A small red chair")
    num_steps: Optional[int] = Field(64, ge=16, le=128)

class VoiceAssistantRequest(BaseModel):
    text: str = Field(..., example="What's the weather like?")
    max_tokens: Optional[int] = Field(512, ge=1, le=4096)
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0)
    play_audio: Optional[bool] = Field(False)

class EmbeddingRequest(BaseModel):
    input: List[str] = Field(..., example=["Hello world"])

class TokenizeRequest(BaseModel):
    text: Optional[str] = Field(None, description="Raw text to tokenize")
    messages: Optional[List[ChatMessage]] = Field(None, description="Messages to tokenize (rendered via chat template)")


# ── SSE helpers ──────────────────────────────────────────────────────────

_SENTINEL = object()  # Marks end of generation in queue


class _StreamAbandoned(Exception):
    """The consumer of a generation stream is gone (client disconnected, or
    the chat job was stopped). Raised inside the producer thread's put()."""


class _StreamQueue(queue.Queue):
    """Bounded hand-off from a generation thread to the SSE generator.

    A plain bounded Queue deadlocks once nobody reads it: the generation
    thread blocks in put() forever, stops reading the model server's reply,
    and the server's single slot stays busy until the old answer hits its
    token cap, so "Stop, then send again" waited behind the abandoned
    answer. abandon() makes every later put() raise instead; the exception
    unwinds through the engine's on_token, which closes its HTTP response
    and frees the slot.
    """

    def __init__(self):
        super().__init__(maxsize=256)
        self._abandoned = threading.Event()

    def put(self, item, block=True, timeout=None):
        while True:
            if self._abandoned.is_set():
                raise _StreamAbandoned()
            try:
                return super().put(item, timeout=0.25)
            except queue.Full:
                continue

    def finish(self):
        """Producer's last word. Never raises."""
        try:
            self.put(_SENTINEL)
        except _StreamAbandoned:
            pass

    def abandon(self):
        self._abandoned.set()
        try:                      # wake a reader still blocked in get()
            queue.Queue.put(self, _SENTINEL, block=False)
        except queue.Full:
            pass


def _make_sse_chunk(chat_id: str, model: str, delta: dict,
                    finish_reason=None, extra: dict | None = None) -> str:
    """Build an SSE-formatted OpenAI chunk with optional extended fields."""
    event = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    if extra:
        event.update(extra)
    return f"data: {json.dumps(event)}\n\n"


# ── Ollama proxy helpers ───────────────────────────────────────────────

from core.engine_ollama import OLLAMA_BASE_URL as _OLLAMA_BASE
OLLAMA_CHAT_URL = f"{_OLLAMA_BASE}/api/chat"
_ollama_no_think: set = set()


def _convert_messages_for_ollama(messages):
    """Convert OpenAI-format messages to Ollama /api/chat format.

    Handles both plain text (content is str) and multimodal
    (content is list of {type: text/image_url} dicts).
    """
    ollama_msgs = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if isinstance(content, str):
            ollama_msgs.append({"role": role, "content": content})
        elif isinstance(content, list):
            text_parts = []
            images = []
            for item in content:
                if item.get("type") == "text":
                    text_parts.append(item["text"])
                elif item.get("type") == "image_url":
                    url = item.get("image_url", {}).get("url", "")
                    if url.startswith("data:"):
                        # Extract raw base64 from data URL
                        b64 = url.split(",", 1)[1] if "," in url else ""
                        if b64:
                            images.append(b64)
            entry = {"role": role, "content": "\n".join(text_parts)}
            if images:
                entry["images"] = images
            ollama_msgs.append(entry)
        else:
            ollama_msgs.append({"role": role, "content": str(content)})

    return ollama_msgs


def _messages_have_images(messages):
    """Check if any message contains image content.

    Every item is isinstance-checked: a content list carrying a bare string
    or None (relays and hand-rolled clients both do it) used to raise
    AttributeError here, which surfaced as an opaque 500 — or, from the chat
    job path, as "engine prepare failed: 'str' object has no attribute 'get'".
    _flatten_image_content and _describe_content_shape already guard this way.
    """
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                # "image" is the Anthropic-style part name; "input_image" is
                # the OpenAI Responses form. Accept both — a missed shape
                # means the request silently routes to a text-only model.
                if item.get("type") in ("image_url", "image", "input_image"):
                    return True
    return False


def _describe_content_shape(messages) -> str:
    """Compact per-message content shape for logging.

    Format: `role(part:size,part:size) ...` — e.g.
        system(text:500) user(text:17000,image_url:application/pdf:2048KB)

    Purpose: when requests fail or return wrong output, the log shows what
    shape the client actually sent — in particular whether attachments came
    through as image_url data URLs and what mime type (image/png vs
    application/pdf vs etc.), since PDF sent as image_url is a common
    silently-dropped case with text-only models.
    """
    out = []
    for msg in messages:
        role = msg.get("role", "?")
        content = msg.get("content")
        # Ollama post-conversion: content is a string plus optional `images`
        # (list of base64 strings). OpenAI multimodal: content is a list of
        # {type, text/image_url} dicts. Handle both so callers can use the
        # same helper regardless of where they sit in the pipeline.
        if isinstance(content, str):
            parts = [f"text:{len(content)}"]
            images = msg.get("images")
            if isinstance(images, list) and images:
                total_kb = sum(
                    len(img) * 3 // 4 // 1024
                    for img in images if isinstance(img, str)
                )
                parts.append(f"images[{len(images)}]:~{total_kb}KB")
            out.append(f"{role}({','.join(parts)})")
            continue
        if not isinstance(content, list):
            out.append(f"{role}(other:{type(content).__name__})")
            continue
        parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            t = item.get("type", "?")
            if t == "text":
                parts.append(f"text:{len(item.get('text', ''))}")
            elif t == "image_url":
                url = item.get("image_url", {}).get("url", "")
                if url.startswith("data:"):
                    header_end = url.find(",")
                    header = url[5:header_end] if header_end > 0 else url[5:]
                    mime = header.split(";", 1)[0] or "unknown"
                    b64_len = len(url) - header_end - 1 if header_end > 0 else 0
                    size_kb = b64_len * 3 // 4 // 1024
                    parts.append(f"image_url:{mime}:{size_kb}KB")
                else:
                    parts.append("image_url:url")
            else:
                parts.append(t)
        out.append(f"{role}({','.join(parts) if parts else 'empty'})")
    return " ".join(out)


# ── Model resolution ────────────────────────────────────────────────────
#
# Clients shouldn't need to know which models are installed on this server.
# When a request arrives with no model, an empty/sentinel model name, or a
# request type that needs a specific kind of model (e.g. multimodal input
# requires a vision-capable model), the server resolves a sensible default
# from what's actually available on the active backend.
#
# Sentinels: any of these as the request's `model` field means "you pick".
_AUTO_MODEL_SENTINELS = {"", "default", "auto", "none"}

# Vision-capable model name patterns. Order = priority (first match wins).
# Patterns are case-insensitive and matched against either Ollama tag names
# or Transformers directory names.
_VISION_MODEL_PATTERNS = [
    re.compile(r"qwen3.*vl", re.I),       # Qwen3-VL — best for GUI/OCR
    re.compile(r"qwen2\.?5.*vl", re.I),   # Qwen2.5-VL
    re.compile(r"qwen2.*vl", re.I),       # Qwen2-VL
    re.compile(r"llava", re.I),
    re.compile(r"minicpm.*v", re.I),
    re.compile(r"intern.*vl", re.I),
    re.compile(r"gemma.*vision", re.I),
    re.compile(r"pixtral", re.I),
]


def _is_auto_sentinel(name) -> bool:
    """True if `name` is empty/None or one of the auto-resolve keywords."""
    if name is None:
        return True
    return str(name).strip().lower() in _AUTO_MODEL_SENTINELS


def _infer_backend_from_model(name) -> str | None:
    """Look up which backend hosts a given model name.

    Returns the backend id ("ollama", "llama_cpp", "claude_cli",
    "transformers") if the name matches an installed/configured model,
    else None. Sentinel names return None — let the caller fall back to
    the active backend.

    Everything already in memory is checked first (the known Ollama tags,
    the llama.cpp/claude_cli configs, the transformers MODELS map); if a
    name appears under several backends the first hit wins (Ollama →
    llama.cpp → claude_cli → transformers). Only a name found nowhere
    asks Ollama for a fresh tag list, in case it was just pulled: that is
    a network round trip (and seconds of retries when Ollama is down),
    which every request naming a llama.cpp model used to pay first.
    Callers wanting a specific backend should set request.backend.
    """
    if _is_auto_sentinel(name):
        return None

    from core.config import (
        MODELS, OLLAMA_MODELS, get_llama_cpp_models, get_claude_cli_models,
        refresh_ollama_models,
    )

    if name in OLLAMA_MODELS:
        return "ollama"

    if name in get_llama_cpp_models():
        return "llama_cpp"

    if name in get_claude_cli_models():
        return "claude_cli"

    if name in MODELS:
        return "transformers"

    # Unknown everywhere: it may have just been pulled into Ollama.
    refresh_ollama_models()
    if name in OLLAMA_MODELS:
        return "ollama"

    return None


_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")


def _validate_reasoning_effort(value):
    """Normalize options.reasoning_effort, dropping anything unrecognized.

    Some thinking-mode chat templates (Qwen3.8's, for one) default the
    reasoning budget to "xhigh", which can deliberate unboundedly on hard
    structured tasks — measured at 16K reasoning tokens with no answer
    ever emitted.  Callers bound it per request with this option.

    An unknown value is ignored with a warning rather than raising 400: a
    typo in an optional knob shouldn't fail the whole generation.
    """
    if value is None or value in _REASONING_EFFORTS:
        return value
    _log.warning("Ignoring invalid reasoning_effort %r", value)
    return None


def _pick_vision_model(backend: str) -> str | None:
    """Find a vision-capable model installed on `backend`.

    Looks at the backend's own model registry — never returns a name from
    a different backend's registry, since the caller routes the request
    via `backend` and an unknown name would silently fall through
    set_active_model and stay on the previously-loaded model.

    Per backend:
      - ollama: OLLAMA_MODELS, name-pattern match. Refreshes the tag list
        first so a freshly-pulled model is visible without restart.
      - llama_cpp: llama_cpp_config.json models. Prefers entries with
        '--mmproj' in extra_flags (the explicit signal a llama-server
        launch can do vision), then falls back to name patterns.
      - transformers: MODELS dict, name-pattern match.

    Returns None if no matching model is installed on `backend`.
    """
    from core.config import (
        MODELS, OLLAMA_MODELS, refresh_ollama_models, get_llama_cpp_models,
    )

    if backend == "ollama":
        refresh_ollama_models()
        names = list(OLLAMA_MODELS.keys())
    elif backend == "llama_cpp":
        lcpp = get_llama_cpp_models()
        # --mmproj is the explicit "this launch can do vision" signal in
        # llama_cpp_config.json. Pick from that set first; only fall back
        # to name patterns if no entry advertises mmproj.
        mmproj_names = [
            n for n, cfg in lcpp.items()
            if "--mmproj" in (cfg.get("extra_flags") or [])
        ]
        if mmproj_names:
            instruct = sorted(n for n in mmproj_names if "instruct" in n.lower())
            return instruct[0] if instruct else sorted(mmproj_names)[0]
        names = list(lcpp.keys())
    else:
        names = list(MODELS.keys())

    for pattern in _VISION_MODEL_PATTERNS:
        matches = [n for n in names if pattern.search(n)]
        if not matches:
            continue
        # Prefer -instruct variants (faster, no thinking-token tax)
        instruct = sorted(n for n in matches if "instruct" in n.lower())
        if instruct:
            return instruct[0]
        return sorted(matches)[0]

    return None


def _resolve_model_for_request(requested, has_images: bool, backend: str) -> str:
    """Pick a real installed model for this request.

    Behaviour:
      • Sentinel names ("", "default", "auto", None) → server picks:
          - multimodal request → a vision-capable model from `backend`,
            falling back to the active model if none matches
          - text-only request → the active model
      • Real installed name → returned unchanged, except an image-bearing
        request naming a text-only llama.cpp launch (no --mmproj) is
        rerouted to the vision-capable entry (400 if none is configured)
      • Unknown explicit name → 400 with the list of available models,
        so typos surface immediately instead of being forwarded to the
        backend (where they become opaque 404s)

    Raises HTTPException on unresolvable cases.
    """
    # FastAPI is imported lazily inside create_app(), so HTTPException is
    # not available at module scope. Import it locally to keep this helper
    # callable from anywhere in the module.
    from fastapi import HTTPException
    from core.config import MODELS, OLLAMA_MODELS, get_active_model_name, refresh_ollama_models

    if _is_auto_sentinel(requested):
        if has_images:
            picked = _pick_vision_model(backend)
            if picked:
                _log.info("Auto-resolved vision model: %s (%s)", picked, backend)
                return picked
            # Fall through to active model — better than 503 if the user
            # has manually loaded a multimodal model that doesn't match
            # any of our name patterns.
            _log.warning(
                "No vision-capable model auto-detected on %s backend; "
                "using active model. Install one with e.g. "
                "`ollama pull qwen3-vl:8b-instruct`.",
                backend,
            )
        active = get_active_model_name()
        if not active:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"No model loaded on the {backend} backend. "
                    f"Install one and retry."
                ),
            )
        return active

    # Explicit name — validate it actually exists on this backend
    if backend == "ollama":
        if requested in OLLAMA_MODELS:
            return requested
        # Refresh once in case it was just pulled
        refresh_ollama_models()
        if requested in OLLAMA_MODELS:
            return requested
        # Model not found — fall back to smallest available model
        if not OLLAMA_MODELS:
            from core.model_discovery import get_model_names_for_backend
            available = get_model_names_for_backend("ollama")
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model '{requested}' not found and no Ollama models available. "
                    f"Install one with: ollama pull <model>"
                ),
            )
        # For text requests, skip VLM models (they're optimized for vision)
        candidates = list(OLLAMA_MODELS.items())
        if not has_images:
            text_only = [(n, i) for n, i in candidates if "vl" not in n.lower() and "vision" not in n.lower()]
            if text_only:
                candidates = text_only
        smallest = min(candidates, key=lambda x: x[1].get("size", float("inf")))
        _log.warning("Model '%s' not found, falling back to %s (smallest)", requested, smallest[0])
        return smallest[0]

    if backend == "llama_cpp":
        from core.config import get_llama_cpp_models
        lcpp_models = get_llama_cpp_models()
        if requested in lcpp_models:
            # An explicitly named text-only launch (no --mmproj) can't take
            # image input — llama-server 500s on it. Reroute to the vision
            # sibling instead of forwarding a doomed request.
            flags = lcpp_models[requested].get("extra_flags") or []
            if has_images and "--mmproj" not in flags:
                picked = _pick_vision_model("llama_cpp")
                picked_flags = (
                    (lcpp_models.get(picked) or {}).get("extra_flags") or []
                )
                if picked and picked != requested and "--mmproj" in picked_flags:
                    _log.info(
                        "Rerouting image request: '%s' has no --mmproj; "
                        "using '%s' instead", requested, picked,
                    )
                    return picked
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Model '{requested}' is text-only (launched without "
                        f"--mmproj) and this request contains image input. "
                        f"No vision-capable entry (--mmproj in extra_flags) "
                        f"found in llama_cpp_config.json to reroute to."
                    ),
                )
            return requested
        available = sorted(lcpp_models.keys())
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{requested}' not in llama.cpp config. "
                f"Available: {', '.join(available) if available else '(none — add models to llama_cpp_config.json)'}."
            ),
        )

    if backend == "claude_cli":
        from core.config import get_claude_cli_models
        ccli_models = get_claude_cli_models()
        if requested in ccli_models:
            return requested
        available = sorted(ccli_models.keys())
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{requested}' not in claude_cli_config.json. "
                f"Available: {', '.join(available) if available else '(none — add models to claude_cli_config.json)'}."
            ),
        )

    # Transformers
    if requested in MODELS:
        return requested
    available = sorted(MODELS.keys())
    raise HTTPException(
        status_code=400,
        detail=(
            f"Model '{requested}' not in Transformers registry. "
            f"Available: {', '.join(available) if available else '(none in models/)'}."
        ),
    )


def _ollama_window(model, model_config) -> int:
    """The most num_ctx can grow to for this Ollama model (the per-request
    value is auto-sized to the prompt, so it says little about the room
    left), for x_usage.context_window. Same number OllamaEngine reports."""
    from core.ollama_ctx import compute_safe_ctx
    try:
        return int(compute_safe_ctx(model, 1 << 30, model_config))
    except Exception:
        return 0


def _proxy_ollama_chat(ollama_messages, model, temperature, max_tokens, options, timeout):
    """Forward a request to Ollama's /api/chat and return an OpenAI-format response."""
    from core.config import get_ollama_model_config
    from core.ollama_ctx import compute_safe_ctx, estimate_prompt_tokens, should_disable_mmap

    model_config = get_ollama_model_config(model)
    ollama_options = {}

    # Auto-size num_ctx from prompt + VRAM budget. Per-model config can pin
    # num_ctx outright or set a max_ctx ceiling (see core/ollama_ctx.py).
    est_tokens = estimate_prompt_tokens(ollama_messages)
    safe_ctx = compute_safe_ctx(model, est_tokens, model_config)
    ollama_options["num_ctx"] = safe_ctx

    if options:
        ollama_options.update(options)
        if "num_ctx" in options and int(options["num_ctx"]) > safe_ctx:
            _log.warning(
                "Client requested num_ctx=%s for %s, capping to VRAM-safe %d",
                options["num_ctx"], model, safe_ctx,
            )
            ollama_options["num_ctx"] = safe_ctx
    if temperature is not None:
        ollama_options["temperature"] = temperature
    ollama_options["num_predict"] = max_tokens if max_tokens and max_tokens > 0 else -1

    if should_disable_mmap(model, model_config):
        ollama_options["use_mmap"] = False

    # Scale socket timeout with num_ctx. A 300s text default works for 8B
    # models on small prompts, but 27B 2-bit doing 17K-token prompt + 5K-gen
    # legitimately runs 6-7 min. num_ctx is a reasonable proxy for worst-case
    # work, and caps at 1800s (30 min) to still catch genuine hangs.
    timeout = max(timeout, min(1800, ollama_options["num_ctx"] // 30))

    payload = {
        "model": model,
        "messages": ollama_messages,
        "stream": False,
        "options": ollama_options,
    }

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama error ({e.code}): {error_body}")
    except urllib.error.URLError as e:
        raise ConnectionError(f"Cannot reach Ollama at {OLLAMA_CHAT_URL}: {e}")

    content = data.get("message", {}).get("content", "")
    # NOTE: no strip_think_blocks here. Ollama already separates
    # message.thinking from message.content at the protocol level when
    # thinking mode is active, so `content` is already the visible
    # response with thinking excluded. Running strip_think_blocks on top
    # of that was a legacy safety net from before Ollama had native
    # thinking support — and the greedy regex (^.*?</think>) is actively
    # dangerous: if any model hallucinates a stray </think> tag inside
    # its content (or if the resolver picks a thinking-variant model),
    # the regex silently wipes everything before the tag, truncating
    # real output like JSON analysis from vision models.

    prompt_tokens = data.get("prompt_eval_count", 0)
    completion_tokens = data.get("eval_count", 0)

    # Ollama's done_reason is "stop" (EOS), "length" (hit num_predict),
    # "load" (just loaded the model), etc. Map to OpenAI finish_reason:
    # only "length" and "stop" are meaningful to OpenAI clients — pass
    # "length" through verbatim, treat everything else as a natural stop.
    done_reason = data.get("done_reason", "stop")
    finish_reason = "length" if done_reason == "length" else "stop"

    preview = content[:160].replace("\n", "\\n").replace("\r", "")
    _log.info(
        "Ollama proxy complete: model=%s num_ctx=%d prompt=%d completion=%d content=%d finish=%s preview=%r",
        model, ollama_options.get("num_ctx", 0),
        prompt_tokens, completion_tokens, len(content), finish_reason, preview,
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "context_window": _ollama_window(model, model_config),
        },
        "x_backend": "ollama",
    }


def _put_error(out_queue, e):
    try:
        out_queue.put(("error", str(e)))
    except _StreamAbandoned:
        pass


def _finish_queue(out_queue):
    """End-of-stream marker; works for a plain Queue too (tests pass one)."""
    finish = getattr(out_queue, "finish", None)
    if finish:
        finish()
    else:
        out_queue.put(_SENTINEL)


# ── Ollama streaming ────────────────────────────────────────────────────

def _stream_ollama_raw(ollama_messages, model, temperature, max_tokens,
                       options, timeout, out_queue: queue.Queue):
    """Stream from Ollama into a queue. Runs in a background thread.

    Pushes (type, data) tuples:
        ("thinking", text)  — thinking token
        ("content", text)   — response token
        ("usage", dict)     — final usage stats
        _SENTINEL           — marks end of stream
    """
    from core.config import get_ollama_model_config
    from core.ollama_ctx import compute_safe_ctx, estimate_prompt_tokens, should_disable_mmap

    model_config = get_ollama_model_config(model)
    ollama_options = {}

    # Auto-size num_ctx from prompt + VRAM budget.
    est_tokens = estimate_prompt_tokens(ollama_messages)
    safe_ctx = compute_safe_ctx(model, est_tokens, model_config)
    ollama_options["num_ctx"] = safe_ctx

    if options:
        ollama_options.update(options)
        if "num_ctx" in options and int(options["num_ctx"]) > safe_ctx:
            _log.warning(
                "Client requested num_ctx=%s for %s, capping to VRAM-safe %d",
                options["num_ctx"], model, safe_ctx,
            )
            ollama_options["num_ctx"] = safe_ctx
    if temperature is not None:
        ollama_options["temperature"] = temperature
    ollama_options["num_predict"] = max_tokens if max_tokens and max_tokens > 0 else -1

    if should_disable_mmap(model, model_config):
        ollama_options["use_mmap"] = False

    # See _proxy_ollama_chat for rationale — same num_ctx-scaled timeout.
    timeout = max(timeout, min(1800, ollama_options["num_ctx"] // 30))

    _log.info(
        "Ollama stream start: model=%s num_ctx=%d est_prompt_tokens=%d shape=[%s]",
        model, ollama_options["num_ctx"], est_tokens,
        _describe_content_shape(ollama_messages),
    )

    payload = {
        "model": model,
        "messages": ollama_messages,
        "stream": True,
        "options": ollama_options,
    }
    if model not in _ollama_no_think:
        payload["think"] = True

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_CHAT_URL, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 400 and b"does not support thinking" in (e.read()):
            _ollama_no_think.add(model)
            _log.info("Model %s: think not supported, disabled for future requests", model)
            payload.pop("think", None)
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                OLLAMA_CHAT_URL, data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
            except Exception as e2:
                _put_error(out_queue, e2)
                _finish_queue(out_queue)
                return
        else:
            _put_error(out_queue, e)
            _finish_queue(out_queue)
            return
    except Exception as e:
        _put_error(out_queue, e)
        _finish_queue(out_queue)
        return

    tf = ThinkFilter(
        on_response=lambda t: out_queue.put(("content", t)),
        on_thinking=lambda t: out_queue.put(("thinking", t)),
        starts_in_think=False,
    )

    try:
        for line in resp:
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg = chunk.get("message", {})

            thinking = msg.get("thinking", "")
            if thinking:
                out_queue.put(("thinking", thinking))

            content = msg.get("content", "")
            if content:
                if thinking:
                    out_queue.put(("content", content))
                else:
                    tf.feed(content)

            if chunk.get("done", False):
                # Pass Ollama's done_reason through so the caller can render
                # an honest finish_reason. "length" = hit num_predict cap,
                # anything else collapses to a natural "stop".
                out_queue.put(("usage", {
                    "prompt_tokens": chunk.get("prompt_eval_count", 0),
                    "completion_tokens": chunk.get("eval_count", 0),
                    "done_reason": chunk.get("done_reason", "stop"),
                    # The most this model's window can grow to, for the
                    # clients' context bars (x_usage.context_window).
                    "context_window": _ollama_window(model, model_config),
                }))
                break
    except _StreamAbandoned:
        _log.info("Ollama stream abandoned by its reader; closing the response")
    except Exception as e:
        _put_error(out_queue, e)
    finally:
        try:
            tf.flush()
        except _StreamAbandoned:
            pass
        resp.close()
        _finish_queue(out_queue)


# ── Transformers streaming ──────────────────────────────────────────────

def _stream_transformers_raw(engine, messages, max_tokens, temperature,
                             out_queue: queue.Queue,
                             grammar=None, response_format=None,
                             enable_thinking=True,
                             web_tools=False,
                             reasoning_effort=None,
                             native_tools=None):
    """Stream from Transformers/llama.cpp/claude_cli engine into a queue.
    Runs in a background thread.

    Uses ThinkFilter to separate thinking from response content.
    Pushes same tuple format as _stream_ollama_raw.

    web_tools forwards to engines that have native tool support
    (claude_cli → --allowedTools).  Engines without it accept and
    ignore the flag.

    reasoning_effort bounds thinking depth on templates that expose it;
    only the llama_cpp engine acts on it, the rest accept and ignore.

    native_tools: OpenAI tool definitions, sent only for a llama_cpp entry
    marked native_tools (other engines do not take the kwarg). Its calls are
    queued as ("tool_calls", [...]) before the usage event.
    """
    tf = ThinkFilter(
        on_response=lambda t: out_queue.put(("content", t)),
        on_thinking=lambda t: out_queue.put(("thinking", t)),
        starts_in_think=getattr(engine, "stream_starts_in_think", True),
    )

    full_text = ""
    def on_token(text):
        nonlocal full_text
        full_text += text
        tf.feed(text)

    try:
        extra = {"tools": native_tools} if native_tools else {}
        engine.generate_streaming(
            messages, max_tokens=max_tokens if max_tokens and max_tokens > 0 else -1,
            temperature=temperature, on_token=on_token,
            grammar=grammar, response_format=response_format,
            raw_output=True,
            enable_thinking=enable_thinking,
            web_tools=web_tools,
            reasoning_effort=reasoning_effort,
            **extra,
        )
        tf.flush()

        # Use real token counts from engine._last_gen_stats (populated by
        # TransformersEngine.generate_streaming) instead of char//4 heuristic.
        stats = getattr(engine, "_last_gen_stats", None) or {}
        if native_tools and stats.get("tool_calls"):
            out_queue.put(("tool_calls", stats["tool_calls"]))
        out_queue.put(("usage", {
            "prompt_tokens": stats.get("prompt_tokens", 0),
            "completion_tokens": stats.get("completion_tokens", 0),
            "finish_reason": stats.get("finish_reason", "stop"),
        }))
    except _StreamAbandoned:
        _log.info("Generation stream abandoned by its reader; stopped reading the model")
    except Exception as e:
        _put_error(out_queue, e)
    finally:
        _finish_queue(out_queue)


_WEB_TOOL_SYSTEM_PROMPT = (
    "You have access to web search tools. When answering questions that "
    "would benefit from current or external information, use them:\n"
    "- @search(\"query\") — web search. Returns numbered results.\n"
    "- @web_read(N) — read full page for search result N.\n"
    "- @web_read(\"url\") — read a specific URL.\n"
    "Write tool calls on their own line. After using @search(), review "
    "the results and use @web_read(N) to get details from the most "
    "relevant pages. Then answer the question using what you found."
)


def _inject_tool_prompt(messages: list, tool_prompt: str):
    """Append tool instructions to the conversation's system prompt.

    If the first message is a system message, appends to it (copied, not
    mutated — the caller's list may be shared). Otherwise inserts a new
    system message at the front.
    """
    if messages and messages[0].get("role") == "system":
        messages[0] = dict(messages[0])
        messages[0]["content"] = messages[0]["content"] + "\n\n" + tool_prompt
    else:
        messages.insert(0, {"role": "system", "content": tool_prompt})


_VISION_SYSTEM_PROMPT = (
    "VISION: You are a multimodal model and you CAN see images. Images the "
    "user attaches to their messages are decoded and given to you directly "
    "as visual input — look at them and describe, read, or analyze what they "
    "actually show (text, objects, people, charts, screenshots, code). Never "
    "claim you cannot see or view images, and never ask the user to describe "
    "or transcribe an image you already have. Any \"no file access\" rule "
    "above means files on the user's PC, not images attached here. A plain "
    "\"[image]\" text marker is an older attachment that is no longer "
    "available to you; if asked about one, say so and ask for it again."
)


def _inject_vision_prompt(messages: list) -> list:
    """Tell the model it can see, when the request actually carries images.

    Without this the phone's CAPABILITIES block ("Conversation only", "NO
    access to the user's files") led the vision model to answer "I can't see
    images" about a photo it had been handed. Server-side so every client
    gets it. Returns a new list; a system message whose content is not a str
    is left alone rather than guessed at.
    """
    if not _messages_have_images(messages):
        return messages
    messages = list(messages)
    first = messages[0] if messages else None
    if not isinstance(first, dict) or (
            first.get("role") == "system"
            and not isinstance(first.get("content"), str)):
        return messages
    _inject_tool_prompt(messages, _VISION_SYSTEM_PROMPT)
    return messages


def _inject_web_tool_prompt(messages: list):
    """Back-compat shim for the web-only tool prompt."""
    _inject_tool_prompt(messages, _WEB_TOOL_SYSTEM_PROMPT)


def _get_context_budget(backend: str, max_tokens: int = 0) -> int:
    """Return input token budget for the current engine, or 0 if unknown.

    With max_tokens given, the budget reserves room to actually generate
    (ctx - completion - margin); the bare form keeps the legacy 85% cap.
    """
    if backend == "ollama":
        return 0
    try:
        engine = _get_engine()
        ctx = engine.get_context_size()
        if ctx > 0:
            if max_tokens:
                from core.inference import context_input_budget
                return context_input_budget(ctx, max_tokens)
            return int(ctx * 0.85)
    except Exception as e:
        _log.debug("Could not query engine context size: %s", e)
    return 0


def _usage_context_window(backend: str, usage: dict | None = None,
                          engine=None) -> int:
    """The window a finished request ran against, for x_usage.context_window
    (the clients' context bars). Ollama: the most num_ctx can grow to for
    the model (_ollama_window, carried on the usage event). Local
    engines: the configured cap, which is what /v1/models reports as
    x_context_length and what the phone budgets against (the loaded tier
    grows into it), else the loaded size. 0 = unknown; never raises."""
    if backend == "ollama":
        try:
            return int((usage or {}).get("context_window") or 0)
        except (TypeError, ValueError):
            return 0
    try:
        eng = engine if engine is not None else _get_engine()
        cap = getattr(eng, "_configured_num_ctx", None)
        if isinstance(cap, (int, float)) and cap > 0:
            return int(cap)
        return int(eng.get_context_size() or 0)
    except Exception as e:
        _log.debug("context_window for usage unavailable: %s", e)
        return 0


def _clamp_max_tokens(messages, max_tokens: int, backend: str,
                      chat_id: str = "-") -> int:
    """Cap the completion budget to what the LOADED context can give back.

    The vision entry launches at 16384 ctx (a ~16128-token slot) and every
    1024px image costs ~1030 tokens, so four photos plus a 12288-token
    completion request overruns the window.  llama-server truncates rather
    than erroring, which silently loses the tail of the answer — and the
    pre-flight trimmer can't help because it skips list-shaped content.

    Returns max_tokens unchanged when it already fits, or when the engine's
    context size can't be determined (better to let the backend decide than
    to clamp on a guess).
    """
    if backend == "ollama" or not max_tokens:
        return max_tokens
    try:
        ctx = _get_engine().get_context_size() or 0
    except Exception as e:
        _log.debug("[%s] max_tokens clamp skipped: %s", chat_id, e)
        return max_tokens
    if ctx <= 0:
        return max_tokens

    from core.inference import _count_tokens
    prompt_tok = _count_tokens(messages)
    margin = max(512, ctx // 32)
    room = ctx - prompt_tok - margin
    if room >= max_tokens:
        return max_tokens

    # Never return a budget so small the answer is pointless; if even the
    # floor doesn't fit, the prompt itself is the problem and the engine's
    # own truncation is the honest outcome.
    safe = max(room, 256)
    _log.warning(
        "[%s] max_tokens %d -> %d: prompt ~%d tok + margin %d would overrun "
        "ctx %d (image parts billed at ~1030 tok each)",
        chat_id, max_tokens, safe, prompt_tok, margin, ctx,
    )
    return safe


# ── Unified streaming with optional tool execution ──────────────────────

async def _stream_with_tools(*args, **kwargs):
    """_stream_with_tools_impl, plus the guarantee that when this generator
    is closed early (client disconnect, chat-job Stop, an error) the
    generation thread behind it is told to stop instead of being left
    blocked on a queue nobody reads."""
    queues: list = []
    inner = _stream_with_tools_impl(*args, _queues=queues, **kwargs)
    try:
        async for chunk in inner:
            yield chunk
    finally:
        for q in queues:
            q.abandon()
        try:
            await inner.aclose()
        except BaseException:
            pass


async def _stream_with_tools_impl(messages: list, model: str, max_tokens: int,
                                  temperature: float, options: dict,
                                  use_web_tools: bool, backend: str,
                                  grammar=None, response_format=None,
                                  enable_thinking=True,
                                  reasoning_effort=None,
                                  workspace: str = "",
                                  _queues: list = None):
    """Full streaming generator with optional tool execution loop.

    Yields SSE events. Handles both Ollama and Transformers backends.

    `use_web_tools` accepts the legacy bool OR a tool_mode string
    ("off"/"web"/"full"); see api/chat_tools.py for what "full" adds.
    `workspace` is the directory full-mode tools resolve against.
    """
    from api import chat_tools

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    search_cache = []  # Request-scoped cache for @web_read(N)
    web_state = new_request_state()  # max_uses / dedupe / URL cache for this request
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    first_prompt_tokens = 0  # round 0 prompt: what the conversation itself costs
    last_finish_reason = "stop"  # Updated from engine usage events

    mode = (use_web_tools if isinstance(use_web_tools, str)
            else chat_tools.normalize_mode(None, bool(use_web_tools)))
    full_mode = mode == chat_tools.MODE_FULL
    # The engine-level flag just means "this turn may call tools at all";
    # only claude_cli acts on it (--allowedTools), the rest ignore it.
    use_web_tools = mode != chat_tools.MODE_OFF
    ws = ""
    if full_mode:
        ws, ws_err = chat_tools.resolve_workspace(workspace)
        if ws_err:
            _log.warning("[%s] %s", chat_id, ws_err)

    current_messages = list(messages)
    # Image-aware: len() on a multimodal content LIST returns the part count,
    # so the old form logged "~884 tok" for a three-photo request. _count_tokens
    # now flattens text parts and bills images at TOKENS_PER_IMAGE.
    from core.inference import _count_tokens as _ct
    msg_tokens_est = _ct(current_messages)

    _log.info("[%s] tool_mode=%s, backend=%s, %d messages (~%d tok), max_tokens=%s%s",
              chat_id, mode, backend, len(current_messages), msg_tokens_est,
              max_tokens, f", workspace={ws}" if full_mode else "")

    # Web mode on an entry marked native_tools: real tool definitions go
    # with the request instead of the @marker prompt. Full mode keeps the
    # text protocol (its tool set is far larger than web search).
    native_tools = None
    if mode == chat_tools.MODE_WEB and backend == "llama_cpp":
        try:
            if getattr(_get_engine(), "native_tools", False):
                native_tools = NATIVE_WEB_TOOLS
        except Exception as e:
            _log.debug("[%s] native tool check skipped: %s", chat_id, e)

    if full_mode:
        _inject_tool_prompt(current_messages,
                            chat_tools.full_tool_system_prompt(ws))
        _log.info("[%s] Injected FULL tool system prompt (workspace=%s)",
                  chat_id, ws)
    elif native_tools:
        _inject_tool_prompt(current_messages, NATIVE_WEB_TOOL_SYSTEM_PROMPT)
        _log.info("[%s] Native tool calling: sending %d tool definitions",
                  chat_id, len(native_tools))
    elif use_web_tools:
        _inject_tool_prompt(current_messages, _WEB_TOOL_SYSTEM_PROMPT)
        _log.info("[%s] Injected web tool system prompt", chat_id)

    # Image turns bypass the pre-flight trimmer below (their content is a list,
    # not a str), so nothing else keeps prompt + completion inside the window.
    # Clamp the completion budget to what the LOADED ctx can actually return.
    max_tokens = _clamp_max_tokens(current_messages, max_tokens, backend, chat_id)

    round_count = 0
    # The prompt-injection floor's memory for this reply: set once a web
    # tool has run (or the client sent earlier tool results back), after
    # which chat refuses code that needs a person (chat_tools._screen).
    chat_tool_state = {"untrusted": chat_tools.history_has_tool_results(current_messages)}

    while True:
        # ── Pre-context assessment ────────────────────────────────────
        # Before EVERY round: the prompt plus the completion reservation
        # must fit the LOADED tier. An oversized paste (round 1) or tool
        # result (later rounds) gets compacted/trimmed HERE, while we can
        # still act — this hybrid model cannot context-shift, so overflow
        # at prefill is a hard failure. Verified against the engine's
        # real tokenizer (chars/4 under-counts dense text). Multimodal
        # content arrays are skipped: image tokens are budgeted by the
        # request estimator and list contents would confuse the trimmer.
        if backend != "ollama" and all(
                isinstance(m.get("content"), str) for m in current_messages):
            try:
                _pf_engine = _get_engine()
                _pf_ctx = _pf_engine.get_context_size() or 0
            except Exception:
                _pf_ctx = 0
            if _pf_ctx > 0:
                from core.inference import ensure_context_fit
                current_messages, fit = ensure_context_fit(
                    current_messages, _pf_ctx, max_tokens or 12288,
                    count_fn=getattr(_pf_engine, "count_tokens", None))
                if fit["compacted"] or fit["trimmed"]:
                    _log.info("[%s] Pre-flight fit: compacted=%s trimmed=%s "
                              "~%d tok (budget %d of ctx %d)",
                              chat_id, fit["compacted"], fit["trimmed"],
                              fit["est"], fit["budget"], _pf_ctx)
                    yield f"data: {json.dumps({'x_context_fit': fit})}\n\n"

        # Start generation in a background thread
        q = _StreamQueue()
        if _queues is not None:
            _queues.append(q)

        if backend == "ollama":
            has_images = _messages_have_images(current_messages)
            timeout = 600 if has_images else 300
            ollama_msgs = _convert_messages_for_ollama(current_messages)
            thread = threading.Thread(
                target=_stream_ollama_raw,
                args=(ollama_msgs, model, temperature, max_tokens,
                      options, timeout, q),
                daemon=True,
            )
        else:
            # Transformers / llama_cpp / claude_cli — all use BaseEngine.generate_streaming
            engine = _get_engine()
            thread = threading.Thread(
                target=_stream_transformers_raw,
                args=(engine, current_messages, max_tokens, temperature, q,
                      grammar, response_format, enable_thinking, use_web_tools),
                kwargs={"reasoning_effort": reasoning_effort,
                        "native_tools": native_tools},
                daemon=True,
            )

        thread.start()

        # Consume queue and yield SSE events, collecting full response
        full_response = ""
        native_calls = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        loop = asyncio.get_event_loop()

        while True:
            item = await loop.run_in_executor(None, q.get)
            if item is _SENTINEL:
                break

            kind, data = item
            if kind == "thinking":
                yield _make_sse_chunk(chat_id, model, {"x_thinking": data})
            elif kind == "content":
                full_response += data
                yield _make_sse_chunk(chat_id, model, {"content": data})
            elif kind == "usage":
                usage = data
            elif kind == "tool_calls":
                native_calls = data
            elif kind == "error":
                yield f"data: {json.dumps({'error': data})}\n\n"

        thread.join(timeout=10)

        # Accumulate usage across rounds
        total_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        total_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        # The sums above re-count the prompt once per tool round, so they are
        # no measure of how full the conversation is: a 3-round web answer
        # read as ~3x its size and made the phone compact a ~2K-token chat
        # (2026-10-27). What the NEXT turn will carry is the first round's
        # prompt plus the final answer; tool results are not kept.
        if round_count == 0:
            first_prompt_tokens = usage.get("prompt_tokens", 0)
        total_usage["context_tokens"] = (first_prompt_tokens
                                         + usage.get("completion_tokens", 0))
        # Derive finish_reason: Ollama passes done_reason, Transformers
        # passes finish_reason directly. Map Ollama's "length" through;
        # everything else collapses to "stop".
        done_reason = usage.get("done_reason")
        if done_reason is not None:
            last_finish_reason = "length" if done_reason == "length" else "stop"
        else:
            last_finish_reason = usage.get("finish_reason", "stop")

        _log.info("[%s] Round %d complete: %d chars, response='%s'",
                   chat_id, round_count, len(full_response), full_response[:200])

        # ── Tool execution check ──────────────────────────────────────
        if not use_web_tools:
            _log.info("[%s] tools disabled — returning final response", chat_id)
            break

        if full_mode:
            tools = chat_tools.extract_chat_tools(full_response)
            _log.info("[%s] Tool extraction (full): %d action(s)",
                      chat_id, len(tools))
            for t in tools:
                _log.info("[%s]   -> %s: %s", chat_id, t.type,
                          str(getattr(t, "display", ""))[:120])
            if not tools:
                break
            # Unlike the web path there is no gateway to be down: these
            # tools are local. A failing one reports its own failure back
            # to the model, which is how an agent run behaves too.
        else:
            # A native-tools model can still write a call as text; the text
            # parsers stay as the fallback when it made no structured call.
            tools = (native_calls_to_web_tools(native_calls) if native_calls
                     else extract_web_tools(full_response))
            has_gw = gateway_available() if tools else False
            _log.info("[%s] Tool extraction: found %d tool calls, gateway_up=%s",
                      chat_id, len(tools), has_gw)
            if tools:
                for t in tools:
                    _log.info("[%s]   → %s: %s", chat_id, t.get("type"), t.get("query") or t.get("ref"))

            if not tools or not has_gw:
                if tools and not has_gw:
                    _log.warning("[%s] Model emitted tool calls but web gateway unavailable — "
                                 "returning raw response", chat_id)
                elif not tools and use_web_tools:
                    _log.info("[%s] Model did NOT emit any @search/@web_read calls despite "
                              "web_tools=true — check system prompt compliance", chat_id)
                break

        round_count += 1
        round_cap = (chat_tools.MAX_TOOL_ROUNDS if full_mode
                     else MAX_TOOL_ROUNDS)
        if round_count > round_cap:
            _log.warning("Max tool rounds (%d) reached — forcing answer", round_cap)
            budget = _get_context_budget(backend, max_tokens or 12288)
            if budget > 0:
                current_messages = trim_messages_to_context(current_messages, budget)
            current_messages.append({
                "role": "system",
                "content": (
                    "You have used all available tool rounds. STOP calling tools. "
                    "Answer the user's question NOW using what you have already "
                    "gathered, and say plainly what you did not get to. Do NOT "
                    "output any @markers or ```bash```/```python``` blocks."
                ),
            })
            # One final generation pass with tools disabled
            q_final = _StreamQueue()
            if _queues is not None:
                _queues.append(q_final)
            if backend == "ollama":
                ollama_final = _convert_messages_for_ollama(current_messages)
                t = threading.Thread(
                    target=_stream_ollama_raw,
                    args=(ollama_final, model, temperature, max_tokens, options, 300, q_final),
                    daemon=True,
                )
            else:
                engine = _get_engine()
                t = threading.Thread(
                    target=_stream_transformers_raw,
                    args=(engine, current_messages, max_tokens, temperature, q_final,
                          grammar, response_format, enable_thinking),
                    kwargs={"reasoning_effort": reasoning_effort},
                    daemon=True,
                )
            t.start()
            while True:
                item = await loop.run_in_executor(None, q_final.get)
                if item is _SENTINEL:
                    break
                kind, data = item
                if kind == "thinking":
                    yield _make_sse_chunk(chat_id, model, {"x_thinking": data})
                elif kind == "content":
                    yield _make_sse_chunk(chat_id, model, {"content": data})
                elif kind == "error":
                    yield f"data: {json.dumps({'error': data})}\n\n"
            t.join(timeout=10)
            break

        _log.info("[%s] Tool round %d: executing %d tools", chat_id, round_count, len(tools))

        # Notify client that tools are executing
        labels = (chat_tools.tool_status_labels(tools) if full_mode
                  else tool_status_labels(tools))
        yield f"data: {json.dumps({'x_tool_status': labels})}\n\n"

        # Execute tools (blocking, but SSE connection stays open)
        try:
            if full_mode:
                tool_output = await loop.run_in_executor(
                    None, lambda: chat_tools.execute_chat_tools(tools, ws,
                                                                chat_tool_state)
                )
            else:
                tool_output = await loop.run_in_executor(
                    None, lambda: execute_web_tools(tools, search_cache, web_state)
                )
            _log.info("[%s] Tool results: %d chars, preview='%s'",
                      chat_id, len(tool_output), tool_output[:200])
        except Exception as e:
            _log.error("[%s] Tool execution error: %s", chat_id, e)
            tool_output = f"Tool execution failed: {e}"

        # Signal client to reset for follow-up response
        yield f"data: {json.dumps({'x_tool_done': True})}\n\n"

        # Build follow-up messages with tool results
        msg_count_before = len(current_messages)
        # A looping answer goes back without its repeated call lines, so the
        # model does not read its own loop and continue it (2026-10-25).
        if native_calls:
            # Results go back the way the model's template expects them: an
            # assistant turn carrying the calls, then one tool message per
            # call. execute_web_tools reports all calls as one block (its
            # per-turn caps span the whole round), so it rides on the first.
            ids = [c.get("id") or f"call_{round_count}_{i}"
                   for i, c in enumerate(native_calls)]
            current_messages.append({
                "role": "assistant",
                "content": full_response,
                "tool_calls": [
                    {"id": ids[i], "type": "function",
                     "function": {"name": c.get("name", ""),
                                  "arguments": c.get("arguments") or "{}"}}
                    for i, c in enumerate(native_calls)],
            })
            for i in range(len(native_calls)):
                current_messages.append({
                    "role": "tool", "tool_call_id": ids[i],
                    "content": (f"{TOOL_RESULTS_PREFIX}\n\n{tool_output}" if i == 0
                                else "(results for this call are in the first tool result)"),
                })
        else:
            current_messages.append({"role": "assistant",
                                     "content": collapse_repeated_tool_calls(full_response)})
            current_messages.append({
                "role": "user",
                "content": f"{TOOL_RESULTS_PREFIX}\n\n{tool_output}",
            })
        # Context editing: past ~60K chars of tool results in this request,
        # the older rounds' results become a short placeholder (newest 2 kept).
        clear_old_tool_results(current_messages)

        # Fit-to-context happens at the top of the next loop iteration
        # (the pre-context assessment), with exact token counts.
        _log.info("[%s] Starting follow-up round %d", chat_id, round_count + 1)
        # Loop continues with new generation round

    # ── Final events ──────────────────────────────────────────────────
    # The window beside the count, so a client's context bar needs no guess
    # about which tier/cap the request actually ran against.
    total_usage["context_window"] = _usage_context_window(backend, usage)
    yield _make_sse_chunk(chat_id, model, {}, finish_reason=last_finish_reason,
                          extra={"x_usage": total_usage, "x_backend": backend})
    yield "data: [DONE]\n\n"


def create_app():
    """Create and configure the FastAPI application."""
    try:
        from fastapi import FastAPI, Request, HTTPException
        from fastapi.responses import StreamingResponse, JSONResponse
        from fastapi.middleware.cors import CORSMiddleware
    except ImportError:
        raise ImportError(
            "FastAPI is required for the API server.\n"
            "Install with: pip install fastapi uvicorn"
        )

    from core.sandbox import install_all_hooks
    install_all_hooks()

    app = FastAPI(
        title="Artifex Assistant V5 API",
        version="5.0.0",
        description="OpenAI-compatible local AI API with web search tools",
    )

    # CORS: allow localhost and LAN origins for local dev + upstream-client Web Suite
    cors_origins = os.environ.get("ARTIFEX_CORS_ORIGINS", "").split(",")
    cors_origins = [o.strip() for o in cors_origins if o.strip()]
    cors_origins += [
        "http://localhost",
        "http://localhost:5173",    # WebGPU dev server
        "http://localhost:3001",    # Metrics server
        "http://localhost:5000",    # Common dev server port
        "http://localhost:8080",    # Common dev server port
        "http://localhost:8114",    # upstream client suite
        "http://127.0.0.1",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:5000",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8114",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=r"http://192\.168\.\d+\.\d+:\d+",  # LAN access
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    # ─── Global error handler — never leak stack traces ────────────────
    @app.exception_handler(Exception)
    async def _global_error_handler(request: Request, exc: Exception):
        _log.error("Unhandled error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error"},
        )

    # ─── Register model queue callback ────────────────────────────────────
    # Provides model_queue a way to unload the transformers engine without
    # importing api.server directly (keeps core/ decoupled from api/).
    def _unload_transformers_engine():
        global _engine
        with _engine_lock:
            if _engine is not None:
                _engine.unload()
                _engine = None

    get_model_queue().register_transformers_unload(_unload_transformers_engine)

    def _unload_media_pipelines():
        from core.services import get_service
        get_service().unload_all()

    get_model_queue().register_media_unload(_unload_media_pipelines)

    # ─── Phone app service (OPT-IN) ──────────────────────────────────────
    # The phone-facing surface — /app page, engine control, chat sessions,
    # persistent chat jobs, workspace files, agent runs — is DISABLED by
    # default so a fresh install on a shared LAN never exposes remote ops.
    # Enable with main_api.py --phone-app (or ARTIFEX_PHONE_APP=1); doing
    # so REQUIRES ARTIFEX_API_KEY.
    #
    # Even when enabled, the default surface is chat with web search and
    # web read only.  The hands-on-the-machine endpoints — agent runs,
    # workspace files, engine reload — additionally require the operator
    # to set ARTIFEX_PHONE_FULL_TOOLS=1 manually for the project.
    phone_app_on = _env_flag("ARTIFEX_PHONE_APP")
    phone_full_tools = phone_app_on and _env_flag("ARTIFEX_PHONE_FULL_TOOLS")
    if phone_app_on and not _api_key:
        # A tailnet/LAN forward exposes these endpoints to other devices;
        # never serve them open.
        raise RuntimeError(
            "ARTIFEX_PHONE_APP is set but no API key is (ARTIFEX_API_KEYS_FILE "
            "or ARTIFEX_API_KEY) — refusing to serve the phone app "
            "unauthenticated. Make a key file (python -m core.api_keys) or "
            "drop --phone-app.")
    if phone_app_on:
        _log.info("Phone app service ENABLED — tools: %s",
                  "FULL (agent, files, engine reload)" if phone_full_tools
                  else "web search/read only (set ARTIFEX_PHONE_FULL_TOOLS=1 "
                       "to enable agent/files/engine-reload)")
    else:
        _log.info("Phone app service disabled (opt in with --phone-app / "
                  "ARTIFEX_PHONE_APP=1)")

    if phone_app_on:
        # ─── Phone client ────────────────────────────────────────────────
        # Single-file web app (api/static/app.html) served on the same
        # origin as the API so its fetches need no CORS entries.  The page
        # itself is static and holds no secrets — every API call it makes
        # carries the bearer key the user pastes into its settings — so
        # this route is deliberately unauthenticated, like a login page.

        @app.get("/app", include_in_schema=False)
        async def phone_app():
            from fastapi.responses import FileResponse
            return FileResponse(
                os.path.join(os.path.dirname(__file__), "static", "app.html"),
                media_type="text/html",
            )

        # Holo tab assets (proof of concept): the avatar, its depth map and
        # holo.js. Public like /app itself; a bare filename with a known
        # type, so nothing outside static/holo can be named.
        _holo_types = {"js": "text/javascript", "jpg": "image/jpeg", "png": "image/png"}

        @app.get("/app/holo/{name}", include_in_schema=False)
        async def phone_app_holo(name: str):
            from fastapi.responses import FileResponse
            m = re.fullmatch(r"[a-z0-9_]+\.(js|jpg|png)", name)
            path = os.path.join(os.path.dirname(__file__), "static", "holo", name)
            if not m or not os.path.isfile(path):
                raise HTTPException(status_code=404, detail="Not found")
            return FileResponse(path, media_type=_holo_types[m.group(1)],
                                headers={"Cache-Control": "no-cache"})

        # ─── API keys ────────────────────────────────────────────────────
        # One hashed key per device (core.api_keys). The phone lists them,
        # makes a key for another device, regenerates its own, and revokes
        # lost ones. A new key is returned ONCE; only its hash is stored.

        class ApiKeyNew(BaseModel):
            label: str = Field("device", max_length=60)

        class ApiKeyRotate(BaseModel):
            id: Optional[str] = Field(None, max_length=40)   # default: the caller's

        def _key_caller(request: Request) -> str:
            if not _check_auth(request):
                raise HTTPException(status_code=401, detail="Invalid API key")
            return getattr(request.state, "api_key_id", "")

        def _key_err(e: Exception):
            raise HTTPException(status_code=400, detail=str(e))

        @app.get("/v1/auth/keys")
        async def api_keys_list(request: Request):
            me = _key_caller(request)
            return {"keys": _keystore.list(), "current": me,
                    "file": bool(_keystore.path)}

        @app.post("/v1/auth/keys")
        async def api_keys_new(body: ApiKeyNew, request: Request):
            _key_caller(request)
            try:
                entry, key = _keystore.add(body.label)
            except (KeyStoreError, OSError) as e:
                _key_err(e)
            _log.info("API key %s (%s) created", entry["id"], entry["label"])
            return {**entry, "key": key}

        @app.post("/v1/auth/keys/rotate")
        async def api_keys_rotate(body: ApiKeyRotate, request: Request):
            me = _key_caller(request)
            try:
                entry, key = _keystore.rotate(body.id or me)
            except (KeyStoreError, OSError) as e:
                _key_err(e)
            _log.info("API key %s (%s) regenerated", entry["id"], entry["label"])
            return {**entry, "key": key, "was_current": entry["id"] == me}

        @app.delete("/v1/auth/keys/{key_id}")
        async def api_keys_revoke(key_id: str, request: Request):
            me = _key_caller(request)
            if key_id == me:
                raise HTTPException(
                    status_code=400,
                    detail="That is the key this device is using; regenerate "
                           "it instead, or revoke it from another device.")
            try:
                gone = _keystore.revoke(key_id)
            except (KeyStoreError, OSError) as e:
                _key_err(e)
            _log.info("API key %s (%s) revoked", gone["id"], gone["label"])
            return {"revoked": gone}

        # ─── Engine control ──────────────────────────────────────────────
        # Remote ops for the phone: see what's loaded and force a relaunch
        # at a chosen ctx. Tier upgrades happen automatically per request;
        # this is the manual lever for "reload it big right now".

        class EngineReloadRequest(BaseModel):
            ctx_tier: Optional[int] = Field(None, ge=2048, le=262144)

        @app.get("/v1/engine")
        async def engine_state(request: Request):
            if not _check_auth(request):
                raise HTTPException(status_code=401, detail="Invalid API key")
            mq = get_model_queue()
            eng = _engine  # cached only — never load as a side effect of a GET
            tier = eng.current_tier() if (eng and hasattr(eng, "current_tier")) else None
            cap = getattr(eng, "_configured_num_ctx", None) if eng else None
            return {
                "model": mq._current_model,
                "backend": mq._current_backend,
                "loaded": bool(eng and eng.is_loaded()),
                "ctx": tier or None,
                "ctx_cap": cap,
                "queue_tier": mq._current_ctx_tier,
                # Why the model can't be switched right now (an agent run),
                # or None. The phone shows it next to the model badge.
                "busy": mq.busy_reason(),
            }

    if phone_full_tools:
        @app.post("/v1/engine/reload")
        async def engine_reload(body: EngineReloadRequest, request: Request):
            """Relaunch llama-server, at body.ctx_tier or the model's full cap."""
            if not _check_auth(request):
                raise HTTPException(status_code=401, detail="Invalid API key")
            from api.agent_api import _runs, _runs_lock
            with _runs_lock:
                live = next((r for r in _runs.values() if not r.terminal), None)
            if live is not None:
                raise HTTPException(
                    status_code=409,
                    detail={"message": "An agent run is active — stop it first",
                            "run_id": live.id})
            mq = get_model_queue()
            busy = mq.busy_reason()
            if busy:        # e.g. a chat reply still generating on this engine
                raise HTTPException(
                    status_code=409,
                    detail={"message": f"{busy} — stop it or wait, then reload"})
            async with mq._lock:
                if not mq._current_model:
                    raise HTTPException(
                        status_code=409,
                        detail="Nothing loaded yet — any chat request loads the engine")
                # Resolve "no tier given" to the model's configured cap BEFORE
                # unloading: load()'s adoption path only refuses a smaller
                # still-running server when an explicit target ctx is set —
                # with None it would happily re-adopt the old small server and
                # the reload would be a silent no-op.
                target = body.ctx_tier
                prev_tier = None
                if _engine is not None:
                    if target is None:
                        target = getattr(_engine, "_configured_num_ctx", None)
                    if hasattr(_engine, "current_tier"):
                        prev_tier = _engine.current_tier() or None
                await mq._unload_engine()
                loop = asyncio.get_event_loop()
                try:
                    eng = await loop.run_in_executor(
                        None, lambda: _get_engine(ctx_tier=target, exact_ctx=True))
                except RuntimeError as e:
                    # VRAM gate refused the requested tier. Don't leave the
                    # user with nothing loaded — put the previous tier back
                    # and tell them exactly why the reload was refused.
                    refusal = str(e)
                    _log.warning("Reload to ctx=%s refused: %s", target, refusal)
                    restored = None
                    if prev_tier and prev_tier != target:
                        try:
                            eng = await loop.run_in_executor(
                                None, lambda: _get_engine(
                                    ctx_tier=prev_tier, exact_ctx=True))
                            restored = (eng.current_tier()
                                        if hasattr(eng, "current_tier")
                                        else prev_tier)
                            mq._current_ctx_tier = restored
                        except Exception as e2:
                            _log.error("Restore of previous ctx=%s also "
                                       "failed: %s", prev_tier, e2)
                    raise HTTPException(
                        status_code=409,
                        detail={"message": f"Reload refused: {refusal}",
                                "refused": True,
                                "requested_ctx": target,
                                "restored_ctx": restored})
                mq._current_ctx_tier = (
                    eng.current_tier() if hasattr(eng, "current_tier") else body.ctx_tier)
                _log.info("Engine reloaded via /v1/engine/reload at ctx=%s",
                          mq._current_ctx_tier)
                return {"ok": True, "model": mq._current_model,
                        "ctx": mq._current_ctx_tier}

    if phone_app_on:
        # ─── Chat sessions ───────────────────────────────────────────────
        # Server-side conversation store so any device can list and resume
        # previous chats; the phone client syncs after each exchange.

        from core.config import SESSION_DIR
        from api.session_api import register_session_routes
        register_session_routes(app, check_auth=_check_auth, session_dir=SESSION_DIR)

        # ─── Persistent chat jobs ────────────────────────────────────────
        # Chat that survives the client (phone locks, tab dies): generation
        # runs server-side and is reattachable; the finished exchange is
        # written into the session store even if nobody reattaches.

        async def _chat_job_prepare(req):
            # MAIN loop: resolve the model (image requests route to a vision
            # model), switch the queue, load the engine — so the worker runs
            # against the RIGHT model. Returns the resolved model id.
            backend = _infer_backend_from_model(req.model) or get_active_backend()
            msgs = [m for m in req.messages if isinstance(m, dict)]
            has_images = _messages_have_images(msgs)
            model = _resolve_model_for_request(req.model, has_images, backend)
            ctx_tier = None
            if backend == "llama_cpp":
                from core.engine_llama_cpp import pick_ctx_tier
                from core.request_estimator import estimate_request_requirements
                from core.config import get_llama_cpp_model_config
                cfg = get_llama_cpp_model_config(model) or {}
                est = estimate_request_requirements(
                    msgs, req.max_tokens or 12288,
                    web_tools=bool(req.web_tools), enable_thinking=True,
                    model_config=cfg)
                ctx_tier = pick_ctx_tier(est.total_context_needed, cfg.get("num_ctx"))
            mq = get_model_queue()
            async with mq._lock:
                # A conversation that has outgrown the loaded tier keeps
                # growing: go straight to the cap rather than one rung up.
                # Every relaunch drops the prompt cache and re-reads the whole
                # conversation, and the phone budgets against the cap, so
                # stepping 32k -> 64k -> cap paid that twice per chat.
                if (ctx_tier and model == mq._current_model
                        and mq._current_ctx_tier
                        and ctx_tier > mq._current_ctx_tier):
                    ctx_tier = agent_ctx_tier(ctx_tier, cfg.get("num_ctx"))
                await mq.switch_if_needed(model, backend, ctx_tier=ctx_tier)
                if backend != "ollama":
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(None, lambda: _get_engine(ctx_tier=ctx_tier))
            return model

        def _chat_job_stream(req, model):
            # Runs in the worker's private loop; the engine is already loaded
            # for `model` by _chat_job_prepare above.
            return _stream_with_tools(
                _inject_vision_prompt(list(req.messages)), model,
                req.max_tokens or 12288,
                req.temperature if req.temperature is not None else 0.7,
                {}, bool(req.web_tools), get_active_backend(),
                enable_thinking=True,
                reasoning_effort=(req.reasoning_effort or None),
            )

        from api.chat_jobs import register_chat_job_routes, live_chat_busy_reason
        register_chat_job_routes(app, check_auth=_check_auth,
                                 prepare=_chat_job_prepare,
                                 stream_factory=_chat_job_stream,
                                 session_dir=SESSION_DIR)
        # A generating job keeps its engine: no idle shrink, no Create job
        # and no request for another model may unload it mid-answer. (The
        # job's own load runs before it reports busy, so it never blocks
        # itself, and an agent run's busy check still applies to it.)
        get_model_queue().register_busy_check(live_chat_busy_reason)

    # ─── Model inventory ─────────────────────────────────────────────────
    # Every reachable model with a ready / unconfigured / broken status.
    # Reading is open to any authenticated client; writing a new config
    # entry ("Add with defaults") is a phone full-tools action.
    from api.inventory_api import register_inventory_routes
    register_inventory_routes(app, check_auth=_check_auth, allow_write=phone_full_tools)

    # ─── Media tools + voice ─────────────────────────────────────────────
    # Image/edit/restore/music/video/3D as background jobs that take the GPU
    # from the chat LLM, plus Piper TTS and Whisper STT on the CPU.
    from api.media_api import register_media_routes

    async def _media_prompt_llm(messages, max_tokens=600):
        # One short reply from the active chat model, for the Create tab's
        # "AI-assisted prompt" option. Runs before the media job takes the
        # GPU, through the same queue switch chat uses, at the smallest tier.
        backend = get_active_backend()
        model = _resolve_model_for_request(None, False, backend)
        ctx_tier = None
        if backend == "llama_cpp":
            from core.config import get_llama_cpp_model_config
            from core.engine_llama_cpp import pick_ctx_tier
            ctx_tier = pick_ctx_tier(
                4096, max_cap=(get_llama_cpp_model_config(model) or {}).get("num_ctx"))
        mq = get_model_queue()
        loop = asyncio.get_event_loop()
        async with mq._lock:
            await mq.switch_if_needed(model, backend, ctx_tier=ctx_tier)
            # A cold llama-server load takes ~25 s: off the event loop, so
            # the phone's job polls keep answering meanwhile
            engine = await loop.run_in_executor(None, lambda: _get_engine(ctx_tier=ctx_tier))
            if backend == "ollama":
                result = await loop.run_in_executor(None, lambda: _proxy_ollama_chat(
                    _convert_messages_for_ollama(messages), model, 0.7,
                    max_tokens, None, 300))
                text = result["choices"][0]["message"]["content"]
            else:
                text = await loop.run_in_executor(None, lambda: engine.generate_streaming(
                    messages, max_tokens=max_tokens, temperature=0.7,
                    raw_output=True, enable_thinking=False))
        return strip_think_blocks(text or "")

    register_media_routes(app, check_auth=_check_auth, prompt_llm=_media_prompt_llm)

    # Holo tab avatars: upload a picture -> depth + face + persona (CPU).
    # Part of the phone app; off with it.
    if phone_app_on:
        from api.holo_api import register_holo_routes
        register_holo_routes(app, check_auth=_check_auth)

    if phone_full_tools:
        # ─── Purge ───────────────────────────────────────────────────────
        # Shut Artifex down and delete chats, runs, uploads, generated
        # content and chat-bearing logs (core.purge, a detached process).
        from api.purge_api import register_purge_routes
        register_purge_routes(app, check_auth=_check_auth)

        # ─── Workspace files ─────────────────────────────────────────────
        # Browse/read/download/upload, JAILED to the agent-runs area — an
        # artifact space for the phone, not a repo browser.

        from core.config import BASE_DIR
        from api.files_api import register_file_routes
        register_file_routes(
            app, check_auth=_check_auth,
            default_root=os.path.join(os.path.abspath(BASE_DIR),
                                      "output", "agent_runs"))

        # ─── Agent runs ──────────────────────────────────────────────────
        # The autonomous loop (core.agent_loop) over REST: start goals,
        # stream events, answer approval prompts. Same runner the Qt GUI
        # drives.

        from api.agent_api import register_agent_routes, live_run_busy_reason

        async def _agent_prepare_model(requested):
            # Same resolution + queue switch chat uses, so a run started with
            # the vision entry selected runs ON the vision entry. Only the
            # switch happens here (unloading a different model is quick);
            # the worker's _agent_get_engine() does the 30-60 s load so the
            # POST still returns a run id at once.
            backend = _infer_backend_from_model(requested) or get_active_backend()
            model = _resolve_model_for_request(requested, False, backend)
            mq = get_model_queue()
            async with mq._lock:
                same = mq._current_model == model and mq._current_backend == backend
                if not same:
                    from api.chat_jobs import _jobs, _jobs_lock
                    with _jobs_lock:
                        chat_live = any(not j.terminal for j in _jobs.values())
                    if chat_live:
                        raise HTTPException(
                            status_code=409,
                            detail={"message": (
                                f"A chat reply is still generating on "
                                f"{mq._current_model} - wait for it (or stop "
                                f"it) before starting a run on {model}.")})
                # An agent run gets the model's full configured context: it
                # reads whole files and accumulates tool output for many
                # rounds. Keeping a smaller tier that a short chat loaded
                # (the old same-model behaviour) left a run on the 114688
                # entry with a 32000 window, compacting every few rounds.
                # Same model at a smaller tier: switch_if_needed relaunches
                # it bigger (a few seconds). _agent_get_engine records what
                # actually loaded after the VRAM gate has had its say.
                tier = mq._current_ctx_tier if same else None
                if backend == "llama_cpp":
                    from core.config import get_llama_cpp_model_config
                    tier = agent_ctx_tier(
                        tier, (get_llama_cpp_model_config(model) or {}).get("num_ctx"))
                await mq.switch_if_needed(model, backend, ctx_tier=tier,
                                          ignore_busy=True)
            return model

        def _agent_get_engine():
            eng = _get_engine()
            loaded = eng.current_tier() if hasattr(eng, "current_tier") else 0
            if loaded:
                get_model_queue()._current_ctx_tier = loaded
            return eng

        register_agent_routes(
            app,
            check_auth=_check_auth,
            get_engine=_agent_get_engine,
            default_workspace_root=os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "output", "agent_runs",
            ),
            prepare_model=_agent_prepare_model,
        )
        # A live run keeps the engine loaded (idle shrink) and refuses chat
        # requests that would swap the model out from under it.
        get_model_queue().register_busy_check(live_run_busy_reason)

    # ─── Health ───────────────────────────────────────────────────────────

    @app.get("/health")
    async def health(request: Request):
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")
        # Off the event loop: the probes inside (GPU query, Ollama and
        # gateway with 3 s timeouts each) froze every open stream meanwhile.
        report = await asyncio.to_thread(run_health_check)
        # Include web gateway status and backend info
        report["web_gateway"] = await asyncio.to_thread(gateway_available)
        report["backend"] = get_active_backend()
        # Phone app capability — the client hides Agent/Files when the
        # server is serving web search/read only.
        report["phone_app"] = phone_app_on
        report["phone_tools"] = "full" if phone_full_tools else "web"
        return report

    @app.get("/v1/queue")
    async def queue_status(request: Request):
        """Model queue status — shows current model, pending requests, switch count."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return get_model_queue().stats

    # ─── Models ───────────────────────────────────────────────────────────

    @app.get("/v1/models")
    async def list_models(request: Request, backend: str = None):
        """List available models. Returns all backends by default, or filter with ?backend=ollama."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")
        from core.model_discovery import discover_all, discover_by_backend
        from core.config import get_active_model_name

        if backend:
            models = discover_by_backend(backend)
        else:
            models = discover_all()

        active_model = get_active_model_name()
        active_backend = get_active_backend()

        def _x_active(m):
            # claude_cli has no GPU-loaded concept; every invocation is a
            # fresh subprocess.  Map x_active to "the CLI is installed +
            # OAuth authenticated" so clients can see availability of all
            # configured claude models simultaneously instead of just the
            # one most recently invoked.
            if m["backend"] == "claude_cli":
                return bool(m.get("claude_cli_authed"))
            return m["id"] == active_model and m["backend"] == active_backend

        data = [
            {
                "id": m["id"],
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
                "x_backend": m["backend"],
                "x_capabilities": m.get("capabilities", ["text"]),
                "x_size": m.get("size", 0),
                # Model's max input+output token capacity.  Name matches
                # GGUF metadata convention (general.context_length).
                # 0 = unknown (Ollama unreachable, missing config.json,
                # etc.); clients should fall back to their own defaults
                # rather than treat 0 as a real limit.
                "x_context_length": int(m.get("context_length") or 0),
                # Suggested cap for client-requested max_tokens —
                # roughly half the context, so prompt+history always
                # has room.  0 when context_length is unknown.
                "x_recommended_max_completion": int(
                    m.get("recommended_max_completion") or 0
                ),
                # Token cost of a 1-megapixel image for this model's
                # projector.  Null when not declared in per-model
                # config; clients pick their own per-family heuristic.
                "x_image_token_cost_per_megapixel":
                    m.get("image_token_cost_per_megapixel"),
                "x_active": _x_active(m),
            }
            for m in models
        ]
        return {"object": "list", "data": data}

    # ─── Tokenize ────────────────────────────────────────────────────────

    @app.post("/v1/tokenize")
    async def tokenize(request: Request, body: TokenizeRequest):
        """Count tokens in text or messages. Uses the active engine's tokenizer."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")
        if not body.text and not body.messages:
            raise HTTPException(status_code=400, detail="Provide 'text' or 'messages'")

        if body.messages:
            text = "\n".join(
                f"{m.role}: {m.content}" if isinstance(m.content, str)
                else f"{m.role}: [multimodal]"
                for m in body.messages
            )
        else:
            text = body.text

        def _count():
            return _get_engine().count_tokens(text)
        count = await asyncio.to_thread(_count)   # HTTP to the model server
        return {"token_count": count, "text_length": len(text)}

    # ─── Chat Completions ─────────────────────────────────────────────────

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: ChatCompletionRequest):
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        # The agent has the engine while one of its turns is working. A chat
        # reply on the same model would interleave with it (or, on a server
        # that runs one request at a time, sit behind it and time out).
        from api.agent_api import live_run_busy_reason
        if live_run_busy_reason():
            raise HTTPException(
                status_code=409,
                detail={"message": "The agent is working - wait for it or "
                                   "stop it in the Agent tab first"})

        _DEFAULT_MAX_TOKENS = 32768

        messages = [m.model_dump() for m in body.messages]
        max_tokens = body.max_tokens or _DEFAULT_MAX_TOKENS
        temperature = body.temperature
        stream = body.stream
        use_web_tools = body.web_tools or False
        options = body.options or {}
        enable_thinking = options.get("think", True)
        # Per-request reasoning depth for thinking-mode models. Invalid
        # values are dropped with a warning, never 400'd — see
        # _validate_reasoning_effort.
        reasoning_effort = _validate_reasoning_effort(
            options.get("reasoning_effort")
        )
        backend = (
            body.backend
            or _infer_backend_from_model(body.model)
            or get_active_backend()
        )
        _log.info("POST /v1/chat/completions: model=%s, web_tools=%s, stream=%s, "
                  "backend=%s, %d messages",
                  body.model, use_web_tools, stream, backend, len(messages))

        if not messages:
            raise HTTPException(status_code=400, detail="messages is required")

        # Resolve the model up front. Sentinel names ("default", "auto", "")
        # and image-bearing requests are auto-routed to a sensible installed
        # model. Unknown names raise 400 here so they don't reach Ollama as
        # opaque 404s. See _resolve_model_for_request for full behaviour.
        has_images = _messages_have_images(messages)
        model = _resolve_model_for_request(body.model, has_images, backend)
        messages = _inject_vision_prompt(messages)

        # ── Request resource estimation (pre-routing diagnostics) ─────
        from core.request_estimator import estimate_request_requirements
        model_config = None
        if backend == "llama_cpp":
            from core.config import get_llama_cpp_model_config
            model_config = get_llama_cpp_model_config(model)
        req_estimate = estimate_request_requirements(
            messages, max_tokens,
            web_tools=use_web_tools,
            enable_thinking=enable_thinking,
            model_config=model_config,
        )
        if model_config and model_config.get("num_ctx"):
            configured_ctx = model_config["num_ctx"]
            if req_estimate.total_context_needed > configured_ctx:
                _log.warning(
                    "Request may exceed context: estimated %d tokens needed, "
                    "server configured for %d (model=%s)",
                    req_estimate.total_context_needed, configured_ctx, model,
                )

        # ── Pick ctx tier for llama_cpp launch ────────────────────────
        # The tier is a small bucket sized for the actual request, much
        # smaller than the model's max ctx — saves several GB of KV cache
        # on every request that doesn't need a 256K window.  None for other
        # backends; the queue and engine ignore it there.
        ctx_tier: int | None = None
        if backend == "llama_cpp" and model_config:
            from core.engine_llama_cpp import pick_ctx_tier
            ctx_tier = pick_ctx_tier(
                req_estimate.total_context_needed,
                max_cap=model_config.get("num_ctx"),
            )
            _log.info(
                "Picked ctx tier %d for %s (need=%d, cap=%s)",
                ctx_tier, model, req_estimate.total_context_needed,
                model_config.get("num_ctx"),
            )

        # ── Streaming path (both backends) ────────────────────────────
        # Model queue serializes requests and handles model/backend switching
        # for both Ollama and Transformers. No more 503 rejections — requests
        # queue and wait their turn.
        if stream:
            async def guarded_stream():
                """Wrap streaming with model queue lock (both backends)."""
                mq = get_model_queue()
                try:
                    async with mq._lock:
                        await mq.switch_if_needed(model, backend, ctx_tier=ctx_tier)

                        # In a thread: a cold load takes tens of seconds and
                        # used to freeze every other stream and poll with it.
                        if backend == "ollama":
                            await asyncio.to_thread(_get_engine)  # Verify Ollama is reachable
                        else:
                            await asyncio.to_thread(
                                lambda: _get_engine(ctx_tier=ctx_tier))  # Load engine at tier

                        async for chunk in _stream_with_tools(
                            messages, model, max_tokens, temperature,
                            options, use_web_tools, backend,
                            grammar=body.grammar,
                            response_format=body.response_format,
                            enable_thinking=enable_thinking,
                            reasoning_effort=reasoning_effort,
                        ):
                            yield chunk
                except Exception as e:
                    _log.error("Streaming error: %s", e)
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"

            return StreamingResponse(
                guarded_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        # ── Non-streaming path (both backends via model queue) ────────
        mq = get_model_queue()
        async with mq._lock:
            try:
                await mq.switch_if_needed(model, backend, ctx_tier=ctx_tier)
            except ModelBusyError as e:
                raise HTTPException(status_code=409, detail=str(e))

            if backend == "ollama":
                try:
                    _get_engine()
                    timeout = 600 if has_images else 300
                    ollama_msgs = _convert_messages_for_ollama(messages)

                    _log.info(
                        "Ollama proxy: model=%s images=%s msgs=%d shape=[%s]",
                        model, has_images, len(messages),
                        _describe_content_shape(messages),
                    )

                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(
                        None,
                        lambda: _proxy_ollama_chat(
                            ollama_msgs, model, temperature,
                            max_tokens, body.options, timeout,
                        ),
                    )
                    return result
                except (RuntimeError, ConnectionError) as e:
                    _log.error("Ollama proxy error: %s", e)
                    raise HTTPException(status_code=502, detail=str(e))

            # Transformers / llama_cpp non-streaming
            engine = await asyncio.to_thread(lambda: _get_engine(ctx_tier=ctx_tier))
            # The same clamp _stream_with_tools applies — this path never
            # reaches it, so without this a non-streaming image request could
            # still ask for more completion than the loaded window can return
            # (four photos already spend ~4100 tok of the 16384 vision ctx).
            max_tokens = _clamp_max_tokens(messages, max_tokens, backend,
                                           "nostream")
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: engine.generate_streaming(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    grammar=body.grammar,
                    response_format=body.response_format,
                    raw_output=True,
                    enable_thinking=enable_thinking,
                    web_tools=use_web_tools,
                    reasoning_effort=reasoning_effort,
                ),
            )
            response = response or ""

            # Real token counts + finish_reason from engine stats
            stats = getattr(engine, "_last_gen_stats", None) or {}
            prompt_tokens = stats.get("prompt_tokens", 0)
            completion_tokens = stats.get("completion_tokens", 0)
            finish_reason = stats.get("finish_reason", "stop")

            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": response},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "context_window": _usage_context_window(backend, engine=engine),
                },
                "x_backend": backend,
            }

    # ─── Image Generation ────────────────────────────────────────────────

    @app.post("/v1/images/generations")
    async def image_generation(request: Request, body: ImageGenerationRequest):
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "text-to-image",
                kwargs={
                    "prompt": body.prompt[:2000],
                    "negative_prompt": (body.negative_prompt or "")[:500],
                    "width": body.width,
                    "height": body.height,
                    "num_steps": body.steps,
                },
                store_output=True,
            ))
            if result.success:
                return {
                    "created": int(time.time()),
                    "data": [{
                        "file_id": result.metadata.get("file_id"),
                        "url": f"/v1/files/{result.metadata.get('file_id', '')}",
                    }],
                    "x_backend": result.backend or "transformers",
                }
            raise HTTPException(status_code=500, detail=result.error)
        except ValueError as e:
            raise HTTPException(status_code=503, detail=str(e))

    # ─── Embeddings ──────────────────────────────────────────────────────

    @app.post("/v1/embeddings")
    async def embeddings(request: Request, body: EmbeddingRequest):
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        input_texts = body.input
        if not input_texts:
            raise HTTPException(status_code=400, detail="input is required")

        try:
            from core.pipelines.registry import create_pipeline
            pipe = create_pipeline("feature-extraction")
            if not pipe.is_loaded():
                pipe.load("")
            result = pipe.run(texts=input_texts)
            if result.success:
                data = []
                for i, emb in enumerate(result.content):
                    data.append({
                        "object": "embedding",
                        "index": i,
                        "embedding": emb.tolist(),
                    })
                return {
                    "object": "list",
                    "data": data,
                    "model": "all-MiniLM-L6-v2",
                    "usage": {"prompt_tokens": sum(len(t) // 4 for t in input_texts)},
                }
            raise HTTPException(status_code=500, detail=result.error)
        except (ValueError, ImportError) as e:
            raise HTTPException(status_code=503, detail=str(e))

    # ─── File Management ────────────────────────────────────────────────

    @app.post("/v1/files")
    async def upload_file(request: Request):
        """Upload a file (image, audio, video, document). Multipart form data."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        try:
            from fastapi import UploadFile, File as FastAPIFile
        except ImportError:
            raise HTTPException(status_code=500, detail="FastAPI file support unavailable")

        form = await request.form()
        upload = form.get("file")
        if upload is None:
            raise HTTPException(status_code=400, detail="No file provided. Use multipart form with 'file' field.")

        purpose = form.get("purpose", "upload")
        file_bytes = await upload.read()
        filename = upload.filename or "unknown"

        from core.services.file_manager import _detect_file_type
        file_type = _detect_file_type(filename)
        if file_type == "unknown":
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {filename}. "
                       "Accepted: images, audio, video, documents, meshes.",
            )

        from core.services import get_file_manager
        fm = get_file_manager()
        record = fm.store_upload(file_bytes, filename, upload.content_type)

        return {
            "id": record.file_id,
            "object": "file",
            "filename": record.original_name,
            "purpose": purpose,
            "bytes": record.size_bytes,
            "file_type": record.file_type,
            "created_at": int(record.created_at),
        }

    @app.get("/v1/files")
    async def list_files(request: Request, purpose: Optional[str] = None,
                         file_type: Optional[str] = None):
        """List uploaded and generated files."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_file_manager
        fm = get_file_manager()
        records = fm.list_files(file_type=file_type, purpose=purpose)

        return {
            "object": "list",
            "data": [
                {
                    "id": r.file_id,
                    "object": "file",
                    "filename": r.original_name,
                    "purpose": r.purpose,
                    "bytes": r.size_bytes,
                    "file_type": r.file_type,
                    "created_at": int(r.created_at),
                }
                for r in records
            ],
        }

    @app.get("/v1/files/{file_id}")
    async def download_file(request: Request, file_id: str):
        """Download a file by its ID."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from fastapi.responses import FileResponse
        from core.services import get_file_manager
        fm = get_file_manager()

        record = fm.get_file(file_id)
        if record is None:
            raise HTTPException(status_code=404, detail="File not found")

        path = fm.get_file_path(file_id)
        if path is None:
            raise HTTPException(status_code=404, detail="File data missing from disk")

        return FileResponse(
            path=path,
            media_type=record.content_type,
            filename=record.original_name,
        )

    @app.delete("/v1/files/{file_id}")
    async def delete_file(request: Request, file_id: str):
        """Delete a file by its ID."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_file_manager
        fm = get_file_manager()

        if not fm.delete_file(file_id):
            raise HTTPException(status_code=404, detail="File not found")

        return {"id": file_id, "object": "file", "deleted": True}

    # ─── Vision (Image Understanding) ────────────────────────────────────

    @app.post("/v1/vision/analyze")
    async def vision_analyze(request: Request, body: VisionAnalyzeRequest):
        """Analyze an image using a vision-capable model.

        Routing:
          • Ollama backend → forwards to /api/chat with the image attached.
            Works with any multimodal Ollama model (qwen3-vl, llava, etc.).
          • Transformers backend → uses the cached vision pipeline if a
            multimodal model is already loaded, or loads `body.model` /
            registry-resolved path. Returns 503 with a clear message if no
            vision model can be resolved.
        """
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        import base64 as _b64
        import tempfile
        from core.config import (
            MODELS, OLLAMA_MODELS, get_active_backend, get_active_model_name,
        )
        from core.services import get_service

        svc = get_service()

        # ── Resolve image bytes (need both raw bytes for Ollama and a
        # filesystem path for the Transformers pipeline). ────────────────
        if body.file_id:
            image_path = svc.file_manager.get_file_path(body.file_id)
            if image_path is None:
                raise HTTPException(status_code=404, detail="File not found")
            with open(image_path, "rb") as f:
                img_bytes = f.read()
            img_b64 = _b64.b64encode(img_bytes).decode("ascii")
        elif body.image_base64:
            try:
                img_bytes = _b64.b64decode(body.image_base64)
            except Exception:
                raise HTTPException(status_code=400, detail="image_base64 is not valid base64")
            img_b64 = body.image_base64
            image_path = None       # written below, only if a pipeline needs a file
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide either file_id or image_base64",
            )

        backend = (
            body.backend
            or _infer_backend_from_model(body.model)
            or get_active_backend()
        )
        if backend == "llama_cpp":
            raise HTTPException(
                status_code=400,
                detail=(
                    "llama_cpp backend has no vision pipeline. Use 'ollama' "
                    "or 'transformers' for /v1/vision/analyze."
                ),
            )
        # Vision endpoint always implies a multimodal request, so the
        # resolver picks a vision-capable model regardless of body.model.
        requested_model = _resolve_model_for_request(body.model, has_images=True, backend=backend)

        # ── Ollama path: proxy as a multimodal chat completion ──────────
        if backend == "ollama":
            ollama_messages = [{
                "role": "user",
                "content": body.prompt,
                "images": [img_b64],
            }]
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: _proxy_ollama_chat(
                        ollama_messages, requested_model, 0.1,
                        body.max_tokens, None, 600,
                    ),
                )
                content = result["choices"][0]["message"]["content"]
                return {
                    "object": "vision.analysis",
                    "analysis": content,
                    "model": requested_model,
                    "x_backend": "ollama",
                }
            except (RuntimeError, ConnectionError) as e:
                _log.error("Ollama vision proxy failed: %s", e)
                raise HTTPException(status_code=502, detail=str(e))

        # ── Transformers path: resolve a real model_path before loading ─
        # Priority: explicit body.model → already-cached vision pipeline →
        # registry lookup. We refuse to call pipeline.load("") because that
        # surfaces as a confusing "Repo id ''" error from HuggingFace.
        loaded = svc.get_loaded_pipelines()
        already_cached = "image-text-to-text" in loaded

        model_path = ""
        if body.model:
            model_path = MODELS.get(body.model, body.model)
        elif not already_cached:
            # Nothing is cached and the caller didn't tell us what to load —
            # try the active model name as a registry lookup.
            active = get_active_model_name()
            if active and active in MODELS:
                model_path = MODELS[active]

        if not already_cached and not model_path:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No vision model loaded. Either (a) load a multimodal model "
                    "via the Control Center on the vision pipeline, (b) include "
                    "`model` in the request body (directory name in models/ or "
                    "HF repo id), or (c) switch the API server to the Ollama "
                    "backend with a multimodal Ollama model installed."
                ),
            )

        # An inline image needs a file for the pipeline. Written only now
        # (the Ollama and refusal paths above never used it) and removed
        # afterwards: it used to stay in the temp folder, one user image
        # per call, outside everything the purge clears.
        tmp_image = None
        if image_path is None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            tmp.write(img_bytes)
            tmp.close()
            image_path = tmp_image = tmp.name
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "image-text-to-text",
                model_path=model_path,
                kwargs={
                    "image_path": image_path,
                    "prompt": body.prompt,
                    "max_tokens": body.max_tokens,
                },
                store_output=False,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {
                "object": "vision.analysis",
                "analysis": result.content,
                "model": result.metadata.get("model", body.model or "vision"),
                "x_backend": result.backend or "transformers",
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("Vision pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"Vision pipeline failed: {e}")
        finally:
            if tmp_image:
                try:
                    os.unlink(tmp_image)
                except OSError:
                    pass

    # ─── Audio TTS ───────────────────────────────────────────────────────

    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request, body: AudioSpeechRequest):
        """Generate speech from text (TTS)."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "text-to-audio",
                model_path=body.model or "",
                kwargs={"text": body.text[:5000]},
                store_output=True,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            file_id = result.metadata.get("file_id")
            return {
                "object": "audio.speech",
                "file_id": file_id,
                "content_type": "audio/wav",
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("TTS pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"TTS pipeline failed: {e}")

    # ─── Audio STT ───────────────────────────────────────────────────────

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request,
                                   body: AudioTranscriptionRequest = None):
        """Transcribe audio to text (STT). Accepts file_id."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        if body is None:
            raise HTTPException(status_code=400, detail="Provide a JSON body with file_id")

        from core.services import get_service
        svc = get_service()

        audio_path = svc.file_manager.get_file_path(body.file_id)
        if audio_path is None:
            raise HTTPException(status_code=404, detail="Audio file not found")

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "automatic-speech-recognition",
                kwargs={"audio_path": audio_path},
                store_output=False,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {"object": "transcription", "text": result.content}
        except HTTPException:
            raise
        except Exception as e:
            _log.error("STT pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"STT pipeline failed: {e}")

    # ─── Music Generation ────────────────────────────────────────────────

    @app.post("/v1/audio/music")
    async def music_generation(request: Request, body: MusicGenerationRequest):
        """Generate music from a text description."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "text-to-music",
                kwargs={
                    "prompt": body.prompt[:1000],
                    "duration_seconds": body.duration_seconds,
                },
                store_output=True,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {
                "object": "audio.music",
                "file_id": result.metadata.get("file_id"),
                "duration_seconds": body.duration_seconds,
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("Music pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"Music pipeline failed: {e}")

    # ─── Image Editing ───────────────────────────────────────────────────

    @app.post("/v1/images/edits")
    async def image_edits(request: Request, body: ImageEditRequest):
        """Edit an image (img2img, inpaint, upscale)."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        image_path = svc.file_manager.get_file_path(body.file_id)
        if image_path is None:
            raise HTTPException(status_code=404, detail="Source image not found")

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "image-to-image",
                kwargs={
                    "image_path": image_path,
                    "prompt": body.prompt[:2000],
                    "strength": body.strength,
                    "num_steps": body.num_steps,
                },
                store_output=True,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {
                "object": "image.edit",
                "file_id": result.metadata.get("file_id"),
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("Image edit pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"Image edit pipeline failed: {e}")

    # ─── Video Generation ────────────────────────────────────────────────

    @app.post("/v1/video/generations")
    async def video_generations(request: Request, body: VideoGenerationRequest):
        """Generate a video from a text prompt."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "text-to-video",
                kwargs={
                    "prompt": body.prompt[:2000],
                    "num_frames": body.num_frames,
                    "fps": body.fps,
                },
                store_output=True,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {
                "object": "video.generation",
                "file_id": result.metadata.get("file_id"),
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("Video pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"Video pipeline failed: {e}")

    # ─── 3D Generation ───────────────────────────────────────────────────

    @app.post("/v1/3d/generations")
    async def shape_3d_generations(request: Request,
                                   body: Shape3DGenerationRequest):
        """Generate a 3D mesh from a text prompt."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "shap-e",
                kwargs={
                    "prompt": body.prompt[:1000],
                    "num_steps": body.num_steps,
                },
                store_output=True,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {
                "object": "3d.generation",
                "file_id": result.metadata.get("file_id"),
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("3D pipeline error: %s", e)
            raise HTTPException(status_code=500, detail=f"3D pipeline failed: {e}")

    @app.post("/v1/voice/chat")
    async def voice_chat(request: Request,
                         body: VoiceAssistantRequest):
        """Send text to Artifex Voice Assistant and get a spoken response."""
        if not _check_auth(request):
            raise HTTPException(status_code=401, detail="Invalid API key")

        from core.services import get_service
        svc = get_service()

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, lambda: svc.run_pipeline(
                "voice-assistant",
                kwargs={
                    "text": body.text[:2000],
                    "max_tokens": body.max_tokens,
                    "temperature": body.temperature,
                    "play_audio": body.play_audio,
                },
                store_output=True,
            ))

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error)

            return {
                "object": "voice.chat",
                "response_text": result.metadata.get("response_text", ""),
                "user_text": result.metadata.get("user_text", body.text),
                "audio_file_id": result.metadata.get("file_id"),
                "audio_chunks": result.metadata.get("audio_chunks", 0),
            }
        except HTTPException:
            raise
        except Exception as e:
            _log.error("Voice assistant error: %s", e)
            raise HTTPException(status_code=500, detail=f"Voice assistant failed: {e}")

    return app
