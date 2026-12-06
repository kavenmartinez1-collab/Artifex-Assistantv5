"""
Artifex Assistant V5 — Shared inference utilities.
Backend-agnostic helpers used by all engines: token counting, history
compression, thinking block handling, VRAM pressure management.
"""

import gc
import json
import logging
import re

_log = logging.getLogger(__name__)


# Strings that indicate the model is faking a new conversational turn.
# When any of these appear in the output, generation halts immediately.
STOP_STRINGS = [
    # Colon-separated format (Llama, Mistral, etc.)
    "\nUser:", "\nUSER:", "\nYOU:", "\nuser:", "\nHuman:",
    # ChatML format (Qwen) — role names without colons
    "\nuser\n", "\nUser\n", "\nassistant\n", "\nassistant ",
    # Gemma turn markers
    "\n<end_of_turn>", "<end_of_turn>",
    # Tool output markers
    "\n[TOOL OUTPUT", "\n[tool output",
]


class ThinkFilter:
    """
    Splits streaming model output into thinking and response content.

    Transformers models (Qwen3.5 with enable_thinking=True) start generation
    inside a <think> block — use starts_in_think=True. Ollama wraps thinking
    in explicit <think>...</think> tags in the stream — use starts_in_think=False.

    Usage:
        tf = ThinkFilter(on_response=print, on_thinking=debug_print,
                         starts_in_think=False)  # for Ollama
        engine.generate_streaming(..., on_token=tf.feed)
        tf.flush()  # after streaming completes
    """

    def __init__(self, on_response, on_thinking=None, starts_in_think=True):
        self.on_response = on_response
        self.on_thinking = on_thinking
        self.in_think = starts_in_think
        self.buffer = ""

    def feed(self, text):
        """Process a new chunk of streamed text."""
        self.buffer += text
        self._process()

    def _process(self):
        while True:
            if self.in_think:
                # Check for end-of-thinking: </think> (Qwen) or <channel|> (Gemma 4)
                idx = self.buffer.find("</think>")
                end_len = 8
                if idx == -1:
                    idx = self.buffer.find("<channel|>")
                    end_len = 10
                if idx != -1:
                    if self.on_thinking and idx > 0:
                        self.on_thinking(self.buffer[:idx])
                    self.in_think = False
                    self.buffer = self.buffer[idx + end_len:]
                    continue
                else:
                    if self.on_thinking and len(self.buffer) > 10:
                        self.on_thinking(self.buffer[:-10])
                        self.buffer = self.buffer[-10:]
                    break
            else:
                idx = self.buffer.find("<think>")
                if idx != -1:
                    if idx > 0:
                        self.on_response(self.buffer[:idx])
                    self.in_think = True
                    self.buffer = self.buffer[idx + 7:]
                    continue
                else:
                    if len(self.buffer) > 7:
                        self.on_response(self.buffer[:-7])
                        self.buffer = self.buffer[-7:]
                    break

    def flush(self):
        """Flush remaining buffer. Call after streaming completes."""
        if not self.in_think and self.buffer:
            self.on_response(self.buffer)
        elif self.in_think and self.on_thinking and self.buffer:
            self.on_thinking(self.buffer)
        self.buffer = ""


def strip_think_blocks(text):
    """Remove thinking content from model output.

    Handles two cases:
      1. Matched <think>...</think> pairs — removed completely.
      2. "Started inside a think block" — some models (Qwen3.5) emit the
         opening <think> inside the prompt, so the output begins with raw
         thinking content followed by </think>. We strip up to the FIRST
         </think> ONLY if it's unpaired (appears before any <think>),
         proving we're genuinely in the "started mid-thinking" case.

    The old approach used `re.sub(r"^.*?</think>", ...)` which was
    dangerously broad: if a model hallucinated a stray </think> ANYWHERE
    in its output (e.g. a vision model describing HTML, or a code model
    quoting template syntax), everything before it was silently wiped —
    including real JSON analysis from the vision pipeline.
    """
    # Step 1: strip matched pairs
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Step 2: handle the unpaired-closer case (started mid-thinking).
    # Only strip if the first </think> comes before any <think>, meaning
    # there's no opening tag to pair with — we're definitely mid-think.
    first_close = text.find("</think>")
    if first_close != -1:
        first_open = text.find("<think>")
        if first_open == -1 or first_close < first_open:
            text = text[first_close + 8:]
    return text.strip()


def _truncate_repetition(text, min_phrase_len=80):
    """Detect and truncate when the model is stuck in a verbatim loop.

    A real loop emits the same phrase back-to-back with minimal gap
    between occurrences ("X. X. X. X."), so the gap from one
    occurrence's end to the next's start is much smaller than the
    phrase itself.  Structured output (JSON arrays of similar items,
    markdown tables, equipment schedules) often contains long
    identical boilerplate but with item-specific data interpolated
    between repetitions — those gaps are large, and the old
    "3 occurrences anywhere" check fired spuriously on them, amputating
    real output mid-field at the boundary between items.

    Fires only when 3+ occurrences of an 80+ char phrase appear AND
    each consecutive gap is less than 25% of the phrase length.
    """
    if len(text) < min_phrase_len * 4:
        return text

    for phrase_len in range(min_phrase_len, min(500, len(text) // 3) + 1, 20):
        gap_threshold = phrase_len // 4
        for start in range(0, len(text) - phrase_len * 3):
            phrase = text[start:start + phrase_len]
            # Each search is bounded to where a qualifying copy can START
            # (within gap_threshold of the previous copy's end).  Same
            # verdicts as searching the whole remainder - a first match
            # beyond the gap was rejected anyway - without the whole-text
            # scan per start position that made this quadratic: 3 s on a
            # 40K-char answer, 22 s on 120K, after every generation.
            after_first = start + phrase_len
            second = text.find(phrase, after_first,
                               after_first + gap_threshold + phrase_len)
            if second == -1:
                continue
            # Real loop: phrase ends and immediately the next copy
            # begins (or with very few chars between).  Structured
            # repetition: significant data between copies.
            after_second = second + phrase_len
            third = text.find(phrase, after_second,
                              after_second + gap_threshold + phrase_len)
            if third == -1:
                continue
            return text[:second].rstrip()

    return text


def _clean_response(text, stop_strings=True):
    """Strip thinking blocks, trailing fake user turns, and repetition loops.

    stop_strings=False skips the STOP_STRINGS cut.  That cut is for backends
    that generate from a raw prompt and can run on into a faked next turn;
    a server that applies the chat template's own stop tokens (llama.cpp)
    never does, so there a "\nUser:" line is part of the answer and cutting
    at it loses the rest.
    """
    clean = strip_think_blocks(text)

    for marker in (STOP_STRINGS if stop_strings else ()):
        idx = clean.find(marker)
        if idx != -1:
            clean = clean[:idx]

    clean = _truncate_repetition(clean)

    return clean.rstrip()


def _extract_key_point(msg):
    """Pull the essential content from a message for compression."""
    content = msg["content"]

    if content.startswith("[TOOL OUTPUT") or content.startswith("[TOOL RESULT"):
        lines = [l.strip() for l in content.split("\n") if l.strip()]

        if any("architecture" in l.lower() for l in lines[:3]):
            return "Ran: @architecture() — full project map generated"

        for line in lines:
            if line.startswith("Function:"):
                return f"Read: {line[:120]}"

        for line in lines:
            if "SKELETON VIEW" in line:
                fname = next((l for l in lines if l.startswith("File:")), "")
                return f"Read skeleton: {fname[:100]}" if fname else "Read: skeleton view"

        for line in lines:
            if line.startswith("File:"):
                return f"Read: {line[:120]}"

        for line in lines:
            if line.startswith("Found "):
                return line[:120]

        for line in lines:
            if line.startswith("$") or line.startswith("`"):
                return f"Ran: {line[:80]}"
        return lines[0][:80] if lines else "(tool output)"

    if msg["role"] == "user":
        return content.split("\n")[0].strip()[:100]

    sentences = re.split(r'[.!?\n]', content)
    for s in sentences:
        s = s.strip().lstrip("#*- ")
        if len(s) > 15:
            return s[:100]
    return content[:100]


# Module-level tokenizer reference — set by TransformersEngine.generate_streaming()
# after model load. Enables accurate token counting without changing callers.
_tokenizer = None


def _flatten_for_count(content):
    """Coerce one message's content to countable text.

    Multimodal content is a LIST of parts, not a str.  Feeding that list to
    "\\n".join() raised TypeError, and len() on it returned the PART COUNT —
    so a 400 KB image turn counted as ~0 tokens and no trimming ever fired.
    Text parts contribute their text; each image contributes its own token
    cost via TOKENS_PER_IMAGE, which the caller adds separately.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            out.append(part.get("text", "") or "")
    return "\n".join(out)


def _count_image_parts(messages):
    """Number of image parts across messages (each costs TOKENS_PER_IMAGE)."""
    n = 0
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (isinstance(part, dict)
                    and part.get("type") in ("image_url", "image", "input_image")):
                n += 1
    return n


def _count_tokens(messages, tokenizer=None):
    """Count tokens in messages. Uses actual tokenizer if available, else char/4 fallback.

    Image parts are billed at TOKENS_PER_IMAGE (~1030 measured for a 1024px
    JPEG through the Qwen3.8 mmproj) rather than ignored, so a multimodal turn
    is budgeted at something close to its real prefill cost.
    """
    from core.request_estimator import TOKENS_PER_IMAGE

    image_tokens = _count_image_parts(messages) * TOKENS_PER_IMAGE
    tok = tokenizer or _tokenizer
    if tok is not None:
        text = "\n".join(_message_text_for_count(m) for m in messages)
        return len(tok.encode(text, add_special_tokens=False)) + image_tokens
    return sum(len(_message_text_for_count(m))
               for m in messages) // 4 + image_tokens


def _message_text_for_count(msg):
    """Everything in one message that the model is sent as text.

    Native tool calls put the arguments (whole run_python scripts, whole
    files being written) in tool_calls, not content. Counting content alone
    under-counted a long native agent run by 30%+, so the compaction trigger
    never fired and the prompt overflowed the window (2026-11-04).
    """
    text = _flatten_for_count(msg.get("content"))
    # Thinking sent back with its turn (RunConfig.keep_reasoning_chars) is
    # rendered into the prompt by the chat template, so it costs tokens too.
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        text = reasoning + ("\n" + text if text else "")
    calls = msg.get("tool_calls")
    if not calls:
        return text
    parts = [text] if text else []
    for c in calls:
        fn = (c or {}).get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args) if args is not None else ""
        parts.append(f"{fn.get('name', '')} {args}")
    return "\n".join(parts)


def build_active_messages(history, context_window, max_history_tokens=None,
                          engine_ctx=0, max_tokens=None):
    """Build the active message list for the next generation call.

    Uses max_total_input_tokens as a HARD CAP on everything sent to the model.

    Args:
        history: full history list (system prompt at index 0)
        context_window: max number of recent messages to consider
        max_history_tokens: override for history token cap
        engine_ctx: engine's reported context size in tokens (e.g. 131072).
            When > 0, scales budget and window to use the engine's real
            capacity instead of the profile caps.
        max_tokens: completion budget for the round this is being built for.
            When given (with engine_ctx > 0) the input cap becomes the REAL
            budget — ctx minus the completion reservation minus a
            template margin — instead of a flat 70% of ctx. The flat 70%
            left 30% of a measured, hard-won window permanently unusable:
            on the 73728-ctx split that is 22k tokens the agent could never
            reach no matter what context_window it was handed. Leave it
            None to keep the historical 0.70 behaviour for callers that
            have no completion budget to hand (the Qt GUI, the CLI).

    Returns:
        (updated_history, active_messages)
    """
    from core.config import get_context_profile
    profile = get_context_profile()

    system_tokens = _count_tokens([history[0]])

    if engine_ctx > 0:
        if max_tokens:
            total_cap = context_input_budget(engine_ctx, max_tokens)
        else:
            total_cap = int(engine_ctx * 0.70)
        history_budget = max_history_tokens or max(total_cap - system_tokens, 200)
        # NOTE: context_window arrives as a TOKEN count from some callers and
        # a MESSAGE count from others; here it is only ever a message count.
        # The min/max collapses a token-valued argument to the 200-message
        # ceiling, which is the intended behaviour — the real token bound is
        # history_budget below.
        context_window = min(max(history_budget // 500, context_window), 200)
    else:
        total_cap = profile.max_total_input_tokens
        history_budget = max_history_tokens or max(total_cap - system_tokens, 200)
        if max_history_tokens is None:
            history_budget = min(history_budget, profile.max_history_tokens)

    active = [history[0]] + history[1:][-context_window:]

    history_msgs = active[1:]
    if _count_tokens(history_msgs) <= history_budget:
        return list(history), active

    compressed = compress_history(history, context_window)

    if max_tokens:
        # Fill the budget. The halving ladder below lands on whatever
        # power-of-two slice happens to fit, which throws away everything
        # between that slice and the budget: measured on a 240-message
        # history at ctx 73728, raising the cap from 51.6k to 67.3k bought
        # exactly ZERO extra history, because both budgets cleared the same
        # 100-message rung. Walking back message by message spends what the
        # cap actually grants. Only on the max_tokens path — the ladder is
        # mirrored by webgpu/src/chat/context.ts and pinned by golden
        # fixtures, and that port has no completion budget to reason about.
        active = _fill_to_budget(compressed, history_budget)
        return compressed, active

    for shrink in (context_window // 2, context_window // 4, 2):
        active = [compressed[0]] + compressed[1:][-max(shrink, 2):]
        if _count_tokens(active[1:]) <= history_budget:
            return compressed, active

    active = [compressed[0]] + compressed[1:][-2:]
    return compressed, active


def _fill_to_budget(compressed, history_budget):
    """Newest-first fill of `history_budget` tokens from a compressed history.

    compress_history() puts the system prompt at [0] and — when it fired —
    the pinned goal and the key-point summary immediately after. Those lead
    messages are what make the tail intelligible, so they are taken first and
    kept even if they alone blow the budget (the pre-flight trimmer is the
    backstop for that case). Everything after them is added newest-first
    until the next message would not fit.

    Always returns at least the lead plus the two most recent messages, so a
    single enormous tool result can never reduce the active set to nothing.
    """
    system = compressed[:1]
    rest = compressed[1:]
    if not rest:
        return list(compressed)

    # Lead = pinned goal (first user message) + key-point summary, whichever
    # of them compress_history actually emitted.
    lead_n = 0
    if rest and rest[0].get("role") == "user":
        lead_n = 1
        if (len(rest) > 1 and rest[1].get("role") == "user"
                and str(rest[1].get("content", "")).startswith(
                    "[EARLIER CONVERSATION")):
            lead_n = 2
    lead, tail = rest[:lead_n], rest[lead_n:]

    used = _count_tokens(lead)
    kept = []
    for msg in reversed(tail):
        cost = _count_tokens([msg])
        if used + cost > history_budget and kept:
            break
        kept.append(msg)
        used += cost
    kept.reverse()

    if len(kept) < 2:
        kept = tail[-2:] if len(tail) >= 2 else list(tail)
    return system + lead + kept


def context_input_budget(engine_ctx, max_tokens, floor_frac=0.25):
    """Input-token budget that leaves room to actually GENERATE.

    The old callers capped input at 85% of ctx — but 85% input plus a
    12k-token completion overflows a 32k tier, and this hybrid model
    cannot context-shift (DeltaNet recurrence can't evict), so overflow
    is a hard failure, not a graceful slide.  Budget = ctx minus the
    completion reservation minus a template/special-token margin.

    floor_frac keeps a degenerate budget (huge max_tokens on a small
    tier) from starving the prompt entirely — generation room is then
    implicitly reduced instead.
    """
    if engine_ctx <= 0:
        return 0
    margin = max(512, engine_ctx // 32)
    budget = engine_ctx - int(max_tokens or 0) - margin
    return max(budget, int(engine_ctx * floor_frac))


def ensure_context_fit(messages, engine_ctx, max_tokens, context_window=15,
                       count_fn=None, scale=1.0):
    """Pre-flight context assessment: guarantee messages + generation fit.

    Runs BEFORE a generation round so an oversized tool result or pasted
    document is caught while we can still act, instead of overflowing the
    engine mid-prefill.  Escalates: (1) compact old messages into key
    points, (2) hard-trim to the budget, (3) verify with the engine's
    REAL tokenizer when available and re-trim scaled by the observed
    chars/4 underestimate (dense text/code counts ~20-30% high).

    Args:
        messages: full message list (system prompt first).  Not mutated.
        engine_ctx: loaded engine context size in tokens.
        max_tokens: completion budget to reserve.
        context_window: recent-message window for compaction.
        count_fn: optional exact counter, e.g. engine.count_tokens
            (llama-server /tokenize).  One call per invocation, only
            when the heuristic already passed — cheap.
        scale: observed real-tokens / heuristic ratio (>= 1.0). The input
            is trimmed until heuristic * scale fits the budget.

    Returns:
        (messages, info) where info = {"budget", "est", "compacted",
        "trimmed"} — est is the final heuristic token count.
    """
    info = {"budget": 0, "est": 0, "compacted": False, "trimmed": False}
    if engine_ctx <= 0 or not messages:
        return messages, info
    budget = context_input_budget(engine_ctx, max_tokens)
    info["budget"] = budget

    est = _count_tokens(messages)
    if est > budget and len(messages) > 4:
        scaled_window = min(max(budget // 500, context_window), 200)
        compacted = compress_history(messages, scaled_window)
        if len(compacted) < len(messages):
            _log.info("Pre-flight compact: %d tok -> %d tok (%d -> %d messages)",
                      est, _count_tokens(compacted), len(messages), len(compacted))
            messages = compacted
            info["compacted"] = True
        est = _count_tokens(messages)

    if est > budget:
        messages = trim_messages_to_context(messages, budget)
        info["trimmed"] = True
        est = _count_tokens(messages)

    # Exact verification: chars/4 UNDER-counts dense text, so a "fitting"
    # estimate can still overflow the real tokenizer. One tokenize call;
    # on overshoot, shrink the heuristic budget by the observed ratio.
    if count_fn is not None:
        text = "\n".join(_message_text_for_count(m) for m in messages)
        try:
            exact = count_fn(text)
        except Exception:
            exact = 0
        if exact and exact > budget:
            adj = max(int(budget * max(est, 1) / exact), 256)
            _log.info("Pre-flight exact count %d > budget %d (heuristic %d) — "
                      "re-trimming to adjusted budget %d", exact, budget, est, adj)
            messages = trim_messages_to_context(messages, adj)
            info["trimmed"] = True
            est = _count_tokens(messages)

    # A server without /tokenize (Strata) leaves count_fn on the same
    # chars/4 guess, so the caller hands in the real/heuristic ratio it
    # learned from an overflow instead.
    if scale > 1.0 and est * scale > budget:
        adj = max(int(budget / scale), 256)
        _log.info("Pre-flight scaled count %d (x%.2f) > budget %d — "
                  "re-trimming to %d", int(est * scale), scale, budget, adj)
        messages = trim_messages_to_context(messages, adj)
        info["trimmed"] = True
        est = _count_tokens(messages)

    info["est"] = est
    return messages, info


def auto_compact_if_needed(messages, engine_ctx, context_window, threshold=0.60):
    """Auto-compact conversation when token count approaches engine context.

    Triggers at threshold (default 60%) of engine_ctx. Compresses old
    messages into key-point summaries while keeping recent ones intact.

    Returns:
        (messages, compacted: bool)
    """
    if engine_ctx <= 0 or len(messages) <= 4:
        return messages, False

    token_count = _count_tokens(messages)
    limit = int(engine_ctx * threshold)

    if token_count <= limit:
        return messages, False

    scaled_window = min(max(limit // 500, context_window), 200)
    compacted = compress_history(messages, scaled_window)
    new_count = _count_tokens(compacted)
    _log.info("Auto-compacted: %d tok -> %d tok (%d -> %d messages)",
              token_count, new_count, len(messages), len(compacted))
    return compacted, True


# ── Hysteresis compaction (chat) ──────────────────────────────────────
# Fold the conversation down to a small fraction of the budget once it
# passes a high-water mark, then leave the prefix alone until it fills
# again. This hybrid model cannot reuse a cached prompt past the first
# changed token, so every compaction (and every per-send slide of a
# message window) means re-reading everything that remains. Compacting
# rarely and far is what keeps long chats fast. Mirrors compactCut() in
# api/static/app.html.
COMPACT_HIGH = 0.80
COMPACT_TARGET = 0.10
COMPACT_MAX_MESSAGES = 160
COMPACT_KEEP_MAX = 20      # verbatim messages kept, so the count trigger bites
COMPACT_TAG = "[EARLIER CONVERSATION — AUTO-COMPACTED SUMMARY]"
# Sent as the next turn of the SAME conversation, so the prompt cache holds
# everything above it and the synopsis costs only its own decode.
COMPACT_REQUEST = (
    "[CONTEXT COMPACTION — not a question from the user] The conversation "
    "above is about to be replaced by a synopsis. Write that synopsis now: a "
    "dense, factual summary of the whole conversation so far, preserving all "
    "names, paths, numbers, code identifiers, decisions, the user's "
    "preferences, and open questions or unfinished tasks. The newest few "
    "messages stay visible verbatim, so spend the detail on the earlier "
    "material. At most about 700 words. Do not call tools. Output only the "
    "synopsis."
)


def _is_compact_summary(msg):
    return (msg.get("role") == "user"
            and isinstance(msg.get("content"), str)
            and msg["content"].startswith("[EARLIER CONVERSATION"))


def plan_compaction(messages, engine_ctx, max_tokens, high=COMPACT_HIGH,
                    target=COMPACT_TARGET, max_messages=COMPACT_MAX_MESSAGES):
    """How many conversation messages to fold, or 0 when not due.

    messages is [system, ...conversation]. Due when the estimate passes
    `high` of context_input_budget() or the conversation passes
    max_messages. The cut keeps the newest messages that fit `target` of the
    budget (at most COMPACT_KEEP_MAX of them), never fewer than the last two (the current turn and the reply
    before it); everything older, earlier synopses included, is folded.
    Returns the count of conversation messages (after the system prompt) to
    replace.
    """
    convo = messages[1:]
    if engine_ctx <= 0 or len(convo) < 4:
        return 0
    budget = context_input_budget(engine_ctx, max_tokens)
    if (_count_tokens(messages) <= budget * high
            and len(convo) <= max_messages):
        return 0
    keep_budget = budget * target
    kept, used = 0, 0
    for msg in reversed(convo):
        if _is_compact_summary(msg):
            break
        cost = _count_tokens([msg])
        if kept >= 2 and (used + cost > keep_budget or kept >= COMPACT_KEEP_MAX):
            break
        kept += 1
        used += cost
    cut = len(convo) - kept
    if cut < 1 or (cut == 1 and _is_compact_summary(convo[0])):
        return 0
    return cut


def extractive_synopsis(head):
    """Model-free fallback synopsis: one key point per message."""
    points = []
    for msg in head:
        if _is_compact_summary(msg):
            points.append(msg["content"].split("\n", 1)[-1].strip())
            continue
        role = "Q" if msg.get("role") == "user" else "A"
        points.append(f"{role}: {_extract_key_point(msg)}")
    return "\n".join(points)


def apply_compaction(messages, cut, synopsis):
    """[system, synopsis, ...the newest messages] with the first `cut`
    conversation messages folded into `synopsis`."""
    return ([messages[0], {"role": "user",
                           "content": f"{COMPACT_TAG}\n{synopsis.strip()}"}]
            + list(messages[1 + cut:]))


def compact_with_engine(messages, cut, engine, enable_thinking=True):
    """Fold the first `cut` conversation messages, summarized by `engine`.

    The request is the conversation as last sent (all but a trailing new
    user turn) plus COMPACT_REQUEST, with the same template settings as a
    normal chat send, so llama-server's prompt cache covers everything but
    the instruction. Falls back to the extractive synopsis on any failure.
    """
    upto = len(messages) - 1 if messages[-1].get("role") == "user" else len(messages)
    synopsis = ""
    try:
        synopsis = engine.generate_streaming(
            list(messages[:upto]) + [{"role": "user", "content": COMPACT_REQUEST}],
            max_tokens=4096, temperature=0.3,
            enable_thinking=enable_thinking) or ""
        synopsis = strip_think_blocks(synopsis).strip()
    except Exception as e:
        _log.warning("Compaction summary failed (%s); using key points", e)
    if not synopsis:
        synopsis = extractive_synopsis(messages[1:1 + cut])
    new = apply_compaction(messages, cut, synopsis)
    _log.info("Compacted: %d tok -> %d tok (%d -> %d messages)",
              _count_tokens(messages), _count_tokens(new),
              len(messages), len(new))
    return new


def compress_history(history, context_window):
    """Compress old messages into key-point summaries.

    Keeps the system prompt (history[0]) and recent messages intact.
    PINS the first user message — the original task request.
    """
    convo = history[1:]
    if len(convo) <= context_window:
        return list(history)

    pinned_msg = convo[0] if convo and convo[0]["role"] == "user" else None
    compressible = convo[1:] if pinned_msg else convo

    keep_count = max(context_window - 1, 1)
    if len(compressible) <= keep_count:
        return list(history)

    old_messages = compressible[:-keep_count]
    recent_messages = compressible[-keep_count:]

    points = []
    for msg in old_messages:
        role = "Q" if msg["role"] == "user" else "A"
        point = _extract_key_point(msg)
        points.append(f"{role}: {point}")

    summary_text = (
        "[EARLIER CONVERSATION — key points]\n"
        + "\n".join(points)
    )

    result = [history[0]]
    if pinned_msg:
        result.append(pinned_msg)
    result.append({"role": "user", "content": summary_text})
    result.extend(recent_messages)
    return result


def trim_messages_to_context(messages, max_input_tokens):
    """Drop oldest middle messages so total tokens fit within a hard budget.

    Keeps: system prompt (first message) + most recent 2 messages.
    Falls back to truncating the last message content if it alone exceeds budget.
    """
    if max_input_tokens <= 0 or len(messages) <= 1:
        return messages

    est = lambda msgs: _count_tokens(msgs)

    if est(messages) <= max_input_tokens:
        return messages

    system = messages[:1]
    middle = list(messages[1:-2]) if len(messages) > 3 else []
    tail = list(messages[-2:]) if len(messages) >= 2 else []

    while middle and est(system + middle + tail) > max_input_tokens:
        middle.pop(0)

    result = system + middle + tail

    if est(result) > max_input_tokens and len(result) >= 2:
        last = dict(result[-1])
        content = last.get("content", "")
        overshoot = est(result) - max_input_tokens
        chars_to_cut = overshoot * 4 + 200
        if chars_to_cut < len(content):
            last["content"] = content[:len(content) - chars_to_cut] + "\n[...trimmed...]"
            result[-1] = last

    return result


# =============================================================================
# VRAM PRESSURE MANAGEMENT
# =============================================================================

def check_vram_pressure(threshold=0.85):
    """Check if VRAM usage exceeds threshold (0.0-1.0).

    Returns:
        (is_pressured, usage_fraction, allocated_gb, total_gb)
    """
    from core.device import gpu_info
    if not gpu_info.is_available:
        return False, 0.0, 0.0, 0.0
    allocated = gpu_info.allocated_gb
    total = gpu_info.total_gb
    fraction = gpu_info.usage_fraction
    return fraction >= threshold, fraction, allocated, total


def vram_pressure_relief(engine, history, context_window, threshold=0.85):
    """If VRAM is above threshold, unload engine, compress history, and GC.

    The model will lazy-reload on the next generate_streaming() call with
    a smaller context (because history was compressed).

    Args:
        engine: BaseEngine instance (or any object with is_loaded/unload)
        history: conversation history list (modified in-place)
        context_window: max messages for compress_history
        threshold: VRAM fraction that triggers relief (default 0.85 = 85%)

    Returns:
        (did_relieve, message) — message describes what happened
    """
    pressured, fraction, alloc_gb, total_gb = check_vram_pressure(threshold)
    if not pressured:
        return False, ""

    if engine.is_loaded():
        engine.unload()

    old_len = len(history)
    compressed = compress_history(history, context_window)
    history.clear()
    history.extend(compressed)
    new_len = len(history)

    gc.collect()
    # torch only matters for the transformers backend; a chat-only install
    # (llama.cpp) runs without it.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    _, post_frac, post_gb, _ = check_vram_pressure(threshold=1.0)

    msg = (
        f"VRAM pressure relief: {alloc_gb:.1f}/{total_gb:.1f} GB ({fraction:.0%}) -> "
        f"{post_gb:.1f} GB ({post_frac:.0%}). "
        f"History: {old_len} -> {new_len} messages. Model will reload on next message."
    )
    return True, msg
