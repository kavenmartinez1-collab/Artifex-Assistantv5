"""
Artifex Assistant V5 — Autonomous agent loop.

A UI-agnostic controller that drives the generate → act → observe cycle on its
own, so a local LLM can pursue a goal across many rounds without a human
clicking "Run" each time. Both the Qt GUI (via a QThread) and the CLI drive the
*same* AgentRunner, differing only in their event sink + approval callback.

The loop reuses what already exists:
  - tools.agent_tools.extract_agent_actions / run_agent_action / detect_done
  - core.sandbox.check_policy + the self-modification ratchet (every action)
  - core.sandbox.circuit_breaker.CircuitBreaker (runaway-loop trips)
  - core.sandbox.human_gate.GateState (periodic human checkpoints)
  - auto-commit-on-edit / auto-revert-on-failure (git_commit_edit/revert)

Autonomy is a dial, not a kill-switch for safety: MANUAL prompts on every
action, GUIDED auto-runs only low-risk reads and prompts on writes / MEDIUM+,
FULL_AUTO runs everything policy *allows* without per-action prompts. Policy,
ratchet, circuit breaker, and human gate apply at ALL levels.
"""

import logging
import re
import threading
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

from core.prompts import build_autonomous_prompt
from core.sandbox import (check_policy, RiskLevel, UNTRUSTED_SOURCE_TYPES,
                          UNTRUSTED_GATE_REASON, needs_human_after_untrusted)
from core.sandbox.approvals import ApprovalMemory
from core.sandbox.circuit_breaker import CircuitBreaker
from core.sandbox.human_gate import GateState
from tools.agent_tools import (
    AgentAction, extract_agent_actions, run_agent_action, detect_done,
    MAX_AGENT_ROUNDS, git_commit_edit, git_revert_last, set_cancel_check,
)
from tools.tool_cache import maybe_cache_output, update_session_map

_log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# ENUMS / VALUE TYPES
# ═══════════════════════════════════════════════════════════════════════════

class AutonomyLevel(str, Enum):
    MANUAL = "manual"        # confirm every action (today's behavior)
    GUIDED = "guided"        # auto low-risk reads; confirm writes / MEDIUM+
    FULL_AUTO = "full_auto"  # run everything policy allows, no per-action prompt


AUTONOMY_LEVELS = (AutonomyLevel.MANUAL, AutonomyLevel.GUIDED, AutonomyLevel.FULL_AUTO)


# What one agent round may write: its thinking plus every tool call, and a
# write_file call carries the whole file. The phone/API agent runs use 12288
# (api/agent_api.py). The desktop and CLI agent views used the chat mode's
# 2-4K default (by GPU tier), which a model that thinks first ran out of in
# the middle of a file: llama-server then answers HTTP 500 "Failed to parse
# tool call arguments as JSON" (2026-12-11, Qwen4 writing a game page).
AGENT_REPLY_TOKENS = 12288


def agent_reply_tokens(engine_ctx: int = 0) -> int:
    """Per-round completion budget for an agent view: AGENT_REPLY_TOKENS,
    held to half the loaded window so the input keeps the other half
    (0 = window not known yet; the pre-flight fit still protects the input)."""
    if engine_ctx and engine_ctx > 0:
        return min(AGENT_REPLY_TOKENS, engine_ctx // 2)
    return AGENT_REPLY_TOKENS


def _is_cut_tool_call(error_text: str) -> bool:
    """llama-server refused a reply whose native tool call it could not parse,
    which is what a call cut off by max_tokens looks like."""
    return "failed to parse tool call" in (error_text or "").lower()


class Decision(str, Enum):
    APPROVE = "approve"   # run this action / continue past the pause
    # Run it, and don't ask again this run for actions the same rule covers
    # (core.sandbox.approvals). Hosts that never offer it lose nothing:
    # anywhere it isn't understood it is simply an APPROVE.
    APPROVE_ALWAYS = "approve_always"
    DENY = "deny"         # skip this action, keep going
    STOP = "stop"         # abort the whole run


@dataclass
class AgentEvent:
    """One observable thing that happened, handed to the host's event sink."""
    kind: str
    round: int = 0
    text: str = ""
    action: object = None        # tools.agent_tools.AgentAction
    decision: object = None      # core.sandbox.PolicyDecision
    success: Optional[bool] = None
    output: str = ""
    reason: str = ""
    summary: str = ""
    # assistant_message only: the round's think block (capped, see
    # THINK_KEEP_CHARS), how long it took, and the engine's token counts.
    thinking: str = ""
    think_s: float = 0.0
    stats: Optional[dict] = None


# Chars of one round's think block carried on its assistant_message event, so
# hosts can show "Thought for 12s" after the round. Head and tail are kept.
THINK_KEEP_CHARS = 6000

# Chars of one round's thinking sent back with its turn on a model entry
# with "keep_reasoning" (RunConfig.keep_reasoning_chars). In a Qwen4
# agent bench a typical thought was ~1K chars, the long ones 25-55K; 12K
# (~3K tokens) keeps all of the typical ones and the start + decision of
# the long ones.
KEEP_REASONING_CHARS = 12000


@dataclass
class RunConfig:
    autonomy: AutonomyLevel = AutonomyLevel.GUIDED
    max_rounds: int = MAX_AGENT_ROUNDS
    wall_clock_s: float = 0.0            # 0 = no time limit
    # 8, not 3: writing a tricky script means a few crashing drafts in a row;
    # 3 stopped a run that had just found the root cause (2026-11-28). The
    # count still resets on every successful action.
    max_consecutive_failures: int = 8
    context_window: int = 8192
    max_tokens: int = 2048
    temperature: float = 0.7
    enable_thinking: bool = True
    # Sampler selection for the run. `sampling` (explicit dict) wins over
    # `sampler_preset` (name resolved via core.sampling.get_preset). When a
    # resolved dict carries "temperature", it overrides the field above —
    # presets own the full sampler chain. None/None keeps engine defaults.
    sampler_preset: Optional[str] = None
    sampling: Optional[dict] = None
    # Thinking depth for models whose template exposes it (qwen3.8: low /
    # medium / high / xhigh). None keeps the engine/template default — which
    # on qwen3.8 is xhigh, measured to deliberate past the entire completion
    # budget on some prompts and return zero content, so hosts that drive
    # unattended runs should set "medium" explicitly. Passed to the engine
    # only when its generate_streaming signature accepts it.
    reasoning_effort: Optional[str] = None
    # Last-resort recovery: when a round returns ZERO content (the think
    # block consumed the whole completion budget and the turn was cut off
    # mid-thought), retry that one round with thinking off so the budget
    # goes to content. Never fires while max_tokens is large enough to
    # finish a thought — the real fix for blank rounds is a bigger
    # completion budget, not less reasoning. Set False to let such a round
    # fail instead of trading away the think block.
    empty_round_no_think: bool = True
    # Send each round's thinking back with its assistant turn
    # (reasoning_content), at most this many chars per round (head and tail
    # kept); 0 = drop it. None = ask the engine: KEEP_REASONING_CHARS when
    # its model entry sets "keep_reasoning", else 0. The Qwen3.5+ / LFM3 /
    # Inkling 2 templates render it in place (an agent run is one long tool
    # chain), and Qwen4 / Qwen3.8 render an EMPTY think block on every
    # earlier turn without it. Qwen4-35B-A3B's model card evaluates agents
    # with "reasoning passed back between turns". Old turns are never re-cut, so the prompt cache stays
    # valid; compaction removes them like any other message (the token count
    # includes them).
    keep_reasoning_chars: Optional[int] = None
    always_confirm_types: tuple = ("edit_file", "download")  # GUIDED always asks
    auto_approve_max_risk: str = "LOW"                       # GUIDED auto-runs <= this
    framing: bool = True   # wrap the prompt with the autonomous preamble + GOAL
    # When auto-compaction triggers, ask the MODEL to write the synopsis of
    # the folded-away portion (best continuity — the compact becomes the
    # continued context) instead of heuristic key-point extraction. Costs
    # one bounded generation per compaction; falls back to key points on
    # any failure.
    model_compaction: bool = True
    # Fraction of the REAL input budget (ctx minus the completion
    # reservation, not raw ctx) at which history gets folded into a
    # synopsis. This used to be a flat 0.60 of raw ctx, which on the
    # 73728-ctx split fired at ~44k — the run compacted away two thirds of
    # a window that had been tuned, measured and paid for in VRAM. At 0.85
    # of the budget the fold happens just before the pre-flight trimmer
    # would have to start cutting, which is the last moment it is still
    # lossless-ish. Raise toward 1.0 only if you would rather be
    # hard-trimmed than summarized.
    compact_threshold: float = 0.85
    # After every round that edits Python, import the edited modules and run
    # their related tests (core/verify.py), report only what the edits
    # changed, and revert the round if a module stopped importing. @done is
    # held back (at most `verify_done_retries` times) while the run's edits
    # leave regressions behind.
    auto_verify: bool = True
    verify_done_retries: int = 2
    # Put a map of the workspace's source files and their top-level symbols
    # (core/repo_map.py, ~3.5k tokens) in the system prompt, computed once per
    # run so the prompt prefix stays cacheable.
    repo_map: bool = True
    # core/agent_assist.py: re-run a read-only command after an edit to a file
    # it uses and show how its output changed, diff repeated runs, point a new
    # script at the repo's own code that uses the same names, a stall note
    # after 6 edits of one file, untested edits kept across compaction, and
    # (progress_notes) one line at half / three quarters of the budget.
    # Facts only - no note asks the model for anything.
    assist: bool = True
    progress_notes: bool = True
    # core/scoreboard.py: after every round that changes files, check that
    # changed files still parse as their type and run the check command the
    # model registered (set_check); keep the best-scoring version and hand it
    # in at the end of an unattended run. Off in interactive sessions.
    scoreboard: bool = True
    # "auto": before the loop, the model writes a short step plan
    # (core/agent_plan.py); a plan of 2+ steps runs each step in a FRESH
    # context holding only the goal, the plan and the earlier steps'
    # summaries. One step means a normal run. "off" skips planning.
    plan: str = "off"
    # Best-of-N (core/agent_attempts.py): attempt the goal this many times
    # from the same commit and keep the attempt that passes the automatic
    # checks and that a fresh-context judge prefers. Needs a clean git
    # worktree; 1 = a normal run.
    attempts: int = 1
    # A person is driving the loop as a conversation (the phone, Qt and CLI
    # agent views). The system prompt then carries no GOAL and never changes
    # between turns (follow-ups are plain user turns, so the server keeps its
    # prompt cache); a reply without a tool action hands the turn back to the
    # user instead of being nudged; and pinned notes and the repo map last
    # for the whole session. False is the strict unattended loop the agent
    # bench and scripted runs use.
    interactive: bool = False

    @classmethod
    def default(cls, autonomy: AutonomyLevel = AutonomyLevel.GUIDED) -> "RunConfig":
        try:
            from core.config import MODES
            m = MODES.get("ASSISTANT")
        except Exception:
            m = None
        return cls(
            autonomy=autonomy,
            context_window=getattr(m, "context_window", 8192),
            max_tokens=getattr(m, "max_tokens", 2048),
            temperature=getattr(m, "temperature", 0.7),
            enable_thinking=getattr(m, "enable_thinking", True),
        )


@dataclass
class RunResult:
    status: str            # "done" | "stopped:<reason>"
    rounds: int = 0
    actions_run: int = 0
    summary: str = ""
    history: list = field(default_factory=list)


class GenerationAborted(Exception):
    """Raised inside the token callback to cut off an in-flight generation.

    Without it a stop request is only honored at the round boundary, so a
    stop during a full-budget round leaves the run "running" for minutes
    while the tokens drain (measured 48 s on a 4096-token round). Raising
    from on_token unwinds the engine's SSE read loop; closing that
    connection also makes llama-server abort the generation server-side.
    """


# ═══════════════════════════════════════════════════════════════════════════
# CONTROL (pause / stop, thread-safe — set from the UI thread)
# ═══════════════════════════════════════════════════════════════════════════

class RunControl:
    def __init__(self):
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._msg_lock = threading.Lock()
        self._messages: list[str] = []

    def inject_message(self, text: str):
        """Queue a user follow-up for the loop to pick up at the next round
        boundary. Safe from any thread; the loop drains via drain_messages()."""
        with self._msg_lock:
            self._messages.append(text)

    def drain_messages(self) -> list[str]:
        with self._msg_lock:
            out, self._messages[:] = list(self._messages), []
            return out

    @property
    def has_messages(self) -> bool:
        with self._msg_lock:
            return bool(self._messages)

    def request_stop(self):
        self._stop.set()
        self._pause.clear()  # don't deadlock a paused loop on stop

    def request_pause(self):
        self._pause.set()

    def resume(self):
        self._pause.clear()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    def wait_if_paused(self, poll: float = 0.1):
        while self._pause.is_set() and not self._stop.is_set():
            time.sleep(poll)

    def reset(self):
        self._stop.clear()
        self._pause.clear()
        # A follow-up queued in a run's last round was never drained. Left in
        # the queue it came back in round 1 of the revived run, AFTER the new
        # goal, and read as the newest instruction.
        with self._msg_lock:
            self._messages[:] = []


# ═══════════════════════════════════════════════════════════════════════════
# RUNNER
# ═══════════════════════════════════════════════════════════════════════════

def history_has_assistant(history: list) -> bool:
    """True once a run has produced output — follow-ups continue the loop
    instead of re-planning."""
    return any(m.get("role") == "assistant" for m in history)


# Strata: "request exceeds the context window: prompt (131239 tokens) ...";
# llama-server: "exceed_context_size_error", ..., "n_prompt_tokens": 131239.
_STRATA_OVERFLOW_RE = re.compile(r"exceeds the context window: prompt \((\d+) tokens\)")
_LLAMA_PROMPT_TOKENS_RE = re.compile(r"\"n_prompt_tokens\":\s*(\d+)")


def _overflow_prompt_tokens(error: str) -> int:
    """Prompt size from an engine's context-overflow refusal, else 0."""
    error = error or ""
    m = _STRATA_OVERFLOW_RE.search(error)
    if m is None and "exceed_context_size_error" in error:
        m = _LLAMA_PROMPT_TOKENS_RE.search(error)
    return int(m.group(1)) if m else 0


class AgentRunner:
    """Drives the autonomous loop. Synchronous — run it in whatever thread the
    host provides (a QThread for the GUI, the main thread for the CLI).

    build_system_prompt — () -> str: host builds the normal assistant system
        prompt (with workspace/knowledge/.artifex context); the runner wraps it
        with the autonomous preamble + goal each round.
    emit                — (AgentEvent) -> None: display sink.
    request_approval    — (action, decision, reason) -> Decision: blocking. For
        per-action prompts action/decision are set; for breaker/gate pauses they
        are None and `reason` explains. Return APPROVE/APPROVE_ALWAYS/DENY/STOP,
        or (Decision, "what the user typed"): with DENY the text goes back to
        the model as the reason, with APPROVE on a pause it is queued as the
        user's next message.
    approvals           — ApprovalMemory holding the "always" rules. Pass the
        same one across revivals of a run so they survive follow-ups; default
        is a fresh, empty one per runner.
    """

    # Prompt size the engine reported when it refused a request for
    # overflowing the window (0 = the last failure was something else).
    _overflow_tokens = 0
    # Set when the engine refused a reply whose tool call was cut off.
    _call_cut = False
    # Real-tokens / heuristic ratio. Strata has no /tokenize, so the chars/4
    # estimate can run far under (x1.7-1.9 measured on agent runs, 2026-11-28).
    # Learned from every reply's reported prompt_tokens (_learn_tok_scale) and
    # from an overflow refusal (_recover_overflow); remembered per model for
    # the life of the process, so the next run starts calibrated instead of
    # overflowing once to find out.
    _tok_scale = 1.0
    _TOK_SCALE_BY_MODEL: dict = {}
    # Class defaults for runners built without __init__ (tests); see __init__.
    _compact_hold = 0
    _assist = None
    _score = None
    _last_active = None
    _last_gen_kwargs: dict = {}

    def __init__(self, engine, *, build_system_prompt: Callable[[], str],
                 emit: Optional[Callable[[AgentEvent], None]] = None,
                 request_approval: Optional[Callable] = None,
                 km=None, session_map=None, config: Optional[RunConfig] = None,
                 control: Optional[RunControl] = None,
                 gate: Optional[GateState] = None,
                 breaker: Optional[CircuitBreaker] = None,
                 approvals: Optional[ApprovalMemory] = None):
        self.engine = engine
        self.build_system_prompt = build_system_prompt
        self.emit = emit or (lambda e: None)
        self.request_approval = request_approval or (lambda a, d, r: Decision.APPROVE)
        self.km = km
        self.session_map = session_map
        self.config = config or RunConfig.default()
        self.control = control or RunControl()
        self.gate = gate if gate is not None else GateState()
        self.breaker = breaker if breaker is not None else CircuitBreaker()
        self.approvals = approvals if approvals is not None else ApprovalMemory()
        self._tok_scale = self._TOK_SCALE_BY_MODEL.get(self._model_key(), 1.0)
        self._round = 0
        self._actions_run = 0
        self._t0 = 0.0
        self._gen_error = ""
        self._call_cut = False
        self.goal = ""
        # Set when a round returns zero content: the NEXT generation runs
        # with thinking off. See _generate().
        self._no_think_next = False
        self._verifier = None
        self._done_holds = 0
        self._notes: List[str] = []
        # Files read this run (path -> rounds): pinned after a compaction so
        # the agent does not re-read what it already knows (2026-11-28: a
        # long run read the same 400-line file five times across compactions).
        self._files_read: dict = {}
        # The prompt + generation kwargs of the last successful round: the
        # model synopsis is asked for as the next turn of that exact prompt,
        # so the server's prompt cache covers everything but the request.
        self._last_active: Optional[list] = None
        self._last_gen_kwargs: dict = {}
        # History size below which compaction is not retried after one that
        # saved (almost) nothing (2026-12-01: a failed synopsis + no-op key
        # points were retried every round, ~6.5 min of prefill each on Inkling).
        self._compact_hold = 0
        self._assist = None
        self._repo_map = ""
        # Native tool calling (core.native_agent_tools): the engine entry is
        # marked native_tools and its generate_streaming takes `tools`.
        self._native = self._engine_takes_tools()
        self._last_calls: list = []
        self._native_prompt = None   # ((cwd, goal), text): built once, not per round
        # What the user said mid-run, for hosts and for planned steps (each
        # step starts from a fresh history and would otherwise never see it).
        self._steer_log: List[str] = []
        self._round_thinking = ("", 0.0)   # (text, seconds) of the last round
        self._round_reasoning = ""         # the last round's full think text
        # Web text has entered this run (search / web_read / download): from
        # the next round on FULL_AUTO asks before running code (the rest of
        # the round that fetched it was written before the text came back).
        # See _needs_approval.
        self._untrusted = False
        self._untrusted_next = False
        self._round_stats: dict = {}

    # ── public ──────────────────────────────────────────────────────────────

    def run(self, goal: str, history: list) -> RunResult:
        """Pursue `goal`, mutating `history` in place. Returns a RunResult."""
        if self.config.attempts > 1 and goal and not history_has_assistant(history):
            from core.agent_attempts import run_attempts
            return run_attempts(self, goal, history)
        return self._run_once(goal, history)

    def run_turn(self, text: str, history: list) -> RunResult:
        """One user turn of an interactive session.

        Runs the loop on `text`, then keeps going on anything the user queued
        that the loop never reached (sent during its last round, or after the
        round cap) - those used to be dropped. A turn the user stopped leaves
        its queue alone: the host decides what to do with it.

        The round cap, the circuit breaker and the human gate count per turn;
        notes and "always" approvals belong to the session and are kept.
        """
        while True:
            self.gate = GateState()
            self.breaker = CircuitBreaker()
            result = self.run(text, history)
            if self.control.stop_requested or result.status.startswith("stopped:user"):
                # Said in the transcript, so a replayed conversation shows
                # where it was cut off.
                self.emit(AgentEvent("stopped", reason="interrupted by you",
                                     round=result.rounds))
                return result
            queued = self.control.drain_messages()
            if not queued:
                return result
            for q in queued:
                self._steer_log.append(q)
                self.emit(AgentEvent("user_message", text=q))
            text = "\n\n".join(queued)

    def _run_once(self, goal: str, history: list) -> RunResult:
        if self.config.plan != "off" and goal and not history_has_assistant(history):
            from core.agent_plan import run_planned
            return run_planned(self, goal, history)
        return self._run(goal, history)

    def _run(self, goal: str, history: list, *, keep_state: bool = False,
             max_rounds: Optional[int] = None) -> RunResult:
        """One loop over `history`. keep_state=True (planned steps) keeps the
        run's verifier, notes, repo map and clock across calls."""
        session = self.config.interactive
        if not keep_state:
            self._t0 = time.monotonic()
            self._actions_run = 0
            self._verifier = None
            if not session:
                self._notes = []
                self._files_read = {}
                self._untrusted = self._untrusted_next = False
            # A session builds the map once: rebuilding it per turn would
            # change the system prompt and throw the prompt cache away.
            if not (session and self._repo_map):
                self._repo_map = self._build_repo_map() if self.config.repo_map else ""
            if not (session and self._assist is not None):
                self._assist = self._new_assist()
            else:
                self._safe(self._assist.new_turn)
            self._score = self._new_scoreboard()
        self._round = 0
        self._done_holds = 0
        self.goal = goal or ""
        if goal:
            history.append({"role": "user", "content": goal})
        consecutive_failures = 0
        format_retries = 0
        cut_retries = 0        # replies refused for a cut-off tool call
        acted = False          # an action ran in this turn
        steer_nudged = False   # the one "carry on" nudge after a mid-turn message

        self._max_rounds = max_rounds or self.config.max_rounds
        for rnd in range(1, self._max_rounds + 1):
            self._round = rnd
            self._untrusted = self._untrusted or self._untrusted_next
            if self.control.stop_requested:
                return self._finish("stopped:user", history)
            self.control.wait_if_paused()
            if self._over_wall_clock():
                self.emit(AgentEvent("stopped", reason="time limit", round=rnd))
                return self._finish("stopped:timeout", history)

            # Follow-up messages from the host (phone/GUI) land between
            # rounds as ordinary user turns, so the next generation sees
            # them exactly like mid-task steering in a chat.
            steered = False
            for injected in self.control.drain_messages():
                steered = True
                self._steer_log.append(injected)
                history.append({"role": "user", "content": injected})
                self.emit(AgentEvent("user_message", text=injected, round=rnd))

            self.emit(AgentEvent("round_start", round=rnd))
            self._set_system_prompt(history)
            active = self._active_messages(history)
            resp = self._generate(active)
            if (not resp and self._overflow_tokens
                    and not self.control.stop_requested):
                # The window overflowed although the estimate said it fit:
                # learn by how much, fold the history down and retry the
                # round once instead of ending the run (a revived run would
                # otherwise fail the same way on every follow-up).
                active = self._recover_overflow(history, active)
                if active is not None:
                    resp = self._generate(active)
            if self.control.stop_requested:
                # Mid-generation stop: keep whatever partial text streamed
                # (the prose branch below would misread it as a completed
                # answer and report "done" for a run the user killed).
                if resp:
                    history.append({"role": "assistant", "content": resp})
                    self.emit(AgentEvent("assistant_message", text=resp, round=rnd))
                return self._finish("stopped:user", history)
            if not resp and self._call_cut:
                # llama-server could not read a native tool call's arguments
                # (HTTP 500 "Failed to parse tool call arguments as JSON"):
                # the reply ran out of max_tokens in the middle of a call,
                # typically a write_file carrying a whole file. Nothing ran.
                # Tell the model and let it write the file in parts instead
                # of ending the run.
                if cut_retries < 2:
                    cut_retries += 1
                    self.emit(AgentEvent("format_retry", round=rnd,
                                         reason="tool call cut off before it finished"))
                    history.append({"role": "user", "content": self._cut_call_nudge()})
                    continue
                self.emit(AgentEvent(
                    "error", round=rnd,
                    reason="the model's tool call was cut off before it finished, "
                           "three times running (llama-server could not parse it)"))
            if not resp and self._gen_error:
                # Engine failure, not a model choice — don't report a clean
                # "done" (empty resp with no actions would read as one).
                return self._finish(f"stopped:error:{self._gen_error}", history)
            calls = self._last_calls if self._native else []
            turn = {"role": "assistant", "content": resp}
            kept = self._kept_reasoning()
            if kept:
                turn["reasoning_content"] = kept
            if calls:
                call_ids = [c.get("id") or f"call_{rnd}_{i}" for i, c in enumerate(calls)]
                turn["tool_calls"] = [
                    {"id": call_ids[i], "type": "function",
                     "function": {"name": c.get("name", ""),
                                  "arguments": c.get("arguments") or "{}"}}
                    for i, c in enumerate(calls)]
            history.append(turn)
            if self.km:
                self._safe(lambda: self.km.add_from_ai_response(resp))
            think_text, think_s = self._round_thinking
            if resp.strip() or not calls or think_text:
                self.emit(AgentEvent("assistant_message", text=resp, round=rnd,
                                     thinking=think_text, think_s=think_s,
                                     stats=self._round_stats or None))

            if calls:
                # Each call becomes the AgentAction the text parser would
                # have made (or an error / finish). call_slots keeps the
                # call order so every call gets its own tool result.
                from core.native_agent_tools import call_to_action
                actions, call_slots, done = [], [], None
                for c in calls:
                    act, err, fin = call_to_action(c)
                    if act is not None:
                        call_slots.append(len(actions))
                        actions.append(act)
                    elif fin is not None:
                        done = fin
                        call_slots.append("finish")
                    else:
                        call_slots.append("[tool error] " + err)
                if done is not None and not actions:
                    hold = self._hold_done()
                    if hold:
                        self._native_feedback(history, call_ids, call_slots, [], hold)
                        continue
                    if self.control.has_messages:
                        # The user wrote while this round ran: answer the
                        # finish call and go round again instead of ending.
                        self._native_feedback(history, call_ids, call_slots, [], "")
                        continue
                    self.emit(AgentEvent("done", summary=done, round=rnd))
                    return self._finish("done", history, done)
                if not actions:
                    # Every call was malformed: answer each one and retry.
                    self.emit(AgentEvent("format_retry", round=rnd,
                                         reason="tool call with bad arguments"))
                    self._native_feedback(history, call_ids, call_slots, [], "")
                    continue
            else:
                done = detect_done(resp)
                # On native tools a reply with no call is prose. Its code
                # fences are something the model SHOWS the user, not actions:
                # reading them with the text protocol's parser executed a
                # snippet the model had quoted from a script it was told not
                # to run (agent bench 2026-11-11, script_no_run).
                actions = [] if self._native else extract_agent_actions(resp)
            if done is None and not actions:
                # No actions and no @done. Distinguish "model is finished and
                # says so in prose" from "model TRIED to act but the call was
                # malformed" (e.g. Qwen3.6 <tool_call> repetition collapse,
                # empty fences). The latter gets corrective feedback and
                # another round instead of being misread as a final answer.
                blank = not resp.strip()
                malformed = self._looks_like_failed_tool_attempt(resp, native=self._native)
                if format_retries < 2 and (blank or malformed):
                    format_retries += 1
                    if malformed:
                        # Left in history, a collapsed <tool_call> gets copied
                        # verbatim on the retry: Qwen3.8 repeated the same
                        # broken block twice and the run ended (agent bench
                        # 2026-10-06, task C). Keep the turn, drop the debris.
                        history[-1]["content"] = (
                            "[an unparseable tool call was removed from this turn]")
                    if blank and self.config.empty_round_no_think:
                        # A prose nudge cannot fix a token-budget problem —
                        # the model never reaches the end of its own think
                        # block, so it never reads the nudge at all. Take
                        # thinking away for the retry instead; the whole
                        # completion budget then goes to content.
                        self._no_think_next = True
                    self.emit(AgentEvent(
                        "format_retry", round=rnd,
                        reason=("empty response — retrying without thinking"
                                if self._no_think_next else "empty response")
                               if blank else "malformed tool invocation"))
                    history.append({"role": "user", "content":
                                    self._empty_nudge() if blank
                                    else self._format_nudge(native=self._native)})
                    continue
                if (format_retries < 2 and not session
                        and self._looks_like_stalled_plan(resp)):
                    # "Step 1: find the definition." <end of turn> — a chat
                    # reflex: announce, then wait for the user. Nobody is
                    # listening; push it to act (observed on Qwen3.6, s4).
                    format_retries += 1
                    self.emit(AgentEvent("format_retry", round=rnd,
                                         reason="announced a plan, took no action"))
                    history.append({"role": "user", "content": self._stall_nudge()})
                    continue
                if blank or malformed:
                    # Nudges spent and STILL nothing executable. That is a
                    # FAILED run, not a finished one — falling through to the
                    # prose branch below reported status "done" with a
                    # malformed <tool_call> as the summary, for a goal whose
                    # tools never ran once (observed 2026-09-20: three rounds
                    # of <function=glob> parsed as prose, run recorded "done",
                    # workspace empty).
                    self.emit(AgentEvent(
                        "stopped", round=rnd,
                        reason="model returned no text" if blank
                               else "no parseable tool call after retries"))
                    return self._finish("stopped:no_action", history)
            if not actions:
                hold = self._hold_done()
                if hold:
                    history.append({"role": "user", "content": hold})
                    continue
                if self.control.has_messages:
                    # A message arrived during this round. Ending here would
                    # drop it; the drain at the top of the next round adds it.
                    continue
                if session and steered and acted and done is None and not steer_nudged:
                    # The model answered a mid-task message in prose, which
                    # would hand the turn back with the task half done. Ask
                    # once whether there is work left.
                    steer_nudged = True
                    history.append({"role": "user", "content": self._steer_nudge()})
                    continue
                summary = done if done else resp.strip()
                self.emit(AgentEvent("done", summary=summary, round=rnd))
                return self._finish("done", history, summary)

            # NOTE: a response carrying BOTH actions and @done falls through to
            # the executor below. Returning here (the old behavior) discarded
            # the actions *and* reported success — a run recorded as
            # "done: wrote answer.txt" with no answer.txt on disk. Models that
            # batch their final write with @done in one turn (Qwen3.8 does this
            # routinely) silently lost that write. The deferred @done is
            # honored after the actions run, and only if they all succeeded.
            outputs: List[str] = []
            pending_edits: List[str] = []
            round_edits: List[str] = []
            deferred_done_ok = True

            def flush_outputs():
                # A run that ends mid-round still records what the round's
                # actions returned. The early returns below used to drop it:
                # the edits and failures of the last round were missing from
                # history, so a revived run could not see them (and a native
                # run was left with tool calls that had no results).
                if calls:
                    self._native_feedback(history, call_ids, call_slots, outputs, "")
                elif outputs:
                    history.append({"role": "user", "content":
                                    self._fit_feedback(self._feedback(outputs))})

            for action in actions:
                if self.control.stop_requested:
                    flush_outputs()
                    return self._finish("stopped:user", history)
                self.control.wait_if_paused()

                if action.type == "note":
                    # Not a tool: a fact the model pins for itself. It lives
                    # in this runner's memory and is re-inserted whenever
                    # history gets compacted (see _pin_notes).
                    self._notes.append(action.content)
                    self.emit(AgentEvent("note", text=action.content, round=rnd))
                    outputs.append(f"[note] pinned ({len(self._notes)} notes kept "
                                   "across compaction)")
                    continue
                if action.type in ("set_check", "restore_best"):
                    # Harness tools (core/scoreboard.py). The check command
                    # itself runs through check_policy like any action.
                    self.emit(AgentEvent("action_started", action=action, round=rnd))
                    out = self._score_action(action, rnd)
                    self.emit(AgentEvent("action_result", action=action, success=True,
                                         output=out, round=rnd))
                    outputs.append(f"[{action.type}] `{action.display}`:\n{out}")
                    continue

                decision = check_policy(action.type, action.content)
                self.emit(AgentEvent("action_proposed", action=action,
                                     decision=decision, round=rnd))

                sandbox_approved = False
                # A person said yes to this action (now, or with "always"
                # earlier in the run). Such actions don't spend the human
                # gate's risk budget: the budget exists to make someone look
                # after N risky UNSUPERVISED actions, and in Guided mode it
                # used to trip after four commands the user had approved one
                # by one (run 6024eea3124b: "risk budget exhausted 16/15").
                human_ok = False
                if not decision.allowed:
                    # Outside-sandbox (scope) blocks become approval prompts
                    # when a human is supervising — the protection is the
                    # person in the loop, not the wall. Deny-list hits
                    # ("fs_sandbox") and unattended full-auto runs stay hard.
                    promptable = (
                        decision.matched_rule == "fs_sandbox_scope"
                        and self.config.autonomy != AutonomyLevel.FULL_AUTO
                    )
                    if not promptable:
                        self.emit(AgentEvent("blocked", action=action,
                                             reason=decision.reason, round=rnd))
                        outputs.append(f"[BLOCKED by policy] {action.display}: {decision.reason}")
                        deferred_done_ok = False
                        continue
                    self.emit(AgentEvent("approval_required", action=action,
                                         decision=decision, round=rnd))
                    dec, said = self._ask(action, decision, "")
                    if dec == Decision.STOP:
                        flush_outputs()
                        return self._finish("stopped:user", history)
                    if dec == Decision.DENY:
                        outputs.append(self._denied(action, said, rnd))
                        deferred_done_ok = False
                        continue
                    # "Always" on an out-of-scope prompt approves this one
                    # only: scope widening is not something to remember.
                    sandbox_approved = human_ok = True

                # Circuit breaker — catch runaway loops before executing.
                trip = self.breaker.check_and_trip()
                if trip:
                    self.emit(AgentEvent("breaker_tripped", reason=trip, round=rnd))
                    if not self._pause(f"circuit breaker: {trip}"):
                        flush_outputs()
                        return self._finish("stopped:breaker", history)
                    # reset(), not acknowledge(): acknowledge keeps the
                    # window that tripped, so the very next action tripped
                    # again (100%, then 90%, 80% ...) with a prompt each time.
                    self.breaker.reset()

                if not sandbox_approved and self._needs_approval(action, decision):
                    remembered = self.approvals.covers(action, decision)
                    if remembered:
                        self.emit(AgentEvent(
                            "auto_approved", action=action, decision=decision,
                            reason=f"you approved {remembered} earlier in this run",
                            round=rnd))
                    else:
                        why = (UNTRUSTED_GATE_REASON
                               if self._untrusted_floor_applies(action, decision)
                               else "")
                        self.emit(AgentEvent("approval_required", action=action,
                                             decision=decision, round=rnd,
                                             reason=why))
                        dec, said = self._ask(action, decision, why)
                        if dec == Decision.STOP:
                            flush_outputs()
                            return self._finish("stopped:user", history)
                        if dec == Decision.DENY:
                            outputs.append(self._denied(action, said, rnd))
                            deferred_done_ok = False
                            continue
                        if dec == Decision.APPROVE_ALWAYS:
                            rules = self.approvals.remember(action)
                            self.emit(AgentEvent(
                                "approval_remembered", action=action, round=rnd,
                                text="Won't ask again this run for: "
                                     + "; ".join(rules)))
                    human_ok = True

                self.emit(AgentEvent("action_started", action=action, round=rnd))
                if action.type == "edit_file":
                    self._before_edit(action)
                if self._assist is not None:
                    self._safe(lambda: self._assist.before_action(action))
                # A stop while the command runs ends its whole process tree
                # instead of waiting out the timeout (up to five minutes).
                set_cancel_check(lambda: self.control.stop_requested)
                try:
                    # policy_check=False: this loop already ran check_policy
                    # (blocked/approval handling above) — re-checking inside
                    # run_agent_action would double-count the audit-log and
                    # circuit-breaker hooks for the same action.
                    ok, out = run_agent_action(action, policy_check=False)
                except Exception as e:  # executor blew up — treat as failure
                    ok, out = False, f"ERROR: {e}"
                finally:
                    set_cancel_check(None)
                out = out or ""
                self._actions_run += 1
                acted = True
                if action.type in UNTRUSTED_SOURCE_TYPES:
                    self._untrusted_next = True

                if ok:
                    self.breaker.record_success(action.content)
                    consecutive_failures = 0
                else:
                    self.breaker.record_failure(action.content)
                    consecutive_failures += 1
                    deferred_done_ok = False
                self.gate.record_action(
                    RiskLevel.SAFE if human_ok else decision.risk_level)

                if self.km:
                    self._safe(lambda: self.km.process_tool_result(
                        action.type, action.display, out))
                if self.session_map is not None:
                    self._safe(lambda: update_session_map(
                        self.session_map, action.type, action.display, out))
                revert_note = self._on_action_complete(action, ok, pending_edits)
                if action.type == "edit_file" and ok:
                    round_edits.append(action.content.split("\x00", 1)[0].strip())

                cached = out
                if out:
                    try:
                        cached = maybe_cache_output(
                            action.type, action.display, out,
                            session_map=self.session_map is not None)
                    except Exception:
                        cached = out
                if revert_note:
                    # The model has to be told: it otherwise goes on as if
                    # its edits were still in the files.
                    cached = f"{cached}\n\n{revert_note}" if cached else revert_note
                assist_note = self._assist_after_action(action, ok, out, rnd)
                if assist_note:
                    cached = f"{cached}\n\n{assist_note}" if cached else assist_note
                self.emit(AgentEvent("action_result", action=action,
                                     success=ok, output=out, round=rnd))
                outputs.append(f"[{action.type}] `{action.display}`:\n{cached}")

                if consecutive_failures >= self.config.max_consecutive_failures:
                    self.emit(AgentEvent("stopped", reason="too many consecutive failures",
                                         round=rnd))
                    flush_outputs()
                    return self._finish("stopped:failures", history)

            if round_edits:
                check = self._verify_round(round_edits, pending_edits)
                if check:
                    outputs.append(check)
                    if "IMPORT BROKEN" in check or "REGRESSIONS" in check:
                        deferred_done_ok = False
            outputs.extend(self._score_after_round(rnd))
            outputs.extend(self._assist_after_round(rnd, round_edits))

            # Human gate checkpoint (round interval / action cap / risk budget).
            greason = self.gate.should_gate(rnd)
            if greason:
                self.emit(AgentEvent("gate_pause", reason=greason, round=rnd))
                if not self._pause(f"human gate: {greason}"):
                    flush_outputs()
                    return self._finish("stopped:gate", history)
                self.gate.acknowledge_gate(rnd)

            if calls:
                self._native_feedback(history, call_ids, call_slots, outputs, "")
            else:
                history.append({"role": "user",
                                "content": self._fit_feedback(self._feedback(outputs))})

            # @done arrived alongside the actions we just ran. Honor it only if
            # every action actually succeeded; otherwise drop back into the
            # loop so the model sees the failure in its feedback and can
            # recover, instead of us accepting a success claim it can't back up.
            if done is not None and deferred_done_ok:
                hold = self._hold_done()
                if hold:
                    history[-1]["content"] += "\n\n" + hold
                    continue
                if self.control.has_messages:
                    continue
                self.emit(AgentEvent("done", summary=done, round=rnd))
                return self._finish("done", history, done)

        self.emit(AgentEvent("stopped", reason=f"max rounds ({max_rounds or self.config.max_rounds})",
                             round=self._round))
        return self._finish("stopped:max_rounds", history)

    # ── internals ─────────────────────────────────────────────────────────────

    def _ask(self, action, decision, reason):
        """request_approval, normalized to (Decision, what the user typed)."""
        res = self.request_approval(action, decision, reason)
        if isinstance(res, tuple):
            return res[0], str(res[1] or "").strip() if len(res) > 1 else ""
        return res, ""

    def _denied(self, action, text: str, rnd: int) -> str:
        """The user said no (maybe with a reason). Returns the tool feedback."""
        self.emit(AgentEvent("denied", action=action, reason=text, round=rnd))
        if not text:
            return f"[skipped by user] {action.display}"
        self._steer_log.append(text)
        self.emit(AgentEvent("user_message", text=text, round=rnd))
        return (f"[skipped by user] {action.display}\n"
                f"The user declined it and said: {text}")

    def _pause(self, reason: str) -> bool:
        """Breaker / human-gate pause. False = the user stopped the run. Text
        typed at the pause is queued as their next message."""
        dec, text = self._ask(None, None, reason)
        if dec == Decision.STOP:
            return False
        if text:
            self.control.inject_message(text)
        return True

    def _needs_approval(self, action, decision) -> bool:
        """Whether to pause for human approval before running `action`.

        Autonomy (the dropdown the user picks) is authoritative here — NOT the
        policy engine's `requires_confirmation`, which under the default STRICT
        policy would force a prompt on everything and defeat Guided. Hard denies
        (allowed=False from the ratchet/proc sandbox) never reach this. CRITICAL
        risk stays gated even in FULL_AUTO as a safety floor.
        """
        lvl = self.config.autonomy
        risk = decision.risk_level
        if lvl == AutonomyLevel.FULL_AUTO:
            return (risk == RiskLevel.CRITICAL
                    or self._untrusted_floor_applies(action, decision))
        if lvl == AutonomyLevel.MANUAL:
            return True
        # GUIDED — auto-run low-risk reads; confirm writes / MEDIUM+.
        if action.type in self.config.always_confirm_types:
            return True
        try:
            ceiling = RiskLevel[self.config.auto_approve_max_risk]
        except KeyError:
            ceiling = RiskLevel.LOW
        return risk > ceiling   # RiskLevel is an IntEnum

    def _untrusted_floor_applies(self, action, decision) -> bool:
        """FULL_AUTO's prompt-injection floor: once web text is in the run,
        code it might have asked for needs a person (core.sandbox.policy,
        needs_human_after_untrusted). Other autonomy levels already ask."""
        return (self._untrusted
                and self.config.autonomy == AutonomyLevel.FULL_AUTO
                and decision is not None
                and needs_human_after_untrusted(action.type, decision.risk_level))

    def _set_system_prompt(self, history):
        if self._native:
            # The base prompt documents the @marker protocol at length; a
            # model calling real tools only needs the loop rules, the
            # machine facts and the goal. The host's base prompt is not
            # built at all here (it was built every round and thrown away),
            # and the native prompt is built once per goal, not per round.
            session = self.config.interactive
            key = (os.getcwd(), "" if session else self.goal)
            if self._native_prompt is None or self._native_prompt[0] != key:
                from core.native_agent_tools import build_native_agent_prompt
                from core.prompts import _environment_note
                self._native_prompt = (key, build_native_agent_prompt(
                    self._safe_env_note(_environment_note), key[0], key[1],
                    interactive=session))
            content = self._native_prompt[1]
        else:
            try:
                base = self.build_system_prompt()
            except Exception as e:
                _log.warning("build_system_prompt failed: %s", e)
                base = ""
            if not self.config.framing:
                content = base
            elif self.config.interactive:
                content = build_autonomous_prompt(base, "", repo_map=self._repo_map,
                                                  interactive=True)
            else:
                content = build_autonomous_prompt(base, self.goal, repo_map=self._repo_map)
        content += self._limits_note() + self._scoreboard_note()
        if history and history[0].get("role") == "system":
            history[0]["content"] = content
        else:
            history.insert(0, {"role": "system", "content": content})

    def _limits_note(self) -> str:
        """The run's round (and time) limit, stated once in the system prompt.

        Without it the model cannot plan to a deadline: a planning run
        (2026-12-05, Qwen4 v47p) kept verifying until its 60 rounds ran out
        and never wrote the plan it was asked for. A round counter rides on
        each round's tool feedback (core/agent_assist.py). Facts only.

        Interactive sessions get it too: the round cap counts per turn
        (run_turn), and the counter with the measured ledger is what took a
        160-round bench run from 10/18 to 18/18 (2026-12-06, Qwen4 v53)."""
        if (not self.config.framing or not self.config.progress_notes
                or not self.config.assist):
            return ""
        rounds = getattr(self, "_max_rounds", 0) or self.config.max_rounds
        if not rounds:
            return ""
        what = "each of your turns" if self.config.interactive else "this session"
        note = (f"\n\nLimits: {what} stops after {rounds} rounds (a round is one "
                "reply with its tool calls)")
        if self.config.wall_clock_s:
            note += f" or {self.config.wall_clock_s / 60:.0f} minutes, whichever comes first"
        return note + (". Each round's tool results end with a [PROGRESS] line saying which "
                       "round just finished and which round your next reply will be.")

    def _scoreboard_note(self) -> str:
        """One paragraph in the system prompt when the scoreboard runs."""
        if self._score is None or not self._score.enabled or not self.config.framing:
            return ""
        end = ("restore_best goes back to it." if self.config.interactive else
               "when the run ends, that version is what gets handed in.")
        return ("\n\nScoreboard: after every round that changes files, the harness checks that "
                "each changed file still parses as its file type and runs your check command, "
                "and reports both in a [SCOREBOARD] section. Register the check with set_check "
                "(the project's tests, or a checker script you write that exits 0 only when the "
                "work is right). The harness keeps the best-scoring version of the files; " + end)

    def _engine_ctx(self) -> int:
        try:
            if hasattr(self.engine, "get_context_size"):
                return self.engine.get_context_size() or 0
        except Exception:
            pass
        return 0

    def _active_messages(self, history):
        from core.inference import build_active_messages, ensure_context_fit
        cw = self.config.context_window
        ctx = self._engine_ctx()
        if ctx > 0:
            new_hist, did = self._compact_if_needed(history, ctx, cw)
            if did:
                new_hist = self._pin_notes(new_hist)
            history[:] = new_hist
        # max_tokens turns the input cap into ctx-minus-completion instead of
        # a flat 70% of ctx; without it the agent can never use the top 30%
        # of the loaded window.
        _, active = build_active_messages(history, cw, engine_ctx=ctx,
                                          max_tokens=self.config.max_tokens)
        if ctx > 0:
            # Final pre-flight: the input must fit ctx MINUS the completion
            # reservation (the old 85%-of-ctx cap left no room to generate
            # — 85% input + a full completion budget overflowed the tier),
            # verified against the engine's real tokenizer.
            active, info = ensure_context_fit(
                active, ctx, self.config.max_tokens, cw,
                count_fn=getattr(self.engine, "count_tokens", None),
                scale=self._tok_scale)
            if info["trimmed"]:
                self.emit(AgentEvent(
                    "compacted", round=self._round,
                    reason=f"hard-trimmed to ~{info['est']} tok "
                           f"(budget {info['budget']} of ctx {ctx})"))
        if self._native:
            from core.native_agent_tools import sanitize_tool_pairs
            active = sanitize_tool_pairs(active)
        return active

    def _compact_trigger(self, engine_ctx: int) -> int:
        """Token count at which history gets folded into a synopsis.

        Measured against the REAL input budget (ctx minus the completion
        reservation minus the template margin), not raw ctx: reserving room
        to generate is already accounted for there, so a fraction of raw ctx
        double-counts it and fires far too early.
        """
        from core.inference import context_input_budget
        budget = context_input_budget(engine_ctx, self.config.max_tokens)
        frac = self.config.compact_threshold
        if not (0.0 < frac <= 1.0):
            frac = 0.85
        return int(budget * frac / self._tok_scale)

    def _compact_if_needed(self, history, engine_ctx, context_window,
                           threshold=None):
        """Auto-compact once history reaches compact_threshold of the real
        input budget — model-written synopsis first (the compact becomes the
        continued context), key-point extraction as the fallback.

        `threshold` overrides RunConfig.compact_threshold for one call; it is
        a fraction of the input BUDGET, not of raw ctx (it was the latter
        before 2026-09-20 — see RunConfig.compact_threshold)."""
        from core.inference import _count_tokens, auto_compact_if_needed
        if engine_ctx <= 0 or len(history) <= 4:
            return history, False
        token_count = _count_tokens(history)
        if threshold is None:
            trigger = self._compact_trigger(engine_ctx)
        else:
            from core.inference import context_input_budget
            trigger = int(context_input_budget(
                engine_ctx, self.config.max_tokens) * threshold
                / self._tok_scale)
        if token_count <= trigger:
            return history, False
        if token_count < self._compact_hold:
            return history, False   # last attempt saved nothing; wait for growth
        new_hist, did = self._compact_attempt(history, engine_ctx,
                                              context_window, token_count,
                                              trigger)
        new_count = _count_tokens(new_hist) if did else token_count
        if new_count > token_count * 0.9:
            # Saved under 10%: the pre-flight trimmer keeps the prompt
            # fitting; try again only after the history has grown by a tenth
            # of the trigger instead of paying for another attempt each round.
            self._compact_hold = token_count + max(trigger // 10, 1000)
            _log.info("compaction saved %d tok - next attempt at %d tok",
                      token_count - new_count, self._compact_hold)
        else:
            self._compact_hold = 0
        return new_hist, did

    def _compact_attempt(self, history, engine_ctx, context_window,
                         token_count, trigger):
        from core.inference import _count_tokens, auto_compact_if_needed
        # auto_compact_if_needed() has its OWN trigger — a fraction of raw
        # ctx — and re-checks it. With ours now derived from the input
        # budget the two can disagree, and a history that passed our check
        # but sits under the fallback's 0.60*ctx would compact to nothing
        # at all when the model synopsis fails. Hand it the same absolute
        # trigger, expressed in the fraction-of-raw-ctx it speaks.
        fallback_frac = min(1.0, max(trigger / engine_ctx, 0.01))
        if self.config.model_compaction:
            try:
                compacted = self._model_compact(history, engine_ctx)
            except Exception as e:
                _log.warning("model compaction failed (%s) — key-point fallback", e)
                compacted = None
            if compacted:
                new_count = _count_tokens(compacted)
                _log.info("Model-compacted: %d tok -> %d tok (%d -> %d messages)",
                          token_count, new_count, len(history), len(compacted))
                self.emit(AgentEvent(
                    "compacted", round=self._round,
                    reason=f"model synopsis: {token_count} -> {new_count} tok"))
                return compacted, True
        new_hist, did = auto_compact_if_needed(history, engine_ctx,
                                               context_window,
                                               threshold=fallback_frac)
        # Too few messages to fold returns the history unchanged: that is not
        # a compaction (it used to be reported as "key points: N -> N tok").
        did = did and _count_tokens(new_hist) < token_count
        if did:
            self.emit(AgentEvent(
                "compacted", round=self._round,
                reason=f"key points: {token_count} -> {_count_tokens(new_hist)} tok"))
        return new_hist, did

    def _model_compact(self, history, engine_ctx):
        """Fold the old portion of the session into a model-written synopsis.

        Keeps: system prompt, the pinned first user message (the goal), a
        token-budgeted tail of recent messages. Everything between is
        rendered as a transcript and summarized by the model in one
        bounded generation. Returns the new history, or None to signal
        the caller to fall back to key-point compaction.
        """
        from core.inference import (_count_tokens, context_input_budget,
                                    strip_think_blocks)
        convo = history[1:]
        pinned = convo[0] if convo and convo[0].get("role") == "user" else None
        compressible = convo[1:] if pinned else convo

        # In heuristic tokens: a learned under-count shrinks every share.
        budget = int(context_input_budget(engine_ctx, self.config.max_tokens)
                     / self._tok_scale)
        # Recent tail kept verbatim: newest messages up to ~35% of budget.
        recent = self._keep_tail(compressible, int(budget * 0.35))
        old = compressible[:len(compressible) - len(recent)]
        if not old:
            if all(a is b for a, b in zip(recent, compressible)):
                return None
            # Nothing to summarize, but clipping big outputs made room.
            return [history[0]] + ([pinned] if pinned else []) + recent

        summary = self._synopsis_from_cache()
        if summary:
            return self._with_summary(history, pinned, recent, summary)

        transcript = "\n\n".join(
            f"[{m.get('role', '?')}]\n{m.get('content', '')}" for m in old)
        # The summarization prompt itself must fit: cap the transcript,
        # keeping head and tail (the middle of a huge tool dump is the
        # least load-bearing part).
        cap_chars = max(int(budget * 0.5) * 4, 2000)
        if len(transcript) > cap_chars:
            half = cap_chars // 2
            transcript = (transcript[:half]
                          + "\n\n[... middle omitted for length ...]\n\n"
                          + transcript[-half:])

        prompt = [
            {"role": "system", "content":
                "You compress agent session transcripts. Reply with ONLY the "
                "summary — no preamble, no commentary."},
            {"role": "user", "content":
                "Summarize this earlier portion of an autonomous agent session "
                "so the agent can continue seamlessly from the summary alone. "
                "Preserve: the goal and constraints, decisions made and why, "
                "exact file paths / commands / identifiers touched, key tool "
                "findings (values, line numbers, error messages), current "
                "state, and what remains to be done. For every file that was "
                "read, one line with what it showed. State the current "
                "hypothesis and what has been ruled out. If the transcript "
                "starts with an earlier COMPACTED SUMMARY, carry every fact of "
                "it forward (merge, do not drop). Dense bullet lines."
                + self._assist_synopsis() + "\n\n" + transcript},
        ]

        import inspect
        kwargs = {}
        try:
            params = inspect.signature(self.engine.generate_streaming).parameters
            if "enable_thinking" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                kwargs["enable_thinking"] = False
        except (TypeError, ValueError):
            pass
        parts = []

        def on_tok(t):
            if self.control.stop_requested:
                raise GenerationAborted()
            parts.append(t)

        # 768 tokens dropped findings on long runs (each compaction re-summarized
        # the last summary into the same small space); scale with the window.
        summary_tokens = min(2048, max(768, budget // 40))
        if getattr(self.engine, "_reasoning_always", False):
            # The template cannot switch reasoning off (Inkling 2): the think
            # block, dropped from the reply, comes out of the same budget, and
            # at 1.2K tokens it used them all (2026-12-01: every synopsis empty).
            summary_tokens += 2048
        try:
            resp = self.engine.generate_streaming(
                prompt, max_tokens=summary_tokens, temperature=0.3,
                on_token=on_tok, **kwargs)
        except GenerationAborted:
            return None
        text = resp if isinstance(resp, str) and resp else "".join(parts)
        summary = strip_think_blocks(text).strip()
        if len(summary) < 40:   # empty / degenerate — let key points handle it
            return None
        return self._with_summary(history, pinned, recent, summary)

    # A message that would get less room than this (heuristic tokens) once
    # clipped ends the kept tail instead.
    _TAIL_CLIP_MIN = 500

    @classmethod
    def _keep_tail(cls, msgs, keep_budget):
        """The newest messages kept verbatim after compaction, filling
        keep_budget (heuristic tokens).

        A big text message (a hex dump, a long file read) is clipped to its
        head and tail instead of ending the tail there or filling it alone.
        Ending there kept 1-3 messages and folded the model's recent
        reasoning into the summary (2026-12-05, Qwen4 pockie bench: 34K ->
        4.5K tokens, then it re-derived findings it already had). The newest
        message gets at most half the budget, each older one a quarter, so
        the turns around them fit too.
        """
        from core.inference import _count_tokens
        recent, acc = [], 0
        for msg in reversed(msgs):
            left = keep_budget - acc
            room = min(left, keep_budget // 4 if recent else keep_budget // 2)
            t = _count_tokens([msg])
            content = msg.get("content")
            if t > room and isinstance(content, str):
                other = _count_tokens([{**msg, "content": ""}])
                keep_chars = (room - other) * 4
                if keep_chars >= cls._TAIL_CLIP_MIN * 4:
                    msg = {**msg, "content": cls._clip_middle(content, keep_chars)}
                    t = _count_tokens([msg])
            if t > left and recent:
                break
            recent.append(msg)
            acc += t
            if acc >= keep_budget:
                break
        recent.reverse()
        return recent

    @staticmethod
    def _clip_middle(text, keep_chars):
        """Head and tail of text in about keep_chars, with a marker between."""
        if len(text) <= keep_chars:
            return text
        marker = (f"\n[... {{}} characters cut when the session was compacted; "
                  f"re-run the tool for the full output ...]\n")
        body = max(keep_chars - len(marker) - 8, 0)
        head, tail = body * 2 // 3, body // 3
        cut = len(text) - head - tail
        return text[:head] + marker.format(cut) + (text[-tail:] if tail else "")

    @staticmethod
    def _with_summary(history, pinned, recent, summary):
        result = [history[0]]
        if pinned:
            result.append(pinned)
        result.append({"role": "user", "content":
                       "[EARLIER SESSION — COMPACTED SUMMARY]\n" + summary})
        result.extend(recent)
        return result

    _SYNOPSIS_REQUEST = (
        "[CONTEXT COMPACTION — not a new task] The session above is about to be "
        "replaced by a summary; the newest messages stay visible verbatim. Do "
        "not call tools or take an action. Write the summary now so you can "
        "continue seamlessly from it alone: the goal and constraints, decisions "
        "made and why, exact file paths / commands / identifiers touched, key "
        "tool findings (values, line numbers, error messages), one line per "
        "file read with what it showed, the current hypothesis, what has been "
        "ruled out, and what remains to be done. If an earlier COMPACTED "
        "SUMMARY is above, carry every fact of it forward. Dense bullet lines, "
        "at most about 800 words. Output only the summary.")

    def _synopsis_from_cache(self) -> str:
        """The synopsis written as the next turn of the last prompt sent.

        Same messages, tools and template settings as that round, so the
        server re-reads only the request (a separate transcript prompt is a
        full prefill: ~6.5 min for 37K tokens on Inkling). Returns "" when
        there is no previous round or the reply holds no usable summary; the
        caller then falls back to the transcript prompt."""
        from core.inference import strip_think_blocks
        if not self._last_active:
            return ""
        req = list(self._last_active) + [
            {"role": "user", "content": self._SYNOPSIS_REQUEST + self._assist_synopsis()}]
        parts = []

        def on_tok(t):
            if self.control.stop_requested:
                raise GenerationAborted()
            parts.append(t)

        try:
            resp = self.engine.generate_streaming(
                req, max_tokens=self.config.max_tokens, temperature=0.3,
                on_token=on_tok, **dict(self._last_gen_kwargs))
        except GenerationAborted:
            return ""
        except Exception as e:
            _log.warning("cached synopsis failed (%s) - transcript prompt", e)
            return ""
        text = resp if isinstance(resp, str) and resp else "".join(parts)
        summary = strip_think_blocks(text).strip()
        return summary if len(summary) >= 40 else ""

    # -- run assists (core/agent_assist.py) ----------------------------------

    def _new_assist(self):
        if not self.config.assist:
            return None
        try:
            from core.agent_assist import RunAssist
            return RunAssist(progress=self.config.progress_notes)
        except Exception as e:  # a helper must never break the run
            _log.warning("run assist unavailable: %s", e)
            return None

    def _assist_after_action(self, action, ok, out, rnd) -> str:
        if self._assist is None:
            return ""
        try:
            return self._assist.after_action(action, ok, out, rnd)
        except Exception as e:  # noqa: BLE001
            _log.warning("assist after_action failed: %s", e)
            return ""

    def _assist_rerun(self, action):
        """Re-run one of the model's own earlier commands for the assist:
        the same policy check as any action, outside the breaker's count."""
        decision = check_policy(action.type, action.content)
        if not decision.allowed:
            return False, f"[not re-run: {decision.reason}]"
        self.emit(AgentEvent("auto_rerun", action=action, round=self._round))
        set_cancel_check(lambda: self.control.stop_requested)
        try:
            ok, out = run_agent_action(action, policy_check=False)
        finally:
            set_cancel_check(None)
        self.emit(AgentEvent("auto_rerun_result", action=action, success=ok,
                             output=out or "", round=self._round))
        return ok, out or ""

    # -- scoreboard (core/scoreboard.py) ---------------------------------------

    def _new_scoreboard(self):
        import os
        # Interactive turns measure too, but never write files back at the
        # end of a turn: the user may be working in the same folder.
        if (not self.config.scoreboard
                or os.environ.get("ARTIFEX_SCOREBOARD", "1") == "0"):
            return None
        try:
            from core.scoreboard import Scoreboard
            sb = Scoreboard(os.getcwd(), self._score_run,
                            hand_in=not self.config.interactive)
            return sb if sb.enabled else None
        except Exception as e:  # a helper must never break the run
            _log.warning("scoreboard unavailable: %s", e)
            return None

    def _score_run(self, cmd: str):
        """Run the registered check: same policy check as any action."""
        action = AgentAction("shell", cmd, f"check: {cmd[:72]}")
        decision = check_policy(action.type, action.content)
        if not decision.allowed:
            return False, f"[check not run: {decision.reason}]"
        self.emit(AgentEvent("score_check", action=action, round=self._round))
        set_cancel_check(lambda: self.control.stop_requested)
        try:
            ok, out = run_agent_action(action, policy_check=False)
        except Exception as e:  # noqa: BLE001
            ok, out = False, f"ERROR: {e}"
        finally:
            set_cancel_check(None)
        return ok, out or ""

    def _score_action(self, action, rnd) -> str:
        if self._score is None:
            return "[SCOREBOARD] not available in this run."
        try:
            if action.type == "set_check":
                return self._score.set_check(action.content, rnd)
            return self._score.restore_best(rnd)
        except Exception as e:  # noqa: BLE001
            _log.warning("scoreboard %s failed: %s", action.type, e)
            return f"[SCOREBOARD] {action.type} failed: {e}"

    def _score_after_round(self, rnd) -> List[str]:
        if self._score is None:
            return []
        try:
            notes = self._score.after_round(rnd)
        except Exception as e:  # noqa: BLE001
            _log.warning("scoreboard after_round failed: %s", e)
            return []
        for n in notes:
            self.emit(AgentEvent("scoreboard", text=n, round=rnd))
        return notes

    def _assist_after_round(self, rnd, round_edits) -> List[str]:
        if self._assist is None:
            return []
        used = (time.monotonic() - self._t0) / 60 if getattr(self, "_t0", None) else 0.0
        try:
            notes = self._assist.after_round(
                rnd, round_edits, run=self._assist_rerun, goal=self.goal,
                max_rounds=getattr(self, "_max_rounds", 0) or self.config.max_rounds,
                minutes_used=used,
                minutes_total=self.config.wall_clock_s / 60,
                ledger=self._score_ledger())
        except Exception as e:  # noqa: BLE001
            _log.warning("assist after_round failed: %s", e)
            return []
        for n in notes:
            self.emit(AgentEvent("assist", text=n, round=rnd))
        return notes

    def _score_ledger(self):
        """The scoreboard's measured state for the progress line, or None."""
        if self._score is None:
            return None
        try:
            return self._score.ledger()
        except Exception as e:  # noqa: BLE001
            _log.warning("scoreboard ledger failed: %s", e)
            return None

    def _assist_synopsis(self) -> str:
        if self._assist is None:
            return ""
        try:
            return self._assist.synopsis_note()
        except Exception:  # noqa: BLE001
            return ""

    def _build_repo_map(self) -> str:
        import os
        try:
            from core.repo_map import build_repo_map
            text = build_repo_map(os.getcwd())
        except Exception as e:  # a map is a nicety; never fail the run
            _log.warning("repo map failed: %s", e)
            return ""
        if text:
            self.emit(AgentEvent("repo_map", text=f"repo map: {len(text)} chars"))
        return text

    _NOTES_HEADER = "[PINNED NOTES — written by you earlier in this run]"

    _FILES_HEADER = ("[FILES ALREADY READ this run — their content is summarized "
                     "above; re-read only the exact lines you still need]")

    def _pin_notes(self, history):
        """Put the model's @note()s back right after the goal, once, after a
        compaction (the synopsis alone may drop them), followed by the list of
        files already read."""
        measured = ""
        if self._assist is not None:
            try:
                measured = self._assist.pinned_state()
            except Exception as e:  # noqa: BLE001
                _log.warning("assist pinned state failed: %s", e)
        if not self._notes and not self._files_read and not measured:
            return history
        lines = []
        if self._notes:
            lines += [self._NOTES_HEADER] + [f"- {n}" for n in self._notes]
        if self._files_read:
            lines.append(self._FILES_HEADER)
            for path, rounds in list(self._files_read.items())[-60:]:
                lines.append(f"- {path} (round {', '.join(map(str, rounds[-4:]))})")
        if measured:
            lines.append(measured)
        body = "\n".join(lines)
        from core.agent_assist import RunAssist
        out = [m for m in history
               if not str(m.get("content", "")).startswith(
                   (self._NOTES_HEADER, self._FILES_HEADER, RunAssist.PINNED_HEADER))]
        at = 1
        if len(out) > 1 and out[1].get("role") == "user":
            at = 2   # after the pinned goal
        out.insert(at, {"role": "user", "content": body})
        return out

    def _fit_feedback(self, feedback):
        """Pre-append assessment: one round's tool feedback may not eat more
        than half the input budget — a single huge read/cat must not blow
        the window. Head+tail are kept; the marker tells the model how to
        get the rest with a narrower call."""
        ctx = self._engine_ctx()
        if ctx <= 0 or not feedback:
            return feedback
        from core.inference import context_input_budget
        cap_chars = (context_input_budget(ctx, self.config.max_tokens) // 2) * 4
        if len(feedback) <= cap_chars:
            return feedback
        head = feedback[:int(cap_chars * 0.8)]
        tail = feedback[-int(cap_chars * 0.2):]
        note = (f"\n\n[TOOL OUTPUT TRUNCATED: kept {cap_chars} of "
                f"{len(feedback)} chars — the full output exceeds the context "
                f"window. Re-run with a narrower scope (specific file section, "
                f"grep pattern, line range) if you need the omitted middle.]\n\n")
        self.emit(AgentEvent(
            "compacted", round=self._round,
            reason=f"tool feedback truncated {len(feedback)} -> {cap_chars} chars"))
        return head + note + tail

    def _resolved_sampling(self) -> Optional[dict]:
        """Sampler dict for this run: explicit config.sampling > named preset."""
        if self.config.sampling is not None:
            return dict(self.config.sampling)
        if self.config.sampler_preset:
            from core.sampling import get_preset
            return get_preset(self.config.sampler_preset)
        return None

    def _engine_gen_kwargs(self, enable_thinking: Optional[bool] = None) -> dict:
        """Optional generate_streaming kwargs the engine's signature accepts.

        Engines predate the sampling/enable_thinking wiring (and tests use
        minimal fakes), so only pass what the callee can take instead of
        blowing up with TypeError on older signatures.

        enable_thinking overrides the configured value for one call (the
        empty-round recovery turns it off); None keeps the config.
        """
        import inspect
        try:
            params = inspect.signature(self.engine.generate_streaming).parameters
        except (TypeError, ValueError):
            return {}
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD
                         for p in params.values())
        if enable_thinking is None:
            enable_thinking = self.config.enable_thinking
        kwargs = {}
        if has_var_kw or "enable_thinking" in params:
            kwargs["enable_thinking"] = enable_thinking
        samp = self._resolved_sampling()
        if samp is not None and (has_var_kw or "sampling" in params):
            kwargs["sampling"] = samp
        if self.config.reasoning_effort and (has_var_kw or "reasoning_effort" in params):
            kwargs["reasoning_effort"] = self.config.reasoning_effort
        return kwargs

    def _model_key(self) -> str:
        e = self.engine
        return str(getattr(e, "model_name", None) or getattr(e, "name", None)
                   or type(e).__name__)

    def _learn_tok_scale(self, active, prompt_tokens) -> None:
        """Calibrate the chars/4 estimate against the prompt size the engine
        reported for this very request (tool schema and template included, so
        it errs high, which is the safe side). Rises at once when the estimate
        ran under; eases back slowly; never below 1.0 (engines whose estimate
        is fine keep today's behavior) or above 3.0."""
        from core.inference import _count_tokens
        if not isinstance(prompt_tokens, (int, float)) or prompt_tokens <= 0:
            return
        est = _count_tokens(active)
        if est < 2000:   # tiny prompts: fixed overhead dominates the ratio
            return
        measured = prompt_tokens / est
        if measured * 1.05 > self._tok_scale:
            scale = measured * 1.05
        else:
            scale = self._tok_scale * 0.9 + measured * 1.05 * 0.1
        self._tok_scale = min(max(scale, 1.0), 3.0)
        self._TOK_SCALE_BY_MODEL[self._model_key()] = self._tok_scale

    def _recover_overflow(self, history, active):
        """After the engine refused `active` for overflowing the window:
        raise the token scale to what it measured, force a compaction and
        return a rebuilt prompt, or None when nothing could be folded."""
        from core.inference import _count_tokens
        real, self._overflow_tokens = self._overflow_tokens, 0
        est = max(_count_tokens(active), 1)
        # Measured on the whole prompt (tool schema and template included),
        # plus 5% so the retry is not cut to the exact edge again.
        self._tok_scale = min(max(self._tok_scale, real / est * 1.05), 3.0)
        self._TOK_SCALE_BY_MODEL[self._model_key()] = self._tok_scale
        ctx = self._engine_ctx()
        _log.warning("Context overflow: engine counted %d tok, estimate %d "
                     "(x%.2f) — compacting and retrying the round",
                     real, est, self._tok_scale)
        self.emit(AgentEvent(
            "compacted", round=self._round,
            reason=f"context overflow ({real} tok > ctx {ctx}): "
                   f"compacting and retrying"))
        if ctx <= 0:
            return None
        new_hist, did = self._compact_if_needed(
            history, ctx, self.config.context_window, threshold=0.0)
        if did:
            history[:] = self._pin_notes(new_hist)
        # Even without a fold, the scaled pre-flight trims to fit.
        return self._active_messages(history)

    def _kept_reasoning(self) -> str:
        """The last round's thinking as it goes back into history, or "".

        Capped at keep_reasoning_chars with the head and the tail kept: the
        tail is where the model settles on what to do next."""
        cap = self.config.keep_reasoning_chars
        if cap is None:
            # Read per round: a later turn may run on a swapped-in engine.
            cap = (KEEP_REASONING_CHARS
                   if getattr(self.engine, "keep_reasoning", False) is True else 0)
        cap = int(cap or 0)
        text = (self._round_reasoning or "").strip()
        if cap <= 0 or not text:
            return ""
        if len(text) <= cap:
            return text
        mark = "\n[... earlier thinking shortened ...]\n"
        head = cap // 4
        tail = max(cap - head - len(mark), 0)
        return text[:head] + mark + (text[-tail:] if tail else "")

    def _generate(self, active) -> str:
        from core.inference import ThinkFilter
        self._gen_error = ""
        self._overflow_tokens = 0
        self._call_cut = False
        parts: List[str] = []
        think: List[str] = []
        think_t = [0.0, 0.0]     # first / last thinking token (monotonic)
        self._round_thinking = ("", 0.0)
        self._round_reasoning = ""
        self._round_stats = {}
        # Set once the stream is over, so the filter's final flush can hand
        # over the few characters it was still holding after an interrupt
        # (they used to be cut off the partial reply).
        closing = [False]

        def on_resp(t):
            if self.control.stop_requested and not closing[0]:
                raise GenerationAborted()
            parts.append(t)
            self.emit(AgentEvent("assistant_chunk", text=t, round=self._round))

        def on_think(t):
            if self.control.stop_requested and not closing[0]:
                raise GenerationAborted()
            now = time.monotonic()
            if not think_t[0]:
                think_t[0] = now
            think_t[1] = now
            think.append(t)
            self.emit(AgentEvent("thinking_chunk", text=t, round=self._round))

        def keep_thinking():
            text = "".join(think).strip()
            self._round_reasoning = text
            if len(text) > THINK_KEEP_CHARS:
                head = THINK_KEEP_CHARS // 3
                text = (text[:head] + "\n[... thinking shortened ...]\n"
                        + text[-(THINK_KEEP_CHARS - head):])
            self._round_thinking = (
                text, round(think_t[1] - think_t[0], 1) if text else 0.0)

        # One round of recovery after an empty response: thinking off, so
        # the whole completion budget is available for content. Consumed
        # here so it applies to exactly this generation.
        think_on = self.config.enable_thinking and not self._no_think_next
        self._no_think_next = False

        # Engines that emit explicit <think> tags (llama.cpp, ollama) start
        # the stream OUTSIDE a think block; transformers pre-fills <think>.
        # With thinking disabled there is no leading think block either way.
        starts_in_think = (bool(getattr(self.engine, "stream_starts_in_think", True))
                           and think_on)
        tf = ThinkFilter(on_response=on_resp, on_thinking=on_think,
                         starts_in_think=starts_in_think)
        self._last_calls = []
        gen_kwargs = self._engine_gen_kwargs(think_on)
        if self._native:
            from core.native_agent_tools import agent_native_tools
            gen_kwargs["tools"] = agent_native_tools(include_score=self._score is not None)
        try:
            resp = self.engine.generate_streaming(
                active, max_tokens=self.config.max_tokens,
                temperature=self.config.temperature, on_token=tf.feed,
                **gen_kwargs)
        except GenerationAborted:
            # User stop, not a failure: return the partial text so the
            # transcript keeps what was said; the round loop's stop checks
            # prevent any of its actions from running and end the run.
            closing[0] = True
            self._safe(tf.flush)
            keep_thinking()
            return "".join(parts)
        except Exception as e:
            _log.exception("agent_loop generation failed")
            self._gen_error = type(e).__name__
            self._overflow_tokens = _overflow_prompt_tokens(str(e))
            self._call_cut = _is_cut_tool_call(str(e))
            if not self._call_cut:
                # A cut-off tool call is retried (see run()); its multi-KB
                # error body would only alarm the user. Reported if the
                # retries run out.
                self.emit(AgentEvent("error", reason=str(e), round=self._round))
            self._safe(tf.flush)
            return ""
        self._safe(tf.flush)
        keep_thinking()
        self._last_active = list(active)
        self._last_gen_kwargs = dict(gen_kwargs)
        stats = getattr(self.engine, "_last_gen_stats", None) or {}
        if not isinstance(stats, dict):
            stats = {}
        self._round_stats = {
            k: stats[k] for k in ("prompt_tokens", "completion_tokens",
                                  "predicted_per_second")
            if isinstance(stats.get(k), (int, float)) and stats.get(k)}
        self._safe(lambda: self._learn_tok_scale(active, stats.get("prompt_tokens")))
        if self._native:
            self._last_calls = list(stats.get("tool_calls") or [])
        resp = resp if isinstance(resp, str) and resp else "".join(parts)
        self._safe(lambda: self._emit_context(active, resp, stats))
        return resp

    def _context_window(self) -> int:
        """The window this run works in: the engine's, or the run's own
        context_window when that is smaller."""
        ctx, cw = self._engine_ctx(), self.config.context_window or 0
        return min(ctx, cw) if ctx > 0 and cw > 0 else (ctx or cw)

    def _emit_context(self, active, resp, stats) -> None:
        """A "context" event after every round (tool-only rounds too, which
        send no assistant_message): tokens the conversation now holds, the
        window and what is left, for the hosts' context bars. Measured from
        the engine's prompt + reply counts; estimated (chars/4, scaled by
        what this model measured so far) when the engine reports none."""
        from core import context_meter
        used = context_meter.turn_used(stats)
        estimated = used <= 0
        if estimated:
            from core.inference import _count_tokens
            used = int(_count_tokens(active) * self._tok_scale) + len(resp or "") // 4
        window = self._context_window() or int(stats.get("context_window") or 0)
        m = context_meter.measure(used, window)
        self.emit(AgentEvent("context", round=self._round, stats={
            "used": m["used"], "window": m["window"], "left": m["left"],
            "estimated": estimated}))

    def _on_action_complete(self, action, ok, pending_edits):
        """Auto-commit a successful edit; auto-revert this round's edits on a
        failed python/shell run (so a broken test rolls back automatically)."""
        if action.type == "read_file" and ok:
            path = str(action.content or "").split("|", 1)[0].strip().strip('"\'')
            if path:
                rounds = self._files_read.setdefault(path, [])
                if not rounds or rounds[-1] != self._round:
                    rounds.append(self._round)
        if action.type == "edit_file" and ok:
            path = action.content.split("\x00", 1)[0].strip()
            if path:
                cok, msg = git_commit_edit(path, action.display)
                if cok:
                    pending_edits.append(path)
                self.emit(AgentEvent("git", text=msg, round=self._round))
        elif action.type in ("python", "shell") and not ok and pending_edits:
            return self._revert_pending(pending_edits, "the command above failed")
        return ""

    def _revert_pending(self, pending_edits, why: str) -> str:
        """Roll back this round's committed edits, newest first. Returns the
        note for the model: which files were REVERTED and which were not."""
        reverted, kept = [], []
        for path in reversed(pending_edits):
            rok, msg = git_revert_last(path)
            self.emit(AgentEvent("git", text=msg, round=self._round))
            if rok:
                reverted.append(path)
            else:
                kept.append(f"{path} ({msg})")
        pending_edits.clear()
        reverted = list(dict.fromkeys(reverted))
        kept = list(dict.fromkeys(kept))
        parts = []
        if reverted:
            parts.append(
                f"[AUTO-REVERT — automated] Because {why}, this round's edits "
                f"were REVERTED: {', '.join(reverted)}. Those files are back "
                "to what they were before this round. Re-read them before "
                "editing again.")
        if kept:
            parts.append(
                "[AUTO-REVERT — automated] NOT reverted, the edit is still "
                f"in place: {'; '.join(kept)}.")
        return "\n".join(parts)

    # ── automatic checks (core/verify.py) ───────────────────────────────────

    def _get_verifier(self, path: str):
        if not self.config.auto_verify:
            return None
        if self._verifier is None:
            import os
            from core.verify import EditVerifier
            from tools.agent_tools import _PYTHON_BIN, _find_git_root, _get_clean_env
            ap = os.path.abspath(path)
            root = _find_git_root(ap) or os.getcwd()
            self._verifier = EditVerifier(root, _PYTHON_BIN, env=_get_clean_env())
        return self._verifier

    def _before_edit(self, action) -> None:
        path = action.content.split("\x00", 1)[0].strip()
        if not path.endswith(".py"):
            return
        try:
            v = self._get_verifier(path)
            if v is not None:
                v.before_edit(path)
        except Exception as e:  # a check must never break the run
            _log.warning("auto-verify baseline failed: %s", e)

    def _verify_round(self, paths: List[str], pending_edits: List[str]) -> str:
        """Check this round's edits; revert them if a module stopped importing.
        Returns the feedback section ('' when there was nothing to check)."""
        py = [p for p in paths if p.endswith(".py")]
        if not py:
            return ""
        try:
            v = self._get_verifier(py[0])
            if v is None:
                return ""
            rep = v.after_edits(py)
        except Exception as e:
            _log.warning("auto-verify failed: %s", e)
            return ""
        if not rep.ran:
            return ""
        text = rep.render()
        if rep.broken_imports and pending_edits:
            note = self._revert_pending(pending_edits, "they broke the import")
            if note:
                text += "\n" + note + "\nMake the change again correctly."
        self.emit(AgentEvent("verify", text=text, success=rep.clean, round=self._round))
        return ("[AUTO-CHECK — the harness ran these checks after your edits]\n"
                + text)

    def _hold_done(self) -> str:
        """Before accepting @done: re-check every file the run edited. Returns
        a message that sends the model back to work, or '' to accept."""
        if self._score is not None:
            try:
                held = self._score.hold_done()
            except Exception as e:  # noqa: BLE001
                _log.warning("scoreboard hold failed: %s", e)
                held = ""
            if held:
                self.emit(AgentEvent("scoreboard", text=held, round=self._round,
                                     reason="done held back"))
                return held
        v = self._verifier
        if v is None or not v.edited or self._done_holds >= self.config.verify_done_retries:
            return ""
        try:
            rep = v.final_check()
        except Exception as e:
            _log.warning("auto-verify final check failed: %s", e)
            return ""
        if not rep.ran or rep.clean:
            return ""
        self._done_holds += 1
        text = rep.render()
        self.emit(AgentEvent("verify", text=text, success=False, round=self._round,
                             reason="done held back"))
        return ("[AUTO-CHECK — not done yet] Your edits leave these problems:\n"
                + text + "\nFix them. If a failing test checks behaviour the GOAL "
                "deliberately changes, update that test instead. Then emit @done again.")

    @staticmethod
    def _looks_like_failed_tool_attempt(resp: str, native: bool = False) -> bool:
        """Did the model clearly TRY to invoke tooling that didn't parse?

        Signals: a native <tool_call> tag that produced no action (Qwen3.6
        repetition collapse emits bare `<tool_call>` lines), or an opened
        code fence with no body. Plain prose returns False — that is a
        legitimate final answer.
        """
        if not resp:
            return False
        if "<tool_call" in resp or "<|tool_call>" in resp:
            return True
        if native:
            # Native tools: only call debris the server could not parse counts.
            # A code fence or an @marker in prose is text for the user.
            return bool(re.search(r"<function=[A-Za-z_]\w*>|</tool_call>|<parameter=\w+>", resp))
        # Caller only reaches here when ZERO actions parsed — so any fenced
        # tool block in the text is by definition a failed invocation
        # (malformed edit, empty body, unknown structure).
        if re.search(r"```(?:bash|sh|shell|powershell|cmd|python|py|edit)\b", resp):
            return True
        # Same for an @tool( marker on its own line: it was meant to run.
        # Accepting it as prose ended a run as "done" whose final answer was
        # an unparsed '@read_file("core/engine_llama_cpp.py", 60, 85)'
        # (agent bench 2026-10-06, task B, nothing changed).
        if re.search(r"(?m)^\s*@(?:read_file|read_function|grep|glob|find_symbol|"
                     r"find_references|trace_imports|architecture|search|web_read|"
                     r"download|sysinfo|view_image|describe_images|note)\s*\(", resp):
            return True
        return False

    _PLAN_ANNOUNCE_RE = re.compile(
        r"(?im)\b(step\s*[1-9]\s*[:.]|first[,:]|let me |i'?ll (?:start|begin|now|first)"
        r"|i will (?:start|begin|now|first)|next[,:] )",
    )

    @classmethod
    def _looks_like_stalled_plan(cls, resp: str) -> bool:
        """Announce-without-acting: plan language, zero actions, no @done.

        Only consulted in the no-actions/no-done branch, so a false positive
        costs one nudge round (capped), while a false negative silently ends
        the run mid-task as a fake 'done'.
        """
        return bool(resp) and bool(cls._PLAN_ANNOUNCE_RE.search(resp))

    @staticmethod
    def _stall_nudge() -> str:
        return (
            "[STALL — automated] You announced a step but executed nothing, "
            "and this is an autonomous loop — no one can reply. EXECUTE the "
            "step NOW in this turn using a live @tool(...) marker or a "
            "```bash```/```python``` block, or emit @done(\"summary\") if the "
            "GOAL is already complete."
        )

    @staticmethod
    def _steer_nudge() -> str:
        return (
            "[automated] If the task you were working on is not finished, "
            "continue it now with a tool action. If it is finished, or the "
            "user asked you to stop or wait, reply with one short line and no "
            "tool action."
        )

    @staticmethod
    def _empty_nudge() -> str:
        """The round produced zero content tokens.

        On a thinking model that means the completion budget was spent
        inside the reasoning block and the turn ended mid-thought, before
        any answer — measured at exactly max_tokens generated with zero
        content tokens, three rounds running, on qwen3.8-27B.

        The caller has already switched thinking OFF for the retry; this
        text just tells the model why its context looks the way it does.
        """
        return (
            "[EMPTY RESPONSE — automated] Your last turn produced no output "
            "at all: the entire token budget was spent thinking and the turn "
            "was cut off mid-thought. Thinking is DISABLED for this turn — "
            "do not deliberate. Emit the tool call or the answer immediately. "
            'If the GOAL is already complete, emit @done("summary").'
        )

    @staticmethod
    def _cut_call_nudge() -> str:
        """llama-server refused the round: a tool call was cut off mid-way."""
        return (
            "[TOOL CALL CUT OFF - automated] Your last reply ended in the "
            "middle of a tool call, so the call could not be read and nothing "
            "ran. A reply has a fixed length, and a call that carries a whole "
            "large file runs past it. Write large files in parts: call "
            "write_file with the first part (about 150 lines), ending it with "
            "a placeholder line such as <!-- CONTINUE --> or // CONTINUE. Then "
            "call edit_file with old_text set to that placeholder and "
            "new_text set to the next part followed by the placeholder again. "
            "Leave the placeholder out of the last part."
        )

    @staticmethod
    def _format_nudge(native: bool = False) -> str:
        if native:
            return (
                "[FORMAT ERROR - automated] Your last message contained "
                "tool-call text that could not be read as a call, so nothing "
                "ran. Make the call again as a proper tool call (one call per "
                "tool, every required argument filled in). If you are "
                "finished, reply in plain words with no tool-call text."
            )
        return (
            "[FORMAT ERROR — automated] Your last message tried to invoke a "
            "tool but no valid action could be parsed. Use EXACTLY this "
            "syntax, each on its own line:\n"
            '@read_file("path")  @glob("pattern")  @grep("pattern", "path")  '
            '@find_symbol("name")\n'
            "```bash\n<command>\n```  or  ```python\n<code>\n```\n"
            "Do NOT write <tool_call> tags. Retry the intended action now, "
            'or emit @done("summary") if the GOAL is already complete.'
        )

    def _engine_takes_tools(self) -> bool:
        if not getattr(self.engine, "native_tools", False):
            return False
        import inspect
        try:
            params = inspect.signature(self.engine.generate_streaming).parameters
        except (TypeError, ValueError):
            return False
        return "tools" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    @staticmethod
    def _safe_env_note(fn) -> str:
        try:
            return fn()
        except Exception:
            return ""

    def _native_feedback(self, history, call_ids, call_slots, outputs, extra):
        """One tool message per call, in call order, as the template expects.

        outputs holds one entry per executed action (in action order) plus,
        after them, round-level notes such as the edit verifier's report;
        those and `extra` ride on the last tool message.
        """
        n_actions = sum(1 for s in call_slots if isinstance(s, int))
        trailing = list(outputs[n_actions:])
        if extra:
            trailing.append(extra)
        for i, slot in enumerate(call_slots):
            if isinstance(slot, int):
                body = outputs[slot] if slot < len(outputs) else "(not run)"
            elif slot == "finish":
                body = "(finish noted; it takes effect once the other calls succeed)"
            else:
                body = slot
            if i == len(call_slots) - 1 and trailing:
                body += "\n\n" + "\n\n".join(trailing)
            history.append({"role": "tool", "tool_call_id": call_ids[i],
                            "content": self._fit_feedback(body)})

    def _feedback(self, outputs: List[str]) -> str:
        body = "\n\n".join(outputs) if outputs else "(no output)"
        if self.config.framing and self.config.interactive:
            tail = ("Continue the task. When it is finished, tell the user "
                    "briefly what you did, with no tool action.")
        elif self.config.framing:
            tail = ("Continue toward the GOAL. When it is fully done, give a short "
                    'final summary or emit @done("one-line summary").')
        else:
            tail = "Analyze the output above and tell the user what you found, then continue or stop."
        return f"[TOOL OUTPUT — automated command output, not a human message]\n\n{body}\n\n{tail}"

    def _over_wall_clock(self) -> bool:
        return (self.config.wall_clock_s > 0
                and (time.monotonic() - self._t0) >= self.config.wall_clock_s)

    def _finish(self, status: str, history: list, summary: str = "") -> RunResult:
        if self._score is not None:
            # Hand in the best-scoring files. Not after a user stop: whoever
            # stopped the run may want to look at the files as they are.
            sb, self._score = self._score, None
            try:
                note = "" if status == "stopped:user" else sb.finalize()
            except Exception as e:  # noqa: BLE001
                _log.warning("scoreboard finalize failed: %s", e)
                note = ""
            finally:
                sb.close()
            if note:
                self.emit(AgentEvent("scoreboard", text=note, round=self._round,
                                     reason="best version handed in"))
                summary = f"{summary}\n\n{note}" if summary else note
        return RunResult(status=status, rounds=self._round,
                         actions_run=self._actions_run, summary=summary,
                         history=history)

    @staticmethod
    def _safe(fn):
        try:
            fn()
        except Exception:
            pass
