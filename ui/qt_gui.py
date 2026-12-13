"""
Artifex Assistant V5 — PyQt6 main GUI window.
Replaces the FreeSimpleGUI (Tkinter) GUI with a production-grade Qt interface.
Supports full multimodal I/O: text, images, audio, video, 3D, with
proper threading, token batching, and rich inline media display.
"""

import gc
import os
import sys
import threading
import time

# Use the project's get_logger so setup_logging() runs lazily and the
# rotating file handler in logs/artifex.log gets registered. Bare
# logging.getLogger doesn't trigger setup, which is why GUI-side log
# calls were silently dropping into the void.
from core.logging_config import get_logger
_log = get_logger(__name__)

from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit, QPlainTextEdit,
    QTabWidget, QGroupBox, QCheckBox, QSlider, QProgressBar,
    QListWidget, QListWidgetItem, QStatusBar, QFrame, QFileDialog, QMessageBox,
    QSizePolicy, QApplication, QSpinBox, QDoubleSpinBox,
)

from ui.qt_theme import (
    THEMES, get_theme_names, get_active_theme, set_active_theme,
    get_theme, generate_stylesheet, vram_color,
)
from ui.qt_cyber import (
    NeonTitle, HudMeter, StatusLed, add_glow, style_native_titlebar,
    make_app_icon,
)
from ui.qt_widgets import (
    DropZone, ImageViewer, AudioPlayer, VideoPlayer,
    MicrophoneRecorder, ChatView, ChatBubble,
    ThinkFold, ToolRow, ApprovalCard, ComposerEdit, strip_tool_syntax,
)
from ui.qt_workers import (
    GenerationWorker, PipelineWorker, ActionWorker, TokenBatcher,
    BackendSwitchWorker, ResourceMonitor,
)
from ui.gui_logic import (
    parse_max_tokens, restored_messages, history_after_cancel, wait_for_workers,
)
from ui.qt_telemetry_panel import TelemetryPanel

from core.config import (
    MODES, get_active_backend, set_active_backend, get_model_names,
    get_active_model_name, get_active_model_path, set_active_model,
    get_context_profile, get_context_profile_name, set_context_profile,
    get_torch_compile, set_torch_compile, get_turboquant_kv, set_turboquant_kv,
    BASE_DIR,
)
from core.engine_factory import create_engine
from core import context_meter
from core.services import get_service
from core.knowledge import KnowledgeManager
from tools.tool_cache import SessionMap, clear_cache, update_session_map, maybe_cache_output
from tools.agent_tools import get_assistant_tools_prompt, get_tool_output_limit, full_request


# Pipeline mode definitions
_PIPELINE_MODES = [
    "Chat", "Code", "Image Gen", "Image Edit", "Photo Restore", "Vision",
    "3D (ShapE)", "Audio TTS", "Audio STT", "Music Gen", "Video Gen",
    "Voice Assistant",
]

_PIPELINE_MAP = {
    "Chat": "text-generation",
    "Code": "text-generation",
    "Image Gen": "text-to-image",
    "Image Edit": "image-to-image",
    "Photo Restore": "photo-restoration",
    "Vision": "image-text-to-text",
    "3D (ShapE)": "shap-e",
    "Audio TTS": "text-to-audio",
    "Audio STT": "automatic-speech-recognition",
    "Music Gen": "text-to-music",
    "Video Gen": "text-to-video",
    "Voice Assistant": "voice-assistant",
}

_FILE_INPUT_MODES = {"Vision", "Audio STT", "Image Edit", "Photo Restore"}
_PROMPT_MODES = {"Chat", "Code", "Image Gen", "Image Edit", "Vision",
                 "3D (ShapE)", "Audio TTS", "Music Gen", "Video Gen",
                 "Voice Assistant"}

# Spin box widths by digit count. The theme gives inputs 6px side padding
# and a 1px border, and Qt draws its own up/down buttons on top of that, so
# the visible text area is much narrower than the widget — sized too tight,
# the number is what gets clipped.
_SPIN_CHROME = 2 * (6 + 1) + 20   # padding + border + stepper buttons
_SPIN_W2 = _SPIN_CHROME + 34      # "20"
_SPIN_W3 = _SPIN_CHROME + 46      # "100"
_SPIN_W4 = _SPIN_CHROME + 60      # "2048" / "0.30"


_MODEL_GUIDE_HTML = """
<h2>Choosing a model for each pipeline</h2>
<p>Each pipeline mode expects a specific kind of model. Picking the wrong type
(for example, a text LLM for Audio STT, or a TTS voice for Vision) will fail
at load. Below is what works for each mode.</p>

<h3>Chat / Code</h3>
<p><b>Type:</b> Text LLM &mdash; works on either backend.</p>
<ul>
  <li><b>Ollama:</b> any text LLM installed via <code>ollama pull</code></li>
  <li><b>llama.cpp:</b> any GGUF model configured in llama_cpp_config.json</li>
  <li><b>Transformers:</b> any HF causal LM in the models/ directory</li>
</ul>

<h3>Vision</h3>
<p><b>Type:</b> Multimodal vision-language model. Use the
<b>transformers</b> backend.
<i>Image or video files are accepted</i> &mdash; video requires
<code>qwen-vl-utils</code> (<code>pip install 'qwen-vl-utils[decord]'</code>).</p>
<ul>
  <li><code>Qwen/Qwen3-VL-Instruct</code></li>
  <li><code>Qwen/Qwen2.5-VL-7B-Instruct</code></li>
  <li><code>llava-hf/llava-1.5-7b-hf</code></li>
  <li><code>google/gemma-3-4b-it</code> (vision-capable variants)</li>
</ul>

<h3>Image Gen / Image Edit</h3>
<p><b>Type:</b> Diffusion model (Stable Diffusion / FLUX). Use
<b>transformers</b> backend.</p>
<ul>
  <li><code>stabilityai/stable-diffusion-xl-base-1.0</code></li>
  <li><code>runwayml/stable-diffusion-v1-5</code></li>
  <li><code>black-forest-labs/FLUX.1-schnell</code></li>
</ul>

<h3>Photo Restore</h3>
<p><b>Type:</b> Optional diffusion model for the AI-restore stage
(<b>transformers</b> backend). With <b>no model selected</b> the pipeline
still runs: classical clean &rarr; GFPGAN faces (if installed) &rarr;
Real-ESRGAN upscale (auto-downloads, ~64&nbsp;MB).</p>
<p>Recommended img2img model by GPU VRAM:</p>
<ul>
  <li><b>4&nbsp;GB:</b> none &mdash; classical + upscale only</li>
  <li><b>8&nbsp;GB:</b> <code>stable-diffusion-v1-5/stable-diffusion-v1-5</code> (&le;768px)</li>
  <li><b>12&nbsp;GB:</b> <code>stable-diffusion-v1-5/stable-diffusion-v1-5</code></li>
  <li><b>16&nbsp;GB:</b> <code>stabilityai/stable-diffusion-xl-base-1.0</code></li>
  <li><b>24&nbsp;GB:</b> <code>stabilityai/stable-diffusion-xl-base-1.0</code> (fully resident)</li>
  <li><b>32&nbsp;GB:</b> <code>black-forest-labs/FLUX.1-dev</code></li>
</ul>

<h3>3D (ShapE)</h3>
<p><b>Type:</b> Hardcoded to <code>openai/shap-e</code>. No model selection
needed; it downloads on first use.</p>

<h3>Audio TTS (text &rarr; speech)</h3>
<p><b>Type:</b> Text-to-speech model. Examples:</p>
<ul>
  <li><b>Piper</b> ONNX voices (already in your <code>models/piper-voices</code>)</li>
  <li><code>suno/bark-small</code></li>
  <li><code>microsoft/speecht5_tts</code></li>
</ul>

<h3>Audio STT (speech &rarr; text)</h3>
<p><b>Type:</b> Whisper or wav2vec2 ASR model. Use <b>transformers</b> backend.
<i>Audio or video files are accepted</i> &mdash; video audio tracks are auto-extracted.</p>
<ul>
  <li><code>openai/whisper-small</code> (good default, ~500&nbsp;MB)</li>
  <li><code>openai/whisper-base</code> (smaller, faster)</li>
  <li><code>openai/whisper-large-v3</code> (best quality)</li>
  <li><code>Systran/faster-whisper-base.en</code> (CTranslate2-optimized, fast)</li>
</ul>
<p><b>Note:</b> Piper voices and text LLMs <b>cannot</b> transcribe audio.</p>

<h3>Music Gen</h3>
<p><b>Type:</b> MusicGen. Use <b>transformers</b> backend.</p>
<ul>
  <li><code>facebook/musicgen-small</code></li>
  <li><code>facebook/musicgen-medium</code></li>
</ul>

<h3>Video Gen</h3>
<p><b>Type:</b> Text-to-video diffusion. Use <b>transformers</b> backend.</p>
<ul>
  <li><code>THUDM/CogVideoX-2b</code></li>
  <li><code>damo-vilab/text-to-video-ms-1.7b</code></li>
</ul>

<h3>Voice Assistant</h3>
<p>Bundled pipeline: uses <b>faster-whisper</b> for STT and <b>Piper</b> for TTS
internally. The model dropdown here only picks the <i>LLM</i> &mdash; any
text model from the Chat list works.</p>

<hr>
<p style="color:#888"><i>Tip: if a download is required, the model fetches
on first use from Hugging Face. Make sure you have a working internet connection
the first time you run a new pipeline.</i></p>
"""


def _dedupe_actions(actions):
    """Remove duplicate AgentActions by (type, content) identity.

    Preserves first-occurrence order. Needed because the response and
    thinking channels can contain the same tool block when the engine
    folds an empty content field back to thinking, and because some
    models echo the same action twice in a single response.
    """
    seen = set()
    out = []
    for a in actions:
        key = (a.type, a.content)
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out


def _format_perf_summary(result) -> str | None:
    """One-line perf line for the status bar after a non-text pipeline runs.

    Reads `elapsed_s` (set by PipelineWorker) and whatever the pipeline
    happened to populate in `metadata` (steps, fps, num_frames, duration_s,
    width/height, output_tokens). Falls through gracefully when fields are
    absent — even an "image · 4.2s" line is better than no signal at all.
    """
    if result is None:
        return None
    md = getattr(result, "metadata", None) or {}
    elapsed = md.get("elapsed_s")
    if elapsed is None:
        return None

    out = getattr(result, "output_type", "") or "result"
    parts = [out, f"{elapsed:.1f}s"]

    if out == "image":
        w = md.get("width")
        h = md.get("height")
        # Fall back to the PIL Image content if the pipeline didn't
        # stash dimensions in metadata.
        if (w is None or h is None) and result.content is not None:
            try:
                w = result.content.width
                h = result.content.height
            except AttributeError:
                pass
        if w and h:
            parts.append(f"{w}×{h}")
        steps = md.get("num_steps") or md.get("steps")
        if steps and elapsed > 0:
            parts.append(f"{steps} steps · {elapsed/steps:.2f}s/step")
    elif out == "video":
        n = md.get("num_frames")
        fps = md.get("fps")
        if n and fps:
            parts.append(f"{n}f @ {fps}fps")
        elif n:
            parts.append(f"{n} frames")
        if n and elapsed > 0:
            parts.append(f"{elapsed/n:.2f}s/frame")
    elif out == "audio":
        dur = md.get("duration_s") or md.get("duration")
        if dur and elapsed > 0:
            parts.append(f"{dur:.1f}s output ({dur/elapsed:.1f}× rt)")
        words = md.get("word_count")
        if words:
            parts.append(f"{words} words")
    elif out == "mesh":
        steps = md.get("num_steps") or md.get("steps")
        if steps and elapsed > 0:
            parts.append(f"{steps} steps · {elapsed/steps:.2f}s/step")
    elif out == "text":
        toks = md.get("output_tokens") or md.get("token_count")
        if toks and elapsed > 0:
            parts.append(f"{toks} tok · {toks/elapsed:.1f} tok/s")

    return " · ".join(parts)


class AutonomousWorker(QThread):
    """Runs one turn of the AgentRunner loop off the UI thread.

    Translates AgentRunner events into Qt signals, and turns the runner's
    blocking `request_approval` into an `approval_required` signal that the UI
    thread answers via `resolve(decision, text)`.

    `runner` is the conversation's AgentRunner from an earlier turn (None on
    the first one, which makes it); it is kept on `self.runner` for the next.
    """
    # Not named `event`: that is QObject.event(), the virtual Qt calls to
    # deliver every event to this object. Shadowing it with a signal made
    # each delivery fail ("native Qt signal is not callable"), deleteLater's
    # deferred delete included.
    agent_event = pyqtSignal(object)        # core.agent_loop.AgentEvent
    approval_required = pyqtSignal(object)  # dict: {action, decision, reason}
    run_finished = pyqtSignal(object)       # core.agent_loop.RunResult

    def __init__(self, engine, goal, history, *, build_system_prompt,
                 km, session_map, config, control, runner=None):
        super().__init__()
        from core.agent_loop import AgentRunner
        self._goal = goal
        self._history = history
        self.control = control
        self._decision = None
        self._decision_event = threading.Event()
        if runner is None:
            runner = AgentRunner(
                engine, build_system_prompt=build_system_prompt,
                emit=self.agent_event.emit, request_approval=self._request_approval,
                km=km, session_map=session_map, config=config, control=control)
        else:
            # A later turn: same runner (its notes, approvals and steer log
            # carry over), this thread's signals, and whatever engine is
            # loaded now.
            runner.engine = engine
            runner._native = runner._engine_takes_tools()
            runner.build_system_prompt = build_system_prompt
            runner.emit = self.agent_event.emit
            runner.request_approval = self._request_approval
        self.runner = self._runner = runner

    def _request_approval(self, action, decision, reason):
        from core.agent_loop import Decision
        self._decision = None
        self._decision_event.clear()
        self.approval_required.emit(
            {"action": action, "decision": decision, "reason": reason})
        while not self._decision_event.wait(0.1):
            if self.control.stop_requested:
                return Decision.STOP
        return self._decision

    def resolve(self, decision, text: str = ""):
        """Answer the pending prompt. `text` is what the user typed with it:
        the reason for a deny, or their next message at a pause."""
        self._decision = (decision, text) if text else decision
        self._decision_event.set()

    def run(self):
        try:
            if self._runner.config.interactive:
                result = self._runner.run_turn(self._goal, self._history)
            else:
                result = self._runner.run(self._goal, self._history)
        except Exception as e:  # surface, never crash the thread silently
            from core.agent_loop import RunResult
            _log.exception("Autonomous run failed")
            result = RunResult(status=f"error:{e}", summary=str(e))
        self.run_finished.emit(result)


class ArtifexMainWindow(QMainWindow):
    """Main application window for Artifex Assistant V5."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Artifex Assistant V5")
        self.setMinimumSize(1200, 800)
        self.resize(1400, 1050)

        # State
        self.engine = None
        self.messages = [{"role": "system", "content": "You are a helpful AI assistant."}]
        self._busy = False
        self._cancel_event = threading.Event()
        self._current_worker = None
        # Action workers run independently of the generation worker (an
        # action can complete while a new generation is being kicked off
        # by _on_action_output, so they can't share a slot). Storing on
        # `self` is mandatory: a QThread garbage-collected while still
        # running crashes the process with STATUS_STACK_BUFFER_OVERRUN
        # (Windows exit code 0xC0000409) via PyQt6's __fastfail handler.
        self._current_action_worker = None
        self._pending_actions = []
        self._pending_tool_outputs = []
        self._current_bubble = None
        self._output_dir = os.path.join(BASE_DIR, "output")

        # Knowledge & context (matches old GUI)
        self.km = KnowledgeManager()
        self.km.set_workspace(os.getcwd())  # default workspace = launch dir
        self.session_map = SessionMap()
        self._system_info = get_assistant_tools_prompt()

        # Harness ingestion (Agent / Harness Mode) — context absorbed from the
        # workspace's .artifex bundle, injected into the system prompt.
        self._agent_inject_text = ""
        self._agent_inject_on = True
        self._agent_last_report = None

        # Autonomous agent loop state
        self._auto_worker = None
        self._auto_control = None
        self._auto_running = False
        self._auto_armed_full = False  # one-time Full-auto confirmation per session
        # The agent conversation (see "agent conversation" below).
        self._auto_runner = None       # AgentRunner, for the whole conversation
        self._auto_history = None
        self._auto_live = None         # bubble the reply is streaming into
        self._auto_bubble = None       # (bubble, raw text) of this round's reply
        self._auto_row = None          # tool row of the action in flight
        self._auto_card = None         # approval card still waiting
        self._auto_pending = []        # (text, bubble) sent but not read yet
        self._auto_last_text = ""
        self._auto_phase_text = ""
        self._auto_t0 = 0.0
        self._auto_tokens = 0
        self._auto_planned = False
        # Context use per conversation, for the CTX meter: {"used",
        # "window", "estimated"} or None. "chat" = the CHAT tab's history,
        # "agent" = the AGENT tab's conversation (from the agent loop's
        # "context" event after every round).
        self._ctx_use = {"chat": None, "agent": None}
        self._auto_plan_noted = False

        # Backend switch in progress (BackendSwitchWorker): no generation
        # may start until the new backend and its model list are in place.
        self._backend_worker = None
        self._backend_switching = False
        # Workers replaced while their thread was still winding down. A
        # QThread whose last Python reference goes away while it is running
        # aborts the process, so they are parked here until they finish.
        self._retired_workers = []
        self._shutting_down = False

        # Build UI
        self._build_ui()
        self._connect_signals()
        self._setup_resource_timer()
        self._update_mode_visibility()

        # Apply theme
        self._apply_theme()

        # Quit paths that never close the window (Purge calls
        # QApplication.quit()) still stop the workers.
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._shutdown)

    # ═══════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ═══════════════════════════════════════════════════════════════════

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # Main splitter: sidebar | center | thinking panel
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(self._splitter)

        self._build_sidebar()
        self._build_center()
        self._build_thinking_panel()

        self._splitter.setSizes([240, 800, 280])
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setStretchFactor(2, 0)

        # Status bar
        self._build_status_bar()

    def _build_sidebar(self):
        sidebar = QWidget()
        sidebar.setMaximumWidth(280)
        sidebar.setMinimumWidth(200)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # Title
        self._title = NeonTitle()
        layout.addWidget(self._title)

        # Theme selector
        theme_layout = QHBoxLayout()
        theme_layout.addWidget(QLabel("Theme:"))
        self._theme_combo = QComboBox()
        self._theme_combo.addItems(get_theme_names())
        self._theme_combo.setCurrentText(get_active_theme())
        theme_layout.addWidget(self._theme_combo)
        layout.addLayout(theme_layout)

        # Backend group
        backend_group = QGroupBox("BACKEND")
        bg_layout = QVBoxLayout(backend_group)

        be_layout = QHBoxLayout()
        be_layout.addWidget(QLabel("Engine:"))
        self._backend_combo = QComboBox()
        self._backend_combo.addItems(
            ["transformers", "ollama", "llama_cpp", "claude_cli", "webgpu"])
        self._backend_combo.setCurrentText(get_active_backend())
        be_layout.addWidget(self._backend_combo)
        bg_layout.addLayout(be_layout)

        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model:"))
        self._model_combo = QComboBox()
        self._model_combo.addItems(get_model_names())
        model_layout.addWidget(self._model_combo)
        bg_layout.addLayout(model_layout)

        self._ctx_btn = QPushButton(f"CTX: {get_context_profile_name()}")
        self._ctx_btn.setProperty("class", "secondary")
        bg_layout.addWidget(self._ctx_btn)

        self._model_help_btn = QPushButton("Help choose model")
        self._model_help_btn.setProperty("class", "secondary")
        self._model_help_btn.setToolTip(
            "Show which kinds of models work for each pipeline (Chat, Vision, STT, etc.)"
        )
        bg_layout.addWidget(self._model_help_btn)

        self._models_btn = QPushButton("Models...")
        self._models_btn.setProperty("class", "secondary")
        self._models_btn.setToolTip(
            "Every model this PC can reach: ready, found but not configured, or broken"
        )
        bg_layout.addWidget(self._models_btn)

        layout.addWidget(backend_group)

        # Optimizations
        opt_group = QGroupBox("OPTIMIZATIONS")
        opt_layout = QVBoxLayout(opt_group)
        self._torch_compile_cb = QCheckBox("torch.compile()")
        self._torch_compile_cb.setChecked(get_torch_compile())
        opt_layout.addWidget(self._torch_compile_cb)
        self._turboquant_cb = QCheckBox("TurboQuant KV")
        self._turboquant_cb.setChecked(get_turboquant_kv())
        opt_layout.addWidget(self._turboquant_cb)
        layout.addWidget(opt_group)

        # Workspace
        ws_group = QGroupBox("WORKSPACE")
        ws_layout = QVBoxLayout(ws_group)
        self._ws_path = QLineEdit()
        self._ws_path.setPlaceholderText("Workspace directory...")
        ws_layout.addWidget(self._ws_path)
        ws_btn_layout = QHBoxLayout()
        self._ws_set_btn = QPushButton("Set")
        self._ws_scan_btn = QPushButton("Scan")
        ws_btn_layout.addWidget(self._ws_set_btn)
        ws_btn_layout.addWidget(self._ws_scan_btn)
        ws_layout.addLayout(ws_btn_layout)
        layout.addWidget(ws_group)

        # Session
        session_group = QGroupBox("SESSION")
        sess_layout = QHBoxLayout(session_group)
        self._save_btn = QPushButton("Save")
        self._load_btn = QPushButton("Load")
        self._export_btn = QPushButton("Export")
        sess_layout.addWidget(self._save_btn)
        sess_layout.addWidget(self._load_btn)
        sess_layout.addWidget(self._export_btn)
        layout.addWidget(session_group)

        # Health button
        self._health_btn = QPushButton("System Health")
        self._health_btn.setProperty("class", "secondary")
        layout.addWidget(self._health_btn)

        # Purge: shut down + delete chats, runs, media, chat logs (core.purge)
        self._purge_btn = QPushButton("Purge Artifex...")
        self._purge_btn.setProperty("class", "secondary")
        layout.addWidget(self._purge_btn)

        layout.addStretch()
        self._splitter.addWidget(sidebar)

    def _build_center(self):
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Pipeline mode bar
        mode_bar = QHBoxLayout()
        mode_bar.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(_PIPELINE_MODES)
        self._mode_combo.setMinimumWidth(120)
        mode_bar.addWidget(self._mode_combo)
        mode_bar.addStretch()

        # Drop zone (for file input modes)
        self._drop_zone = DropZone()
        mode_bar.addWidget(self._drop_zone, 1)

        # Mic recorder (for audio modes)
        self._mic_recorder = MicrophoneRecorder(
            output_dir=os.path.join(BASE_DIR, "output")
        )
        self._mic_recorder.setMaximumWidth(300)
        mode_bar.addWidget(self._mic_recorder)

        layout.addLayout(mode_bar)

        # Output tabs
        self._tabs = QTabWidget()

        # Chat tab — rich chat view
        self._chat_view = ChatView()
        self._tabs.addTab(self._chat_view, "CHAT")

        # Preview tab — image preview
        self._preview_viewer = ImageViewer(max_width=640, max_height=480)
        preview_container = QWidget()
        preview_layout = QVBoxLayout(preview_container)
        preview_layout.addWidget(self._preview_viewer, 1,
                                 Qt.AlignmentFlag.AlignCenter)
        self._preview_label = QLabel("")
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self._preview_label)
        self._tabs.addTab(preview_container, "PREVIEW")

        # Audio tab
        self._audio_player = AudioPlayer()
        audio_container = QWidget()
        audio_layout = QVBoxLayout(audio_container)
        audio_layout.addWidget(self._audio_player)
        audio_layout.addStretch()
        self._tabs.addTab(audio_container, "AUDIO")

        # Video tab
        self._video_player = VideoPlayer()
        video_container = QWidget()
        video_layout = QVBoxLayout(video_container)
        video_layout.addWidget(self._video_player)
        video_layout.addStretch()
        self._tabs.addTab(video_container, "VIDEO")

        # Logs tab — live log stream
        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(2000)
        self._log_view.setProperty("class", "log")
        self._tabs.addTab(self._log_view, "LOGS")
        self._install_log_handler()

        # Forward Pass tab — live transformers forward-pass telemetry (3D)
        self._viz_panel = TelemetryPanel()
        self._tabs.addTab(self._viz_panel, "FORWARD PASS")

        # Agent tab — harness ingestion (absorb a folder's prior-agent context)
        self._tabs.addTab(self._build_agent_tab(), "AGENT")

        # Holo tab — the phone app's talking hologram, opened in the browser
        self._tabs.addTab(self._build_holo_tab(), "HOLO")

        self._tabs.setMinimumHeight(400)
        layout.addWidget(self._tabs, 1)

        # Action panel (suggested commands — hidden by default)
        self._action_panel = QFrame()
        self._action_panel.setVisible(False)
        ap_layout = QVBoxLayout(self._action_panel)
        ap_layout.setContentsMargins(4, 4, 4, 4)
        ap_label = QLabel("Suggested Actions")
        ap_label.setProperty("class", "accent")
        ap_layout.addWidget(ap_label)

        self._action_list = QListWidget()
        self._action_list.setMaximumHeight(100)
        ap_layout.addWidget(self._action_list)

        ap_btn_layout = QHBoxLayout()
        self._action_run_btn = QPushButton("Run Selected")
        self._action_all_btn = QPushButton("Run All")
        self._action_skip_btn = QPushButton("Skip")
        self._action_skip_btn.setProperty("class", "secondary")
        ap_btn_layout.addWidget(self._action_run_btn)
        ap_btn_layout.addWidget(self._action_all_btn)
        ap_btn_layout.addWidget(self._action_skip_btn)
        ap_layout.addLayout(ap_btn_layout)

        layout.addWidget(self._action_panel)

        # Input area
        input_frame = QFrame()
        input_layout = QVBoxLayout(input_frame)
        input_layout.setContentsMargins(0, 0, 0, 0)
        # The AGENT tab has its own message box; two inputs on screen at once
        # only invited typing into the wrong one.
        self._tabs.currentChanged.connect(
            lambda i: input_frame.setVisible(self._tabs.tabText(i) != "AGENT"))
        self._tabs.currentChanged.connect(lambda _i: self._show_ctx())

        self._prompt_input = QPlainTextEdit()
        self._prompt_input.setPlaceholderText("Enter your message...")
        self._prompt_input.setMaximumHeight(70)
        self._prompt_input.setFont(QFont("Consolas", 11))
        input_layout.addWidget(self._prompt_input)

        # Controls row
        ctrl_layout = QHBoxLayout()

        ctrl_layout.addWidget(QLabel("Tokens:"))
        self._tokens_input = QLineEdit("max")
        self._tokens_input.setMaximumWidth(60)
        ctrl_layout.addWidget(self._tokens_input)

        ctrl_layout.addWidget(QLabel("Temp:"))
        self._temp_slider = QSlider(Qt.Orientation.Horizontal)
        self._temp_slider.setRange(1, 15)  # 0.1 to 1.5
        self._temp_slider.setValue(7)       # 0.7
        self._temp_slider.setMaximumWidth(100)
        ctrl_layout.addWidget(self._temp_slider)
        self._temp_label = QLabel("0.7")
        self._temp_label.setMinimumWidth(30)
        ctrl_layout.addWidget(self._temp_label)

        ctrl_layout.addStretch()

        self._execute_btn = QPushButton("EXECUTE")
        self._execute_btn.setProperty("class", "primary")
        self._execute_btn.setMinimumWidth(120)
        self._execute_btn.setMinimumHeight(32)
        ctrl_layout.addWidget(self._execute_btn)

        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.setProperty("class", "secondary")
        ctrl_layout.addWidget(self._refresh_btn)

        self._clear_btn = QPushButton("Clear")
        self._clear_btn.setProperty("class", "secondary")
        ctrl_layout.addWidget(self._clear_btn)

        self._vram_btn = QPushButton("VRAM")
        self._vram_btn.setProperty("class", "secondary")
        ctrl_layout.addWidget(self._vram_btn)

        input_layout.addLayout(ctrl_layout)

        # Vision-mode video sampling controls — blank = auto-plan based on
        # video length + free RAM. Hidden unless mode == "Vision".
        self._vision_ctrl = QWidget()
        vision_layout = QHBoxLayout(self._vision_ctrl)
        vision_layout.setContentsMargins(0, 0, 0, 0)
        vision_layout.addWidget(QLabel("Frames:"))
        self._vision_nframes = QLineEdit()
        self._vision_nframes.setMaximumWidth(60)
        self._vision_nframes.setPlaceholderText("auto")
        self._vision_nframes.setToolTip(
            "Fixed number of frames to sample from the video. "
            "Blank = auto (based on video length + free RAM)."
        )
        vision_layout.addWidget(self._vision_nframes)

        vision_layout.addWidget(QLabel("FPS:"))
        self._vision_fps = QLineEdit()
        self._vision_fps.setMaximumWidth(60)
        self._vision_fps.setPlaceholderText("auto")
        self._vision_fps.setToolTip(
            "Uniform sampling rate. Overrides Frames. Blank = auto."
        )
        vision_layout.addWidget(self._vision_fps)

        vision_layout.addWidget(QLabel("Max px:"))
        self._vision_max_pixels = QLineEdit()
        self._vision_max_pixels.setMaximumWidth(80)
        self._vision_max_pixels.setPlaceholderText(str(360 * 420))
        self._vision_max_pixels.setToolTip(
            "Per-frame pixel cap after resize. Lower = less VRAM, worse OCR."
        )
        vision_layout.addWidget(self._vision_max_pixels)
        vision_layout.addStretch()
        input_layout.addWidget(self._vision_ctrl)

        # Photo Restore-specific controls. Two rows: stage-1 classical
        # cleanup + output, then the stage-2 diffusion settings.
        self._restore_ctrl = QWidget()
        restore_layout = QVBoxLayout(self._restore_ctrl)
        restore_layout.setContentsMargins(0, 0, 0, 0)
        restore_layout.setSpacing(2)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)

        row1.addWidget(QLabel("Grain:"))
        self._restore_denoise = QSpinBox()
        self._restore_denoise.setRange(0, 20)
        self._restore_denoise.setValue(7)
        self._restore_denoise.setFixedWidth(_SPIN_W2)
        self._restore_denoise.setToolTip(
            "Grain removal strength (non-local means). 0 disables it.")
        row1.addWidget(self._restore_denoise)

        row1.addWidget(QLabel("Smooth:"))
        self._restore_smooth = QSpinBox()
        self._restore_smooth.setRange(0, 10)
        self._restore_smooth.setValue(4)
        self._restore_smooth.setFixedWidth(_SPIN_W2)
        self._restore_smooth.setToolTip(
            "Color smoothing radius (bilateral circle of interest). "
            "0 disables it.")
        row1.addWidget(self._restore_smooth)

        self._restore_levels_cb = QCheckBox("Auto contrast")
        self._restore_levels_cb.setChecked(True)
        self._restore_levels_cb.setToolTip(
            "CLAHE lightness recovery for faded photos. Colors untouched.")
        row1.addWidget(self._restore_levels_cb)

        self._restore_depix_cb = QCheckBox("Fix pixelation")
        self._restore_depix_cb.setChecked(True)
        self._restore_depix_cb.setToolTip(
            "Auto-detect blocky sources and rebuild from their true "
            "resolution instead of sharpening the blocks.")
        row1.addWidget(self._restore_depix_cb)

        row1.addWidget(QLabel("Upscale:"))
        self._restore_upscale = QComboBox()
        self._restore_upscale.addItems(["2x", "4x"])
        self._restore_upscale.setFixedWidth(72)
        self._restore_upscale.setToolTip("Final Real-ESRGAN upscale factor.")
        row1.addWidget(self._restore_upscale)
        row1.addStretch()
        restore_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        row2.addWidget(QLabel("Diffusion strength:"))
        self._restore_strength = QDoubleSpinBox()
        self._restore_strength.setRange(0.1, 0.9)
        self._restore_strength.setSingleStep(0.05)
        self._restore_strength.setValue(0.3)
        self._restore_strength.setFixedWidth(_SPIN_W4)
        self._restore_strength.setToolTip(
            "Low = faithful repair, high = creative reinvention. "
            "Realism mode raises this automatically.")
        row2.addWidget(self._restore_strength)

        row2.addWidget(QLabel("Steps:"))
        self._restore_steps = QSpinBox()
        self._restore_steps.setRange(1, 100)
        self._restore_steps.setValue(30)
        self._restore_steps.setFixedWidth(_SPIN_W3)
        self._restore_steps.setToolTip("Diffusion steps for the AI restore stage.")
        row2.addWidget(self._restore_steps)

        row2.addWidget(QLabel("Tile:"))
        self._restore_tile = QSpinBox()
        self._restore_tile.setRange(128, 2048)
        self._restore_tile.setSingleStep(64)
        self._restore_tile.setValue(512)
        self._restore_tile.setFixedWidth(_SPIN_W4)
        self._restore_tile.setToolTip(
            "Upscaler tile size in px. Lower if the upscale stage runs out "
            "of VRAM.")
        row2.addWidget(self._restore_tile)

        self._restore_realism_cb = QCheckBox("Realism mode")
        self._restore_realism_cb.setToolTip(
            "Remake the image as a realistic photo (pixel art, drawings, "
            "game art). Needs a diffusion model loaded. A one-line prompt "
            "describing the subject dramatically improves results."
        )
        row2.addWidget(self._restore_realism_cb)
        row2.addStretch()
        restore_layout.addLayout(row2)

        input_layout.addWidget(self._restore_ctrl)

        # Mode hint bar — contextual instructions
        self._hint_label = QLabel("")
        self._hint_label.setProperty("class", "hint")
        input_layout.addWidget(self._hint_label)

        layout.addWidget(input_frame)

        # Progress bar
        self._progress_bar = QProgressBar()
        self._progress_bar.setMaximumHeight(16)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._splitter.addWidget(center)

    def _build_thinking_panel(self):
        thinking = QWidget()
        thinking.setMaximumWidth(350)
        thinking.setMinimumWidth(200)
        layout = QVBoxLayout(thinking)
        layout.setContentsMargins(4, 4, 4, 4)

        label = QLabel("◢ THINKING // TRACE")
        label.setProperty("class", "hud")
        layout.addWidget(label)

        self._thinking_output = QPlainTextEdit()
        self._thinking_output.setObjectName("thinkingOutput")
        self._thinking_output.setReadOnly(True)
        self._thinking_output.setFont(QFont("Consolas", 9))
        layout.addWidget(self._thinking_output)

        self._splitter.addWidget(thinking)

    def _install_log_handler(self):
        """Route Python logging into the Logs tab via a signal-safe handler."""
        import logging
        from PyQt6.QtCore import QObject, pyqtSignal

        class _Emitter(QObject):
            log_message = pyqtSignal(str)

        emitter = _Emitter()
        emitter.log_message.connect(self._append_log_line)
        self._log_emitter = emitter

        class _QtHandler(logging.Handler):
            def __init__(self, sig):
                super().__init__()
                self._sig = sig

            def emit(self, record):
                try:
                    self._sig.emit(self.format(record))
                except RuntimeError:
                    pass

        handler = _QtHandler(emitter.log_message)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(
            fmt="[%(asctime)s %(levelname)s %(name)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
        logging.getLogger().addHandler(handler)

    def _append_log_line(self, text: str):
        self._log_view.appendPlainText(text)

    def _build_status_bar(self):
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)

        self._status_led = StatusLed(lambda: self._busy)
        self._status_bar.addWidget(self._status_led)
        self._status_label = QLabel("STANDBY")
        self._status_label.setProperty("class", "status")
        self._status_bar.addWidget(self._status_label, 1)

        self._copy_btn = QPushButton("COPY")
        self._copy_btn.setMaximumWidth(60)
        self._copy_btn.setProperty("class", "secondary")
        self._status_bar.addPermanentWidget(self._copy_btn)

        # Context used by the conversation on screen (CHAT or AGENT tab):
        # tokens in it / the model's window; the tooltip says what is left.
        self._ctx_meter = HudMeter("CTX")
        self._status_bar.addPermanentWidget(self._ctx_meter)
        self._show_ctx()

        # Segmented VRAM / RAM / CPU meters, fed by _on_resource_sample
        self._meters = {}
        for key in ("VRAM", "RAM", "CPU"):
            meter = HudMeter(key)
            self._meters[key] = meter
            self._status_bar.addPermanentWidget(meter)

    # ── context meter ──────────────────────────────────────────────────

    def _ctx_tab(self) -> str:
        tabs = getattr(self, "_tabs", None)
        if tabs is not None and tabs.tabText(tabs.currentIndex()) == "AGENT":
            return "agent"
        return "chat"

    def _set_ctx(self, which: str, used, window, estimated=False):
        self._ctx_use[which] = (None if not used else
                                {"used": int(used), "window": int(window or 0),
                                 "estimated": bool(estimated)})
        self._show_ctx()

    def _engine_window(self) -> int:
        try:
            return int(self.engine.get_context_size() or 0) if self.engine else 0
        except Exception:
            return 0

    def _estimate_chat_ctx(self):
        """Chars/4 over the CHAT history, for a conversation no turn has
        measured yet (a loaded session, a compacted history)."""
        from core.inference import _count_tokens
        used = _count_tokens(self.messages[1:]) if len(self.messages) > 1 else 0
        self._set_ctx("chat", used, self._engine_window(), estimated=True)

    def _note_chat_ctx(self):
        """After a CHAT turn: the engine's prompt + reply counts for it."""
        stats = getattr(self.engine, "_last_gen_stats", None) if self.engine else None
        used = context_meter.turn_used(stats)
        if used > 0:
            # Ollama: no fixed window; its stats carry the most it can grow to.
            self._set_ctx("chat", used, self._engine_window()
                          or int((stats or {}).get("context_window") or 0))
        else:
            self._estimate_chat_ctx()

    def _show_ctx(self):
        meter = getattr(self, "_ctx_meter", None)
        if meter is None:
            return
        which = self._ctx_tab()
        tab = "AGENT" if which == "agent" else "CHAT"
        c = self._ctx_use.get(which)
        if not c:
            meter.set_value(None, "--")
            meter.setToolTip(f"Context ({tab} tab): nothing in this conversation yet")
            return
        m = context_meter.measure(c["used"], c["window"])
        approx = "~" if c["estimated"] else ""
        text = approx + context_meter.fmt_tokens(c["used"])
        if c["window"]:
            text += "/" + context_meter.fmt_tokens(c["window"])
        meter.set_value(m["frac"], text)
        meter.setToolTip(f"{context_meter.summary(c['used'], c['window'], c['estimated'])}"
                         f"\n({tab} tab; tokens the model reads on the next turn)")

    # ═══════════════════════════════════════════════════════════════════
    # SIGNAL CONNECTIONS
    # ═══════════════════════════════════════════════════════════════════

    def _connect_signals(self):
        # Theme
        self._theme_combo.currentTextChanged.connect(self._on_theme_changed)

        # Backend/Model
        self._backend_combo.currentTextChanged.connect(self._on_backend_changed)
        self._model_combo.currentTextChanged.connect(self._on_model_changed)
        self._ctx_btn.clicked.connect(self._on_ctx_toggle)
        self._model_help_btn.clicked.connect(self._on_help_choose_model)
        self._models_btn.clicked.connect(self._on_models_dialog)

        # Optimizations
        self._torch_compile_cb.toggled.connect(
            lambda v: set_torch_compile(v))
        self._turboquant_cb.toggled.connect(
            lambda v: set_turboquant_kv(v))

        # Pipeline mode
        self._mode_combo.currentTextChanged.connect(self._on_mode_changed)

        # Mic
        self._mic_recorder.recording_finished.connect(self._on_recording_done)

        # Drop zone
        self._drop_zone.files_dropped.connect(self._on_files_dropped)

        # Execute
        self._execute_btn.clicked.connect(self._on_execute)
        self._refresh_btn.clicked.connect(self._on_refresh)
        self._clear_btn.clicked.connect(self._on_clear)
        self._vram_btn.clicked.connect(self._on_vram_relief)

        # Actions
        self._action_run_btn.clicked.connect(self._on_run_selected_actions)
        self._action_all_btn.clicked.connect(self._on_run_all_actions)
        self._action_skip_btn.clicked.connect(
            lambda: self._action_panel.setVisible(False))

        # Temperature slider
        self._temp_slider.valueChanged.connect(
            lambda v: self._temp_label.setText(f"{v / 10:.1f}")
        )

        # Health
        self._health_btn.clicked.connect(self._on_health)

        # Purge stored data
        self._purge_btn.clicked.connect(self._on_purge)

        # Session
        self._save_btn.clicked.connect(self._on_save_session)
        self._load_btn.clicked.connect(self._on_load_session)
        self._export_btn.clicked.connect(self._on_export)

        # Workspace
        self._ws_set_btn.clicked.connect(self._on_ws_set)
        self._ws_scan_btn.clicked.connect(self._on_ws_scan)

        # Copy button
        self._copy_btn.clicked.connect(self._on_copy)

        # Enter key shortcut for execute (Ctrl+Enter to avoid conflict with multiline)
        from PyQt6.QtGui import QShortcut, QKeySequence
        self._enter_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        self._enter_shortcut.activated.connect(self._on_execute)

        # Token batchers for streaming output
        self._response_batcher = TokenBatcher(flush_interval_ms=50)
        self._response_batcher.batch_ready.connect(self._on_response_batch)
        self._thinking_batcher = TokenBatcher(flush_interval_ms=50)
        self._thinking_batcher.batch_ready.connect(self._on_thinking_batch)
        # Same batching for the agent's stream (it used to insert once per
        # token, straight from a queued signal).
        self._auto_log_batcher = TokenBatcher(flush_interval_ms=50)
        self._auto_log_batcher.batch_ready.connect(self._auto_stream_text)
        self._auto_think_batcher = TokenBatcher(flush_interval_ms=50)
        self._auto_think_batcher.batch_ready.connect(
            lambda t: self._auto_insert(self._thinking_output, t))

        # Push-to-talk state
        self._ptt_active = False

    # ═══════════════════════════════════════════════════════════════════
    # THEME
    # ═══════════════════════════════════════════════════════════════════

    def _apply_theme(self, theme_name: str = None):
        if theme_name:
            set_active_theme(theme_name)
        qss = generate_stylesheet()
        app = QApplication.instance()
        app.setStyleSheet(qss)
        # Painted pieces read the theme at paint time; glow + chrome + the
        # fallback icon are baked, so redo them.
        add_glow(self._execute_btn, "accent", blur=24, alpha=150)
        add_glow(self._title, "accent", blur=18, alpha=110)
        style_native_titlebar(self)
        if not os.path.isfile(os.path.join(BASE_DIR, "assets", "icon.png")):
            app.setWindowIcon(make_app_icon())
        self._chat_view.viewport().update()
        self.update()

    def _set_recording_look(self, on: bool):
        """Push-to-talk record button: themed 'recording' state (QSS)."""
        btn = self._mic_recorder._record_btn
        btn.setProperty("recording", on)
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _on_theme_changed(self, name):
        self._apply_theme(name)

    # ═══════════════════════════════════════════════════════════════════
    # BACKEND / MODEL
    # ═══════════════════════════════════════════════════════════════════

    def _engine_in_use(self) -> bool:
        """A worker is (or is about to be) generating with self.engine."""
        return bool(self._busy or self._auto_running
                    or self._current_action_worker is not None)

    def _drop_engine(self):
        """Unload and forget the engine. Engines bind their model when they
        are created, so a new backend/model always needs a new engine, even
        when the old one never finished loading."""
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                engine.unload()
            except Exception as e:
                _log.warning("Engine unload failed: %s", e)

    @staticmethod
    def _set_combo_quietly(combo, text):
        if text and combo.findText(text) >= 0:
            combo.blockSignals(True)
            combo.setCurrentText(text)
            combo.blockSignals(False)

    def _on_backend_changed(self, backend):
        if not backend:
            return
        if self._engine_in_use() or self._backend_switching:
            # Unloading under a running generation pulls the model out from
            # under its worker thread: put the selection back instead.
            self._set_combo_quietly(self._backend_combo, get_active_backend())
            self._set_status("Busy: cancel or wait before switching backend")
            return
        self._drop_engine()
        # set_active_backend("ollama") and get_model_names() probe the Ollama
        # server with retries; with Ollama not running that froze the window
        # for seconds, so both run on a worker thread.
        self._backend_switching = True
        self._backend_combo.setEnabled(False)
        self._model_combo.setEnabled(False)
        self._set_status(f"Switching backend to {backend}...")
        worker = BackendSwitchWorker(backend)
        worker.switched.connect(self._on_backend_switched)
        worker.finished.connect(self._on_backend_worker_done)
        self._backend_worker = worker
        worker.start()

    def _on_backend_switched(self, backend, names):
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        self._model_combo.addItems(names)
        self._model_combo.blockSignals(False)
        self._backend_switching = False
        self._backend_combo.setEnabled(True)
        self._model_combo.setEnabled(True)
        # As before the switch moved off this thread: the first listed model
        # becomes the active one.
        if names:
            self._on_model_changed(self._model_combo.currentText())
        self._set_status(f"Backend: {backend}"
                         + ("" if names else " (no models found)"))

    def _on_backend_worker_done(self):
        worker, self._backend_worker = self._backend_worker, None
        if worker is not None:
            worker.deleteLater()

    def _on_model_changed(self, model_name):
        if not model_name:
            return
        if self._engine_in_use():
            self._set_combo_quietly(self._model_combo, get_active_model_name())
            self._set_status("Busy: cancel or wait before switching model")
            return
        set_active_model(model_name)
        # Drop the engine whether or not it finished loading: it was built
        # for the previous model, and keeping an unloaded one made the next
        # EXECUTE retry the old model (e.g. after the VRAM gate refused it).
        self._drop_engine()

    def _on_ctx_toggle(self):
        name = get_context_profile_name()
        new = "HIGH" if name == "STANDARD" else "STANDARD"
        set_context_profile(new)
        self._ctx_btn.setText(f"CTX: {new}")
        profile = get_context_profile()
        self._tokens_input.setText("max")

    def _on_help_choose_model(self):
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QTextBrowser, QDialogButtonBox

        dlg = QDialog(self)
        dlg.setWindowTitle("Help choose a model for each pipeline")
        dlg.resize(640, 560)
        layout = QVBoxLayout(dlg)

        browser = QTextBrowser(dlg)
        browser.setOpenExternalLinks(True)
        browser.setHtml(_MODEL_GUIDE_HTML)
        layout.addWidget(browser)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=dlg)
        buttons.rejected.connect(dlg.reject)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons)

        dlg.exec()

    def _on_models_dialog(self):
        from ui.qt_models_dialog import ModelsDialog

        dlg = ModelsDialog(self)
        dlg.exec()
        if dlg.changed:  # a new config entry: show it in the model dropdown
            current = self._model_combo.currentText()
            self._model_combo.blockSignals(True)
            self._model_combo.clear()
            self._model_combo.addItems(get_model_names())
            self._model_combo.setCurrentText(current)
            self._model_combo.blockSignals(False)

    # ═══════════════════════════════════════════════════════════════════
    # MODE SWITCHING
    # ═══════════════════════════════════════════════════════════════════

    def _on_mode_changed(self, mode):
        self._update_mode_visibility()

    def _update_mode_visibility(self):
        mode = self._mode_combo.currentText()
        needs_file = mode in _FILE_INPUT_MODES
        self._drop_zone.setVisible(needs_file or mode in {
            "Image Gen", "Vision", "Image Edit", "Photo Restore"
        })
        self._mic_recorder.setVisible(mode in {"Audio STT", "Voice Assistant"})
        self._vision_ctrl.setVisible(mode == "Vision")
        self._restore_ctrl.setVisible(mode == "Photo Restore")

        # Update hint text
        hints = {
            "Chat": "Type a message and press Ctrl+Enter or click EXECUTE",
            "Code": "Describe what you want to build, then EXECUTE",
            "Image Gen": "Describe the image you want to generate",
            "Image Edit": "Drop an image above, then describe the edit",
            "Photo Restore": "Drop an old/damaged photo above — prompt and "
                             "model are both optional (a diffusion model "
                             "enables the AI restore stage)",
            "Vision": "Drop an image or video above, then ask a question about it",
            "3D (ShapE)": "Describe a 3D object to generate",
            "Audio TTS": "Type text to convert to speech",
            "Audio STT": "Record or drop an audio file to transcribe",
            "Music Gen": "Describe the music you want to generate",
            "Video Gen": "Describe the video you want to generate",
            "Voice Assistant": "Hold Space to talk (click outside the text box first) "
                               "| Or type a message and EXECUTE",
        }
        self._hint_label.setText(hints.get(mode, ""))

    # ═══════════════════════════════════════════════════════════════════
    # EXECUTION
    # ═══════════════════════════════════════════════════════════════════

    def _on_execute(self):
        if self._busy:
            # Cancel
            self._cancel_event.set()
            self._execute_btn.setText("EXECUTE")
            self._set_status("Cancelling...")
            return
        # One user of the engine at a time: the autonomous run, a backend
        # switch and the action runner each own it until they finish.
        if self._auto_running:
            self._set_status("An autonomous run is active: stop it first (AGENT tab)")
            return
        if self._backend_switching:
            self._set_status("Switching backend: one moment")
            return
        if self._current_action_worker is not None:
            self._set_status("Actions are still running: one moment")
            return

        mode = self._mode_combo.currentText()
        prompt = self._prompt_input.toPlainText().strip()

        # Voice Assistant can work with either text OR a recorded audio file
        has_recording = (mode == "Voice Assistant"
                         and self._drop_zone._attached_files)
        if mode in _PROMPT_MODES and not prompt and not has_recording:
            if mode == "Voice Assistant":
                self._set_status("Hold Space to talk, or type a message")
            else:
                self._set_status("Enter a prompt first")
            return

        max_tokens = parse_max_tokens(self._tokens_input.text())
        if max_tokens is None:
            # int() used to raise here, inside the slot: the click did nothing.
            self._set_status("Tokens must be a whole number or 'max'")
            self._tokens_input.setFocus()
            return
        temperature = self._temp_slider.value() / 10.0

        # Voice Assistant with recording but no text — transcribe first
        if mode == "Voice Assistant" and not prompt and has_recording:
            self._prompt_input.clear()
            self._run_voice_from_recording(self._drop_zone._attached_files[0])
            return

        self._busy = True
        self._cancel_event.clear()
        self._execute_btn.setText("CANCEL")
        self._thinking_output.clear()
        self._prompt_input.clear()

        if mode in ("Chat", "Code"):
            self._run_text_generation(prompt, max_tokens, temperature, mode)
        else:
            self._run_pipeline(mode, prompt)

    def _run_text_generation(self, prompt: str, max_tokens: int,
                             temperature: float, mode: str):
        """Start text generation in a background thread."""
        # Create engine if needed
        if self.engine is None:
            self.engine = create_engine()

        # Add user message
        self.messages.append({"role": "user", "content": prompt})

        # Update system prompt
        self._update_system_prompt(mode)

        # Build active messages — scale to engine's real context size
        mode_cfg = MODES.get(mode.upper(), MODES["ASSISTANT"])
        ctx = self.engine.get_context_size() if self.engine else 0
        active_msgs, compact_cut = self._history_for_send(
            ctx, max_tokens, mode_cfg.context_window)

        # Show user message in chat
        user_bubble = self._chat_view.add_bubble("user")
        user_bubble.add_text(prompt)

        # Create assistant bubble for streaming
        self._current_bubble = self._chat_view.add_bubble("assistant")
        self._current_bubble.add_text("")

        # Launch worker
        worker = GenerationWorker(
            self.engine, active_msgs, max_tokens, temperature,
            enable_thinking=mode_cfg.enable_thinking,
            cancel_event=self._cancel_event,
            compact_cut=compact_cut,
        )
        worker.compacted.connect(self._on_history_compacted)
        worker.response_received.connect(self._response_batcher.add)
        worker.thinking_received.connect(self._thinking_batcher.add)
        worker.status_changed.connect(self._set_status)
        worker.finished.connect(self._on_generation_finished)
        worker.error.connect(self._on_generation_error)
        # Forward-pass telemetry hooks every layer for every token, so it is
        # only requested while the FORWARD PASS tab is the one showing.
        worker.want_telemetry = self._tabs.currentWidget() is self._viz_panel
        if worker.want_telemetry:
            worker.telemetry_received.connect(self._viz_panel.push_frame)
        self._viz_panel.reset()
        self._set_current_worker(worker)
        worker.start()

    def _history_for_send(self, ctx, max_tokens, context_window):
        """(messages to send, conversation messages to compact first).

        With a known window the whole history is sent as-is: compaction
        is hysteretic (core.inference.plan_compaction — fold to ~10% at
        80% full), so the prompt's prefix stays put between compactions
        and llama-server re-reads only the new turn. The old path slid a
        message window and re-ran key-point compression on every send
        past 60% of ctx, which changed the prefix each time and made the
        model re-read the whole window per message.
        """
        from core.inference import (build_active_messages,
                                    context_input_budget, plan_compaction,
                                    trim_messages_to_context)
        if ctx <= 0:
            _, active = build_active_messages(self.messages, context_window)
            return active, 0
        # "max" (-1) still needs room to answer in.
        if not max_tokens or max_tokens <= 0:
            max_tokens = min(12288, ctx // 4)
        cut = plan_compaction(self.messages, ctx, max_tokens)
        if cut:
            # The worker folds these first; it sends the compacted list.
            return list(self.messages), cut
        return trim_messages_to_context(
            list(self.messages), context_input_budget(ctx, max_tokens)), 0

    def _on_history_compacted(self, messages):
        self.messages = messages
        self._estimate_chat_ctx()
        self._set_status(
            f"Context compacted: {len(self.messages)} messages kept")

    def _run_pipeline(self, mode: str, prompt: str):
        """Start a non-text pipeline in a background thread."""
        pipeline_type = _PIPELINE_MAP.get(mode)
        if not pipeline_type:
            self._set_status(f"Unknown mode: {mode}")
            self._busy = False
            self._execute_btn.setText("EXECUTE")
            return

        svc = get_service()
        kwargs = self._build_pipeline_kwargs(mode, prompt)

        if not kwargs:
            # File-dependent modes return empty kwargs if no files attached
            if mode in _FILE_INPUT_MODES:
                self._set_status(f"Attach a file first for {mode} mode")
            else:
                self._set_status(f"Cannot build parameters for {mode}")
            self._busy = False
            self._execute_btn.setText("EXECUTE")
            return

        self._progress_bar.setVisible(True)
        self._progress_bar.setRange(0, 0)  # Indeterminate

        model_path = get_active_model_path() if get_active_backend() == "transformers" else ""

        worker = PipelineWorker(
            svc, pipeline_type, model_path=model_path, kwargs=kwargs,
            cancel_event=self._cancel_event,
        )
        worker.progress.connect(self._on_pipeline_progress)
        # Voice Assistant results need the voice handler (shows chat + stays on Chat tab)
        if mode == "Voice Assistant":
            worker.result_ready.connect(self._on_voice_result)
        else:
            worker.result_ready.connect(self._on_pipeline_result)
        worker.error.connect(self._on_generation_error)
        worker.status_changed.connect(self._set_status)
        self._set_current_worker(worker)
        worker.start()

    def _build_pipeline_kwargs(self, mode: str, prompt: str) -> dict:
        """Build kwargs for the pipeline based on mode and UI state."""
        output_dir = os.path.join(BASE_DIR, "output")
        kwargs = {}

        if mode == "Image Gen":
            kwargs = {"prompt": prompt, "width": 512, "height": 512,
                      "num_steps": 30}
            # FLUX.2 klein is step-distilled: 4 steps, no CFG, native 1024px
            if "klein" in (get_active_model_path() or "").lower():
                kwargs.update({"width": 1024, "height": 1024,
                               "num_steps": 4, "guidance_scale": 1.0})
            # Qwen-Image 2.1 is native 1024px; its step schedule comes from
            # the model folder (Turbo: 8), so num_steps is ignored there
            elif "qwen-image" in (get_active_model_path() or "").lower():
                kwargs.update({"width": 1024, "height": 1024})
        elif mode == "Image Edit":
            files = self._drop_zone.attached_files
            if files:
                kwargs = {"image_path": files[0], "prompt": prompt,
                          "strength": 0.75, "num_steps": 30}
                if "klein" in (get_active_model_path() or "").lower():
                    kwargs.update({"num_steps": 4, "guidance_scale": 1.0})
        elif mode == "Photo Restore":
            files = self._drop_zone.attached_files
            if files:
                kwargs = {
                    "image_path": files[0], "prompt": prompt,
                    "strength": self._restore_strength.value(),
                    "num_steps": self._restore_steps.value(),
                    "denoise": float(self._restore_denoise.value()),
                    "smooth_radius": self._restore_smooth.value(),
                    "auto_levels": self._restore_levels_cb.isChecked(),
                    "depixelate": self._restore_depix_cb.isChecked(),
                    "upscale": 4 if self._restore_upscale.currentIndex() else 2,
                    "tile": self._restore_tile.value(),
                    "realism": self._restore_realism_cb.isChecked(),
                }
        elif mode == "Vision":
            files = self._drop_zone.attached_files
            if files:
                try:
                    _vt = self._tokens_input.text().strip().lower()
                    max_tokens = -1 if _vt in ("max", "") else int(_vt)
                except ValueError:
                    max_tokens = -1
                kwargs = {"image_path": files[0],
                          "prompt": prompt or "Describe what is happening in detail.",
                          "max_tokens": max_tokens}

                # Video sampling overrides — blank fields leave auto-planning active.
                nframes_text = self._vision_nframes.text().strip()
                if nframes_text:
                    try:
                        kwargs["nframes"] = int(nframes_text)
                    except ValueError:
                        pass
                fps_text = self._vision_fps.text().strip()
                if fps_text:
                    try:
                        kwargs["fps"] = float(fps_text)
                    except ValueError:
                        pass
                pixels_text = self._vision_max_pixels.text().strip()
                if pixels_text:
                    try:
                        kwargs["max_pixels"] = int(pixels_text)
                    except ValueError:
                        pass
        elif mode == "3D (ShapE)":
            kwargs = {"prompt": prompt, "num_steps": 64}
        elif mode == "Audio TTS":
            kwargs = {"text": prompt}
        elif mode == "Audio STT":
            files = self._drop_zone.attached_files
            if files:
                kwargs = {"audio_path": files[0]}
        elif mode == "Music Gen":
            kwargs = {"prompt": prompt, "duration_seconds": 10}
        elif mode == "Video Gen":
            kwargs = {"prompt": prompt, "num_frames": 16, "fps": 8}
        elif mode == "Voice Assistant":
            # Text input — skip STT, go straight to LLM → TTS
            if prompt:
                kwargs = {"text": prompt, "play_audio": True}

        return kwargs

    # ═══════════════════════════════════════════════════════════════════
    # CALLBACKS
    # ═══════════════════════════════════════════════════════════════════

    def _on_response_batch(self, text):
        """Handle batched response tokens."""
        if self._current_bubble:
            self._current_bubble.append_text(text)
            self._chat_view.scroll_to_bottom()

    def _on_thinking_batch(self, text):
        """Handle batched thinking tokens."""
        cursor = self._thinking_output.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self._thinking_output.setTextCursor(cursor)
        self._thinking_output.ensureCursorVisible()

    def _on_generation_finished(self, response: str):
        """Generation complete — store response, extract knowledge, check for actions."""
        self._response_batcher.flush_now()
        self._thinking_batcher.flush_now()

        # Pull the thinking accumulator off the worker BEFORE _finish_busy
        # clears self._current_worker. Some models (notably Gemma 4 in its
        # harmony-format Ollama variant) put tool-call blocks inside the
        # thinking/analysis channel rather than the visible response. We
        # need both halves to find every tool call the model intended.
        thinking_text = ""
        cancelled = False
        if self._current_worker is not None:
            thinking_text = getattr(self._current_worker, "_thinking_text", "") or ""
            cancelled = bool(getattr(self._current_worker, "cancelled", False))

        if cancelled:
            # Keep what the user saw as the assistant turn (it used to be
            # replaced by a "[Generation cancelled]" placeholder the model
            # then read as its own reply). No knowledge extraction and no
            # suggested actions from a half-written answer.
            history_after_cancel(self.messages, response)
            self._note_chat_ctx()
            if self._current_bubble:
                self._current_bubble.append_text(
                    "\n[cancelled]" if (response or "").strip() else "[cancelled]")
            self._finish_busy("Generation cancelled")
            return

        self.messages.append({"role": "assistant", "content": response})
        self._note_chat_ctx()

        # Extract knowledge from AI response (matches old GUI)
        try:
            self.km.add_from_ai_response(response)
        except Exception as e:
            _log.warning("Knowledge extraction failed: %s", e)

        self._finish_busy("Generation complete")

        # Check for agent actions. Strategy:
        #
        #   1. Scan the visible response first. If the model committed to
        #      tool calls in its final answer, those are the canonical ones
        #      and we use them as-is.
        #
        #   2. ONLY if the response yielded nothing, fall back to scanning
        #      the thinking/analysis channel. This catches models like
        #      Gemma 4 that emit tool blocks inside their reasoning instead
        #      of the visible response — without producing false positives
        #      from a model that abandoned a tool plan mid-thought.
        #
        #   3. Dedupe by (type, content) so we never show the same action
        #      twice. This matters because engine_ollama.py:245 folds
        #      `thinking_response` into `full_response` when content is
        #      empty, which would otherwise leak duplicates through the
        #      `response` variable on top of the worker's thinking_text.
        try:
            from tools.agent_tools import extract_agent_actions
            actions = extract_agent_actions(response or "")
            extracted_from = "response"
            if not actions and thinking_text:
                actions = extract_agent_actions(thinking_text)
                extracted_from = "thinking"
            actions = _dedupe_actions(actions)

            _log.info(
                "Action extraction: resp_len=%d think_len=%d "
                "edit_fence_resp=%s edit_fence_think=%s extracted=%d from=%s",
                len(response or ""),
                len(thinking_text),
                "```edit" in (response or ""),
                "```edit" in thinking_text,
                len(actions),
                extracted_from if actions else "none",
            )
            if actions:
                self._pending_actions = actions
                self._action_list.clear()
                for a in actions:
                    display = getattr(a, "display", str(a))
                    self._action_list.addItem(display)
                self._action_panel.setVisible(True)
        except Exception as e:
            _log.exception("Action extraction failed: %s", e)

    def _on_generation_error(self, error_msg: str):
        """Handle generation error."""
        self._response_batcher.flush_now()
        self._thinking_batcher.flush_now()

        _log.error("Pipeline/generation error: %s", error_msg)

        if self._current_bubble:
            self._current_bubble.append_text(f"\n\nERROR: {error_msg}")
        else:
            bubble = self._chat_view.add_bubble("assistant")
            bubble.add_text(f"ERROR: {error_msg}")
            self._chat_view.scroll_to_bottom()
        self._finish_busy("ERROR")

    def _on_pipeline_progress(self, current, total, message):
        """Update progress bar."""
        if total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(current)
        self._set_status(message)

    def _on_pipeline_result(self, result):
        """Handle pipeline result — display media inline."""
        from core.pipelines.base import PipelineResult

        self._progress_bar.setVisible(False)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)

        if not result.success:
            self._set_status(f"Pipeline error: {result.error}")
            bubble = self._chat_view.add_bubble("assistant")
            bubble.add_text(f"Error: {result.error}")
            self._finish_busy("Pipeline failed")
            return

        # Create result bubble
        bubble = self._chat_view.add_bubble("assistant")

        if result.output_type == "text":
            bubble.add_text(result.content or "(empty)")
            # Register in history so COPY reaches the full (untruncated) text
            self.messages.append({"role": "assistant", "content": result.content or ""})
            saved_to = result.metadata.get("saved_to")
            if saved_to:
                bubble.add_text(f"Full text saved: {saved_to}")

        elif result.output_type == "image":
            stage_paths = result.metadata.get("stage_paths")
            path = result.metadata.get("stored_path") or result.metadata.get("saved_to")
            if stage_paths:
                # Photo Restore: show the full comparison strip
                final_path = path if path and os.path.isfile(path) else None
                for label, spath in stage_paths:
                    if os.path.isfile(spath):
                        bubble.add_image(spath)
                        bubble.add_text(f"{label} — {os.path.basename(spath)}")
                        final_path = spath
                if final_path:
                    self._preview_viewer.set_image(final_path)
                    self._preview_label.setText(os.path.basename(final_path))
                    self._tabs.setCurrentIndex(1)  # Preview tab
                else:
                    bubble.add_text("Restoration finished (no file paths)")
            elif path and os.path.isfile(path):
                bubble.add_image(path)
                bubble.add_text(f"Saved: {os.path.basename(path)}")
                self._preview_viewer.set_image(path)
                self._preview_label.setText(os.path.basename(path))
                self._tabs.setCurrentIndex(1)  # Preview tab
            else:
                bubble.add_text("Image generated (no file path)")

        elif result.output_type == "audio":
            # Voice Assistant returns response_text in metadata
            response_text = result.metadata.get("response_text")
            if response_text:
                bubble.add_text(response_text)

            path = (result.metadata.get("stored_path")
                    or result.metadata.get("saved_to")
                    or result.content)
            if path and os.path.isfile(str(path)):
                bubble.add_audio(str(path))
                if not response_text:
                    bubble.add_text(f"Audio: {os.path.basename(str(path))}")
                self._audio_player.load_file(str(path))
                if not response_text:
                    self._tabs.setCurrentIndex(2)  # Audio tab only for plain TTS
            elif not response_text:
                bubble.add_text("Audio generated (no file path)")

        elif result.output_type == "video":
            path = result.metadata.get("stored_path") or result.metadata.get("saved_to")
            if path and os.path.isfile(path):
                bubble.add_video(path)
                bubble.add_text(f"Video: {os.path.basename(path)}")
                self._video_player.load_file(path)
                self._tabs.setCurrentIndex(3)  # Video tab
            else:
                bubble.add_text("Video generated (no file path)")

        elif result.output_type == "mesh":
            path = result.metadata.get("stored_path") or result.metadata.get("saved_to")
            bubble.add_text(f"3D mesh saved: {os.path.basename(path or 'unknown')}")

        self._chat_view.scroll_to_bottom()
        self._finish_busy(_format_perf_summary(result) or "Pipeline complete")

    def _on_recording_done(self, path):
        """Mic recording finished — auto-attach for STT, auto-send for Voice Assistant."""
        self._drop_zone._attached_files = [path]
        self._drop_zone._file_label.setText(os.path.basename(path))
        self._set_status(f"Recording saved: {os.path.basename(path)}")

        # Voice Assistant mode: auto-transcribe and send to LLM
        mode = self._mode_combo.currentText()
        if (mode == "Voice Assistant" and not self._engine_in_use()
                and not self._backend_switching):
            self._run_voice_from_recording(path)

    def _run_voice_from_recording(self, wav_path: str):
        """Voice Assistant: load WAV and transcribe."""
        import numpy as np
        from scipy.io import wavfile

        try:
            sr, audio = wavfile.read(wav_path)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
        except Exception as e:
            self._set_status(f"Failed to read recording: {e}")
            return

        if np.max(np.abs(audio)) < 0.0001:
            self._set_status("No audio from microphone — check mic settings")
            return

        self._run_voice_from_audio(audio)

    def _run_voice_from_audio(self, audio):
        """Voice Assistant: transcribe audio first, show text, then send to LLM."""
        if self._engine_in_use() or self._backend_switching:
            self._set_status("Busy: wait for the current task to finish")
            return
        # Transcription is a running worker like any other: without the busy
        # flag a second push-to-talk or EXECUTE replaced it mid-run.
        self._busy = True
        self._cancel_event.clear()
        self._execute_btn.setText("CANCEL")
        self._set_status("Transcribing speech...")
        self._pending_voice_audio = audio

        # Step 1: STT only — transcribe and show the text
        svc = get_service()
        worker = PipelineWorker(
            svc, "voice-assistant",
            kwargs={"audio_data": audio, "stt_only": True},
            cancel_event=self._cancel_event,
        )
        worker.result_ready.connect(self._on_stt_result)
        worker.error.connect(self._on_generation_error)
        worker.status_changed.connect(self._set_status)
        self._set_current_worker(worker)
        worker.start()

    def _on_stt_result(self, result):
        """STT finished — show transcription then auto-send to LLM → TTS."""
        if not result.success or not result.content or not result.content.strip():
            self._finish_busy("No speech detected — try again")
            return
        if self._cancel_event.is_set():
            self._finish_busy("Cancelled")
            return

        transcribed = result.content.strip()

        # Show what we heard as a user bubble
        user_bubble = self._chat_view.add_bubble("user")
        user_bubble.add_text(transcribed)
        self.messages.append({"role": "user", "content": transcribed})
        self._chat_view.scroll_to_bottom()

        # Step 2: Send the text through LLM �� TTS
        self._set_status("Thinking...")
        self._busy = True
        self._cancel_event.clear()
        self._execute_btn.setText("CANCEL")
        self._progress_bar.setVisible(True)
        self._progress_bar.setRange(0, 0)

        svc = get_service()
        worker = PipelineWorker(
            svc, "voice-assistant",
            kwargs={"text": transcribed, "play_audio": True},
            cancel_event=self._cancel_event,
        )
        worker.progress.connect(self._on_pipeline_progress)
        worker.result_ready.connect(self._on_voice_result)
        worker.error.connect(self._on_generation_error)
        worker.status_changed.connect(self._set_status)
        self._set_current_worker(worker)
        worker.start()

    def _on_voice_result(self, result):
        """Handle voice assistant LLM → TTS result — show response in chat."""
        self._progress_bar.setVisible(False)

        if not result.success:
            bubble = self._chat_view.add_bubble("assistant")
            bubble.add_text(f"Error: {result.error}")
            self._chat_view.scroll_to_bottom()
            self._finish_busy("Voice pipeline failed")
            return

        response_text = result.metadata.get("response_text", "")

        if response_text:
            bubble = self._chat_view.add_bubble("assistant")
            bubble.add_text(response_text)
            self.messages.append({"role": "assistant", "content": response_text})

            # Show audio player if TTS was generated
            audio_path = result.metadata.get("audio_path") or result.content
            if audio_path and os.path.isfile(str(audio_path)):
                bubble.add_audio(str(audio_path))
                self._audio_player.load_file(str(audio_path))

        self._chat_view.scroll_to_bottom()
        perf = _format_perf_summary(result)
        hint = "Hold Space to talk | Or type and EXECUTE"
        self._finish_busy(f"{perf}  ·  {hint}" if perf else hint)

    def _on_files_dropped(self, paths):
        """Files dropped — show preview if image."""
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                self._preview_viewer.set_image(p)
                self._preview_label.setText(os.path.basename(p))
                self._tabs.setCurrentIndex(1)
                break

    # ═══════════════════════════════════════════════════════════════════
    # ACTIONS
    # ═══════════════════════════════════════════════════════════════════

    def _on_run_selected_actions(self):
        selected = self._action_list.selectedItems()
        if not selected:
            return
        indices = [self._action_list.row(item) for item in selected]
        actions = [self._pending_actions[i] for i in indices
                   if i < len(self._pending_actions)]
        self._run_actions(actions)

    def _on_run_all_actions(self):
        self._run_actions(self._pending_actions[:])

    def _run_actions(self, actions):
        self._action_panel.setVisible(False)
        if not actions:
            return

        worker = ActionWorker(actions)
        worker.output_ready.connect(self._on_action_output)
        worker.error.connect(lambda e: self._set_status(f"Action error: {e}"))
        worker.status_changed.connect(self._set_status)
        # CRITICAL: store the worker on `self`. A QThread that goes out of
        # scope while still running gets garbage-collected mid-execution,
        # which PyQt6 reports as a fatal Qt invariant violation via
        # __fastfail() — visible as Windows exit code 0xC0000409
        # (STATUS_STACK_BUFFER_OVERRUN). Clear the reference and schedule
        # deletion when the thread finishes so we don't leak workers.
        self._current_action_worker = worker
        worker.finished.connect(self._on_action_worker_done)
        worker.start()

    def _on_action_worker_done(self):
        """All actions done — batch outputs into one message and generate."""
        worker = self._current_action_worker
        if worker is not None:
            worker.deleteLater()
            self._current_action_worker = None

        outputs = self._pending_tool_outputs
        self._pending_tool_outputs = []

        if self._shutting_down:
            return
        if self._engine_in_use() or self._backend_switching:
            # Something else owns the engine: never start a second
            # generation on it. The outputs ride along with the next batch.
            self._pending_tool_outputs = outputs
            return
        if not outputs or not self.engine or not self.engine.is_loaded():
            return

        parts = []
        for display, text in outputs:
            parts.append(f"=== {display} ===\n{text}")
        combined = "\n\n".join(parts)

        feedback_msg = (
            "[TOOL OUTPUT — this is automated command output, not a human message]\n\n"
            f"{combined}\n\n"
            "Analyze the output above and tell the user what you found."
        )
        self.messages.append({"role": "user", "content": feedback_msg})
        self._update_system_prompt()

        mode_cfg = MODES["ASSISTANT"]
        ctx = self.engine.get_context_size()
        active_msgs, compact_cut = self._history_for_send(
            ctx, mode_cfg.max_tokens, mode_cfg.context_window)

        self._current_bubble = self._chat_view.add_bubble("assistant")
        self._current_bubble.add_text("")

        worker = GenerationWorker(
            self.engine, active_msgs, mode_cfg.max_tokens,
            mode_cfg.temperature,
            enable_thinking=mode_cfg.enable_thinking,
            cancel_event=self._cancel_event,
            compact_cut=compact_cut,
        )
        worker.compacted.connect(self._on_history_compacted)
        worker.response_received.connect(self._response_batcher.add)
        worker.thinking_received.connect(self._thinking_batcher.add)
        worker.status_changed.connect(self._set_status)
        worker.finished.connect(self._on_generation_finished)
        worker.error.connect(self._on_generation_error)
        self._set_current_worker(worker)
        self._busy = True
        self._execute_btn.setText("CANCEL")
        worker.start()

    def _on_action_output(self, display, output):
        """Display action output and accumulate for batched generation."""
        bubble = self._chat_view.add_bubble("assistant")
        bubble.add_text(f"[Action: {display}]\n{output}")
        self._chat_view.scroll_to_bottom()

        if self.km and output:
            self.km.process_tool_result("shell", display, output)
            update_session_map(self.session_map, "shell", display, output)

        limit = get_tool_output_limit()
        truncated = output if len(output) <= limit else output[:limit] + "\n[...truncated...]"
        self._pending_tool_outputs.append((display, truncated))

    # ═══════════════════════════════════════════════════════════════════
    # UTILITY
    # ═══════════════════════════════════════════════════════════════════

    def _set_current_worker(self, worker):
        """Swap the tracked worker, parking the previous one while its thread
        is still winding down (its result signal arrives before run() has
        fully returned) instead of dropping the last reference to it."""
        old, self._current_worker = self._current_worker, worker
        self._retired_workers = [w for w in self._retired_workers if w.isRunning()]
        if old is not None and old is not worker and old.isRunning():
            self._retired_workers.append(old)

    def _finish_busy(self, status_msg: str):
        self._busy = False
        self._execute_btn.setText("EXECUTE")
        self._set_current_worker(None)
        if self._current_bubble is not None:
            # Size the streamed text to its final length (throttled while
            # streaming, so the tail was never sized).
            self._current_bubble.finalize_stream()
            self._chat_view.scroll_to_bottom()
        self._current_bubble = None
        # Every way a run ends lands here, errors included: a pipeline that
        # raised used to leave the indeterminate bar animating forever.
        self._progress_bar.setVisible(False)
        self._set_status(status_msg)

    def _set_status(self, msg: str):
        self._status_label.setText(msg)

    def _on_refresh(self):
        from core.inference import compress_history
        if len(self.messages) > 2:
            self.messages = compress_history(
                self.messages, MODES["ASSISTANT"].context_window
            )
            self._set_status("History compressed")
        gc.collect()

    def _on_clear(self):
        if self._engine_in_use():
            self._cancel_event.set()
            self._set_status("Busy: cancelling. Press Clear again when it stops")
            return
        self._drop_engine()
        self.messages = [{"role": "system", "content": "You are a helpful AI assistant."}]
        self._set_ctx("chat", 0, 0)
        self._chat_view.clear_chat()
        self._thinking_output.clear()
        self._action_panel.setVisible(False)
        self._pending_actions.clear()
        self._drop_zone.clear()
        self.session_map.clear()
        clear_cache()
        self._set_status("STANDBY")

    def _on_purge(self):
        """Shut Artifex down and purge it (core.purge): chats, agent runs,
        uploads, generated content, the logs that hold chat text, the tool
        cache and the knowledge base. Models and configs stay.

        Runs as a detached process because it has to stop this window (and
        the API, CLI and llama-server) before Windows lets it delete the
        log files they hold open.
        """
        from PyQt6.QtWidgets import QInputDialog
        from core import purge

        rows = purge.preview()
        breakdown = "\n".join(
            f"  • {r['label']}: {r['files']} files, {purge.fmt_bytes(r['bytes'])}"
            for r in rows)
        n_av = purge.kept_avatars()
        avatars = (f"Holo avatars ({n_av}) are kept; type PURGE ALL to erase them too.\n"
                   if n_av else "")
        text, ok = QInputDialog.getText(
            self, "Purge Artifex",
            "This shuts Artifex down (API, this window, CLI, llama-server) and "
            "permanently deletes:\n\n" + breakdown + "\n\n"
            "Models and settings stay. " + avatars + "Type PURGE to confirm:")
        if not ok or text.strip() not in ("PURGE", "PURGE ALL"):
            return
        purge.spawn(delay=1.0, erase_avatars=text.strip() == "PURGE ALL")
        QApplication.quit()

    def _on_vram_relief(self):
        if self._engine_in_use():
            self._set_status("Busy: cancel or wait before releasing VRAM")
            return
        self._drop_engine()
        svc = get_service()
        svc.unload_all()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass
        except Exception as e:
            _log.warning("VRAM cleanup error: %s", e)
        self._set_status("VRAM released")

    def _on_health(self):
        from core.health import run_health_check, format_health_report
        report = run_health_check()
        text = format_health_report(report)
        QMessageBox.information(self, "System Health", text)

    def _on_save_session(self):
        from core.session import save_session
        sessions_dir = os.path.join(BASE_DIR, "sessions")
        os.makedirs(sessions_dir, exist_ok=True)
        path, ok = QFileDialog.getSaveFileName(
            self, "Save Session", sessions_dir,
            "JSON Files (*.json)"
        )
        if ok and path:
            metadata = {
                "model": get_active_model_name(),
                "backend": get_active_backend(),
            }
            smap_data = self.session_map.to_dict() if hasattr(
                self.session_map, "to_dict") else {}
            # Write exactly the file the dialog returned: the folder and the
            # name the user chose (it used to go to sessions/ under a
            # timestamped name whatever was picked).
            session_name = os.path.splitext(os.path.basename(path))[0]
            try:
                saved = save_session(
                    session_name, self.messages, smap_data, metadata,
                    session_dir=os.path.dirname(os.path.abspath(path)),
                    filename=os.path.basename(path))
            except OSError as e:
                self._set_status(f"Could not save session: {e}")
                return
            self._set_status(f"Session saved: {saved}")

    def _on_load_session(self):
        from core.session import load_session
        if self._engine_in_use():
            self._set_status("Busy: cancel or wait before loading a session")
            return
        sessions_dir = os.path.join(BASE_DIR, "sessions")
        os.makedirs(sessions_dir, exist_ok=True)
        path, ok = QFileDialog.getOpenFileName(
            self, "Load Session", sessions_dir,
            "JSON Files (*.json)"
        )
        if ok and path:
            session_name = os.path.splitext(os.path.basename(path))[0]
            # load_session takes the file's PATH and returns a SessionState
            # (it was called with the bare name and read like a dict, so no
            # session ever loaded).
            state = load_session(path)
            if state is not None:
                self.messages = restored_messages(self.messages[0], state.messages)
                self._chat_view.clear_chat()
                for msg in self.messages[1:]:
                    role = msg.get("role", "user")
                    bubble = self._chat_view.add_bubble(role)
                    content = msg.get("content", "")
                    bubble.add_text(content if isinstance(content, str) else str(content))
                self._chat_view.scroll_to_bottom(force=True)
                self._estimate_chat_ctx()
                self._set_status(f"Session loaded: {session_name}")
            else:
                self._set_status(f"Failed to load session: {session_name}")

    def _on_export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Conversation", "",
            "Markdown (*.md);;Text (*.txt)"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                for msg in self.messages[1:]:
                    role = msg.get("role", "unknown").upper()
                    f.write(f"**{role}**\n\n")
                    f.write(f"{msg.get('content', '')}\n\n---\n\n")
            self._set_status(f"Exported to {os.path.basename(path)}")

    def _on_ws_set(self):
        path = self._ws_path.text().strip()
        if not path:
            path = QFileDialog.getExistingDirectory(self, "Select Workspace")
            if path:
                self._ws_path.setText(path)
        if path and os.path.isdir(path):
            if self._set_workspace_path(path, announce=True):
                # Auto-adopt: absorb any prior agent's context from this folder.
                self._auto_adopt_harness(path)

    def _set_workspace_path(self, path: str, announce: bool = True) -> bool:
        """Bind a workspace: km store + process CWD, keeping path fields in sync.

        Changing the process CWD makes (1) the prompt's CWD field, (2) the agent
        tools' relative-path resolution, and (3) ```bash``` subprocess shells all
        operate inside the workspace. The GUI's own files use absolute BASE_DIR
        paths, so this is safe.
        """
        if not (path and os.path.isdir(path) and self.km.set_workspace(path)):
            self._set_status(f"Invalid workspace: {path}")
            return False
        self.km.bind_workspace_store(path)
        os.chdir(path)
        self._ws_path.setText(path)
        if hasattr(self, "_agent_path"):
            self._agent_path.setText(path)
        _log.info("Workspace changed: %s (CWD updated)", path)
        if announce:
            self._set_status(f"Workspace: {path}")
            bubble = self._chat_view.add_bubble("assistant")
            bubble.add_text(f"Workspace set: {path}\n{self.km.get_workspace_summary()}")
        return True

    def _on_ws_scan(self):
        self.km.rescan_workspace()
        summary = self.km.get_workspace_summary()
        self._set_status("Workspace rescanned")
        bubble = self._chat_view.add_bubble("assistant")
        bubble.add_text(f"Workspace rescanned.\n{summary}")

    # ═══════════════════════════════════════════════════════════════════
    # AGENT / HARNESS MODE  (absorb a folder's prior-agent context)
    # ═══════════════════════════════════════════════════════════════════

    HOLO_URL = "http://127.0.0.1:8000/app#holo"

    def _build_holo_tab(self) -> QWidget:
        """The Holo tab lives in the phone web app (WebGL + Web Audio); this
        tab opens it in the default browser on this PC. No web engine is
        bundled with the GUI, so it is not embedded."""
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(12, 12, 12, 12)
        intro = QLabel(
            "<b>Holo</b> is the talking hologram avatar: a 3D, animated picture that "
            "speaks the replies (Piper or Orpheus voices), with avatars made from any "
            "photo. It runs in the Artifex web app, served by the API on this PC.<br><br>"
            "Mouse: drag to turn it, shift- or right-drag to pan, wheel to zoom, "
            "shift+wheel to twist, double-click to reset. The first time, paste your "
            "API key in the web app's Settings (the gear).")
        intro.setWordWrap(True)
        root.addWidget(intro)
        btn = QPushButton("Open Holo in your browser")
        status = QLabel("")
        status.setProperty("class", "dim")
        status.setWordWrap(True)

        def open_holo():
            import urllib.request
            from PyQt6.QtCore import QUrl
            from PyQt6.QtGui import QDesktopServices
            try:
                urllib.request.urlopen(self.HOLO_URL.split("#")[0], timeout=3).close()
            except Exception:
                status.setText("The API isn't answering on 127.0.0.1:8000 with the phone app "
                               "turned on. Start it with start-artifex (ARTIFEX_PHONE_APP=1) first.")
                return
            QDesktopServices.openUrl(QUrl(self.HOLO_URL))
            status.setText("Opened " + self.HOLO_URL)

        btn.clicked.connect(open_holo)
        root.addWidget(btn)
        root.addWidget(status)
        root.addStretch(1)
        return w

    def _build_agent_tab(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(6, 6, 6, 6)
        vsplit = QSplitter(Qt.Orientation.Vertical)

        # ── Harness ingestion (top) ──────────────────────────────────────────
        harness_box = QWidget()
        outer = QVBoxLayout(harness_box)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        intro = QLabel(
            "Point Artifex at a folder another AI agent worked in (Claude, Codex, "
            "Cursor, Gemini, Qwen, Aider, Copilot, Cline, Windsurf, Continue…). "
            "Artifex copies + normalizes their context into <b>.artifex/</b> and "
            "injects it, so this model absorbs the folder the way Claude Code does."
        )
        intro.setWordWrap(True)
        intro.setProperty("class", "dim")
        outer.addWidget(intro)

        row = QHBoxLayout()
        row.addWidget(QLabel("Folder:"))
        self._agent_path = QLineEdit(os.getcwd())
        self._agent_path.setPlaceholderText("Folder to absorb…")
        row.addWidget(self._agent_path, 1)
        self._agent_browse_btn = QPushButton("Browse")
        self._agent_browse_btn.setProperty("class", "secondary")
        self._agent_detect_btn = QPushButton("Detect")
        self._agent_detect_btn.setProperty("class", "secondary")
        self._agent_adopt_btn = QPushButton("Adopt & Inject")
        for b in (self._agent_browse_btn, self._agent_detect_btn, self._agent_adopt_btn):
            row.addWidget(b)
        outer.addLayout(row)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(QLabel("Detected harnesses (uncheck to exclude):"))
        self._agent_list = QListWidget()
        ll.addWidget(self._agent_list, 1)
        self._agent_inject_cb = QCheckBox("Inject absorbed context into the model")
        self._agent_inject_cb.setChecked(True)
        ll.addWidget(self._agent_inject_cb)
        self._agent_global_cb = QCheckBox("Include global configs (~/.claude, ~/.codex…)")
        ll.addWidget(self._agent_global_cb)
        self._agent_resync_btn = QPushButton("Re-sync .artifex")
        self._agent_resync_btn.setProperty("class", "secondary")
        ll.addWidget(self._agent_resync_btn)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("ARTIFEX.md preview (what gets injected):"))
        self._agent_preview = QPlainTextEdit()
        self._agent_preview.setReadOnly(True)
        self._agent_preview.setFont(QFont("Consolas", 9))
        rl.addWidget(self._agent_preview, 1)
        split.addWidget(right)
        split.setSizes([320, 540])
        outer.addWidget(split, 1)

        self._agent_status = QLabel("No folder absorbed yet.")
        self._agent_status.setProperty("class", "dim")
        outer.addWidget(self._agent_status)
        vsplit.addWidget(harness_box)

        # ── Conversation (bottom) ────────────────────────────────────────────
        # A chat with an agent that can act: one transcript, one message box.
        # The first message starts a conversation, a message while it works
        # steers it, a message after the turn continues it.
        run_box = QWidget()
        rb = QVBoxLayout(run_box)
        rb.setContentsMargins(0, 0, 0, 0)
        rb.setSpacing(6)

        opt_row = QHBoxLayout()
        opt_row.addWidget(QLabel("Autonomy:"))
        self._auto_level = QComboBox()
        self._auto_level.addItems(["Manual", "Guided", "Full-auto"])
        self._auto_level.setCurrentText("Guided")
        self._auto_level.setToolTip(
            "Manual: confirm every action\n"
            "Guided: auto-run safe reads, confirm writes / MEDIUM+\n"
            "Full-auto: run everything policy allows (CRITICAL + ratchet still stop it)\n"
            "Applies from the next message on.")
        opt_row.addWidget(self._auto_level)
        opt_row.addWidget(QLabel("Sampling:"))
        self._auto_preset = QComboBox()
        from core.sampling import list_presets
        for name in list_presets():
            self._auto_preset.addItem(name.capitalize())
        self._auto_preset.setCurrentText("Agent")
        self._auto_preset.setToolTip(
            "Sampler preset (core/sampling.py — same contract as "
            "the WebGPU dropdown).\nAgent is tuned for tool-use discipline; "
            "see agent_bench/ for the measurements.")
        opt_row.addWidget(self._auto_preset)
        self._auto_thinking = QCheckBox("Thinking")
        self._auto_thinking.setChecked(True)
        self._auto_thinking.setToolTip(
            "Let the model reason in a <think> block before each action.\n"
            "Costs tokens/latency per round; measurably better tool discipline "
            "on Qwen3.6 (agent_bench).")
        opt_row.addWidget(self._auto_thinking)
        self._auto_plan = QCheckBox("Plan first")
        self._auto_plan.setChecked(False)
        self._auto_plan.setToolTip(
            "Split the first request of a conversation into steps and run each "
            "step in a fresh context\n(core/agent_plan.py). Best for goals with "
            "several parts; measured ~3x\nslower on a single change. A message "
            "sent while it works reaches the current step and is passed to the "
            "later ones; it does not rewrite the plan.")
        opt_row.addWidget(self._auto_plan)
        opt_row.addStretch()
        self._agent_ctx_btn = QPushButton("Folder context")
        self._agent_ctx_btn.setCheckable(True)
        self._agent_ctx_btn.setProperty("class", "secondary")
        self._agent_ctx_btn.setToolTip(
            "Show the panel that absorbs another agent's context from a folder (.artifex).")
        opt_row.addWidget(self._agent_ctx_btn)
        self._auto_new_btn = QPushButton("New")
        self._auto_new_btn.setProperty("class", "secondary")
        self._auto_new_btn.setToolTip("Leave this conversation and start a fresh one.")
        opt_row.addWidget(self._auto_new_btn)
        rb.addLayout(opt_row)

        self._auto_view = ChatView()
        rb.addWidget(self._auto_view, 1)

        status_row = QHBoxLayout()
        self._auto_status = QLabel(self._AUTO_READY)
        self._auto_status.setProperty("class", "hint")
        status_row.addWidget(self._auto_status, 1)
        self._auto_pause_btn = QPushButton("Pause")
        self._auto_pause_btn.setProperty("class", "secondary")
        self._auto_pause_btn.setEnabled(False)
        self._auto_stop_btn = QPushButton("Stop (Esc)")
        self._auto_stop_btn.setProperty("class", "secondary")
        self._auto_stop_btn.setEnabled(False)
        self._auto_stop_btn.setToolTip(
            "Interrupt now: the reply or command in progress is cut off, the "
            "conversation stays, and your next message continues it.")
        status_row.addWidget(self._auto_pause_btn)
        status_row.addWidget(self._auto_stop_btn)
        rb.addLayout(status_row)

        input_row = QHBoxLayout()
        self._auto_input = ComposerEdit()
        self._auto_input.setPlaceholderText(
            "Message the agent…   Enter sends · Shift+Enter new line · Esc interrupts")
        input_row.addWidget(self._auto_input, 1)
        self._auto_run_btn = QPushButton("Send")
        self._auto_run_btn.setProperty("class", "primary")
        self._auto_run_btn.setFixedHeight(58)
        input_row.addWidget(self._auto_run_btn)
        rb.addLayout(input_row)
        vsplit.addWidget(run_box)

        # The folder-absorb panel stays out of the way until asked for.
        harness_box.setVisible(False)
        vsplit.setSizes([300, 520])
        root.addWidget(vsplit)

        self._auto_clock = QTimer(self)
        self._auto_clock.setInterval(1000)
        self._auto_clock.timeout.connect(self._auto_tick)
        from PyQt6.QtGui import QShortcut, QKeySequence
        self._auto_esc = QShortcut(QKeySequence("Esc"), run_box)
        self._auto_esc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._auto_esc.activated.connect(self._on_auto_stop)

        # Wire — harness
        self._agent_browse_btn.clicked.connect(self._on_agent_browse)
        self._agent_detect_btn.clicked.connect(self._on_agent_detect)
        self._agent_adopt_btn.clicked.connect(self._on_agent_adopt)
        self._agent_resync_btn.clicked.connect(self._on_agent_adopt)  # re-sync = re-adopt
        self._agent_inject_cb.toggled.connect(self._on_agent_inject_toggle)
        self._agent_ctx_btn.toggled.connect(harness_box.setVisible)
        # Wire — conversation
        self._auto_run_btn.clicked.connect(self._on_auto_run)
        self._auto_input.submitted.connect(self._on_auto_run)
        self._auto_input.escaped.connect(self._on_auto_stop)
        self._auto_pause_btn.clicked.connect(self._on_auto_pause)
        self._auto_stop_btn.clicked.connect(self._on_auto_stop)
        self._auto_new_btn.clicked.connect(self._on_auto_new)
        return w

    def _refresh_agent_list(self, report):
        self._agent_last_report = report
        self._agent_list.clear()
        if report.is_empty:
            item = QListWidgetItem("(no known harness config found)")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self._agent_list.addItem(item)
            return
        for h in report.hits:
            n = len(h.files)
            item = QListWidgetItem(f"{h.spec.name}  ·  {n} file{'s' if n != 1 else ''}")
            item.setData(Qt.ItemDataRole.UserRole, h.spec.id)
            item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked)
            item.setToolTip(h.spec.note + "\n" + "\n".join(f.relpath for f in h.files))
            self._agent_list.addItem(item)

    def _agent_include(self):
        """Set of checked tool ids, or None when nothing was detected."""
        if not self._agent_last_report or self._agent_last_report.is_empty:
            return None
        ids = []
        for i in range(self._agent_list.count()):
            item = self._agent_list.item(i)
            tid = item.data(Qt.ItemDataRole.UserRole)
            if tid and item.checkState() == Qt.CheckState.Checked:
                ids.append(tid)
        return set(ids)

    def _on_agent_browse(self):
        path = QFileDialog.getExistingDirectory(
            self, "Select folder to absorb", self._agent_path.text() or os.getcwd())
        if path:
            self._agent_path.setText(path)
            self._on_agent_detect()

    def _on_agent_detect(self):
        from core import harness
        path = self._agent_path.text().strip()
        if not (path and os.path.isdir(path)):
            self._agent_status.setText("Folder not found.")
            return
        report = harness.detect(path)
        self._refresh_agent_list(report)
        self._agent_preview.setPlainText(
            harness.preview(report) if not report.is_empty else "(nothing to inject)")
        adopted = " · already adopted" if harness.is_adopted(path) else ""
        self._agent_status.setText(report.summary() + adopted + " — click Adopt & Inject.")

    def _on_agent_adopt(self):
        from core import harness
        path = self._agent_path.text().strip()
        if not (path and os.path.isdir(path)):
            self._agent_status.setText("Folder not found.")
            return
        # Align cwd / km / tools with the folder being absorbed.
        self._set_workspace_path(path, announce=False)
        if self._agent_last_report is None:
            self._refresh_agent_list(harness.detect(path))
        try:
            res = harness.adopt(path, include=self._agent_include(),
                                 include_global=self._agent_global_cb.isChecked())
        except Exception as e:
            _log.exception("harness adopt failed")
            self._agent_status.setText(f"Adopt failed: {e}")
            return
        self._agent_inject_on = self._agent_inject_cb.isChecked()
        self._agent_inject_text = harness.load_injection(path) if self._agent_inject_on else ""
        self._refresh_agent_list(harness.detect(path))
        self._agent_preview.setPlainText(harness.load_injection(path) or "(nothing to inject)")
        self._update_system_prompt()
        tools = ", ".join(name for _, name, _ in res.tools) or "none"
        self._agent_status.setText(
            f"Adopted → .artifex · {tools} · ~{res.injected_token_estimate} tokens "
            f"{'injected' if self._agent_inject_on else '(injection OFF)'}")
        self._set_status(f"Harness absorbed: {tools}")

    def _on_agent_inject_toggle(self, on: bool):
        from core import harness
        self._agent_inject_on = on
        path = self._agent_path.text().strip()
        if on and path and harness.is_adopted(path):
            self._agent_inject_text = harness.load_injection(path)
        elif not on:
            self._agent_inject_text = ""
        self._update_system_prompt()
        self._agent_status.setText(
            "Injection ON — absorbed context is in the system prompt."
            if on else "Injection OFF — absorbed context withheld.")

    def _auto_adopt_harness(self, path: str):
        """Auto-detect + adopt prior-agent context when a workspace is set (best-effort)."""
        from core import harness
        try:
            report = harness.detect(path)
            if hasattr(self, "_agent_list"):
                self._refresh_agent_list(report)
            if report.is_empty:
                if hasattr(self, "_agent_preview"):
                    self._agent_preview.setPlainText("(no known harness config found)")
                    self._agent_status.setText("No prior-agent config found in this folder.")
                return
            res = harness.adopt(path)
            self._agent_inject_text = harness.load_injection(path) if self._agent_inject_on else ""
            if hasattr(self, "_agent_preview"):
                self._agent_preview.setPlainText(harness.load_injection(path) or "")
            self._update_system_prompt()
            tools = ", ".join(name for _, name, _ in res.tools)
            if hasattr(self, "_agent_status"):
                self._agent_status.setText(
                    f"Auto-adopted · {tools} · ~{res.injected_token_estimate} tokens "
                    f"{'injected' if self._agent_inject_on else '(injection OFF)'}")
            bubble = self._chat_view.add_bubble("assistant")
            bubble.add_text(
                f"Absorbed prior-agent context from this folder → .artifex\n"
                f"Tools: {tools} · ~{res.injected_token_estimate} tokens "
                f"{'injected into context.' if self._agent_inject_on else '(injection OFF).'}")
        except Exception as e:
            _log.warning("auto-adopt harness failed: %s", e)

    # ── agent conversation ──────────────────────────────────────────────────
    #
    # One AgentRunner, one history and one RunControl last for the whole
    # conversation (pinned notes and "always" approvals with them); each
    # message the user sends while it is idle is a turn, run on its own
    # AutonomousWorker thread.

    _AUTO_READY = "Ready. Ask for something done in this folder."

    def _auto_insert(self, target, text: str):
        cur = target.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        cur.insertText(text)
        target.setTextCursor(cur)
        target.ensureCursorVisible()

    def _auto_note(self, text: str, kind: str = ""):
        """A dim one-line notice in the conversation (compaction, git, ...)."""
        lab = QLabel(text.rstrip("\n"))
        lab.setWordWrap(True)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lab.setProperty("class", "agentNote")
        if kind:
            lab.setProperty("kind", kind)
        self._auto_view.add_item(lab)
        return lab

    def _auto_user_bubble(self, text: str, pending: bool = False):
        bubble = self._auto_view.add_bubble("user")
        bubble.add_text(text)
        if pending:
            bubble.set_pending(True)
        return bubble

    def _auto_stream_text(self, text: str):
        """Batched reply tokens -> the live bubble (made on the first one)."""
        if self._auto_live is None:
            self._auto_live = self._auto_view.add_bubble("assistant")
            self._auto_live.add_text("")
        self._auto_live.append_text(text)
        self._auto_view.scroll_to_bottom()

    def _auto_set_phase(self, text: str):
        if text != self._auto_phase_text:
            self._auto_phase_text = text
            self._auto_tick()

    def _auto_tick(self):
        if not self._auto_running:
            return
        secs = max(0, int(time.monotonic() - self._auto_t0))
        line = f"◌ {self._auto_phase_text or 'Working'}…  {secs // 60}:{secs % 60:02d}"
        if self._auto_tokens:
            n = self._auto_tokens
            line += f"  ·  {n if n < 1000 else f'{n / 1000:.1f}k'} tok"
        self._auto_status.setText(line + "   ·   Esc to interrupt")

    def _auto_set_working(self, on: bool):
        self._auto_pause_btn.setEnabled(on)
        self._auto_pause_btn.setText("Pause")
        self._auto_stop_btn.setEnabled(on)
        if on:
            self._auto_t0 = time.monotonic()
            self._auto_tokens = 0
            self._auto_phase_text = "Starting"
            self._auto_clock.start()
            self._auto_tick()
        else:
            self._auto_clock.stop()

    def _on_auto_run(self):
        """Send: start a turn, or - while one is working - steer it."""
        from core.agent_loop import AutonomyLevel, RunConfig, RunControl
        text = self._auto_input.toPlainText().strip()
        if not text:
            return
        if self._auto_running:
            self._auto_input.clear()
            self._auto_steer(text)
            return
        if self._engine_in_use() or self._backend_switching:
            self._auto_status.setText("Busy — the model is in use. Send again when it is free.")
            return

        level = {"Manual": AutonomyLevel.MANUAL, "Guided": AutonomyLevel.GUIDED,
                 "Full-auto": AutonomyLevel.FULL_AUTO}[self._auto_level.currentText()]

        # Full-auto: one-time arm confirmation per session (skipped if the
        # ARTIFEX_AGENT_KEY power-user unlock is already set).
        if (level == AutonomyLevel.FULL_AUTO and not self._auto_armed_full
                and not os.environ.get("ARTIFEX_AGENT_KEY")):
            resp = QMessageBox.warning(
                self, "Arm Full-auto?",
                "Full-auto runs every policy-allowed action with no per-action "
                "approval. CRITICAL actions (rm -rf, force-push, curl|bash…) and "
                "the self-modification ratchet still stop it.\n\nProceed?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if resp != QMessageBox.StandardButton.Yes:
                self._auto_status.setText("Full-auto cancelled.")
                return
            self._auto_armed_full = True

        if self.engine is None:
            self.engine = create_engine()

        runner = self._auto_runner
        if runner is None:
            # A new conversation. It starts from a private copy of the chat
            # (so the agent knows what was said there) and stays separate.
            self._auto_control = RunControl()
            cfg = RunConfig.default(level)
            cfg.interactive = True
            cfg.plan = "auto" if self._auto_plan.isChecked() else "off"
            self._auto_history = [dict(m) for m in self.messages]
            self._auto_planned = cfg.plan == "auto"
        else:
            cfg = runner.config
            self._auto_control.reset()
            self._auto_planned = False
        cfg.autonomy = level
        cfg.sampler_preset = self._auto_preset.currentText().lower()
        cfg.enable_thinking = self._auto_thinking.isChecked()
        # Same default as the API's agent runs (api/agent_api.py): a template
        # default of xhigh can think past the whole completion budget and
        # return nothing (see RunConfig.reasoning_effort).
        cfg.reasoning_effort = "medium"
        # One round = thinking plus every tool call, and write_file carries
        # the whole file: the chat mode's 2-4K default ran out mid-file
        # (llama-server 500 "Failed to parse tool call arguments as JSON").
        from core.agent_loop import agent_reply_tokens
        try:
            _ctx = int(self.engine.get_context_size() or 0) if self.engine else 0
        except Exception:
            _ctx = 0
        cfg.max_tokens = agent_reply_tokens(_ctx)

        # Built once per turn, here on the UI thread: the knowledge and
        # session-map text it holds change as tools run, and a system prompt
        # that changed every round threw the server's prompt cache away.
        try:
            base_prompt = self._base_system_prompt()
        except Exception as e:
            _log.warning("agent base prompt failed: %s", e)
            base_prompt = ""

        self._auto_input.clear()
        self._auto_user_bubble(text)
        self._auto_worker = AutonomousWorker(
            self.engine, text, self._auto_history,
            build_system_prompt=lambda: base_prompt,
            km=self.km, session_map=self.session_map,
            config=cfg, control=self._auto_control, runner=runner)
        self._auto_runner = getattr(self._auto_worker, "runner", None)
        self._auto_worker.agent_event.connect(self._on_auto_event)
        self._auto_worker.approval_required.connect(self._on_auto_approval)
        self._auto_worker.run_finished.connect(self._on_auto_finished)
        self._auto_worker.finished.connect(self._on_auto_worker_cleanup)

        self._auto_running = True
        self._auto_set_working(True)
        self._auto_worker.start()

    def _auto_steer(self, text: str):
        """A message sent while the agent works. It answers an open approval
        (no-and-why for an action, carry-on-and for a pause); otherwise the
        loop reads it at its next step."""
        from core.agent_loop import Decision
        bubble = self._auto_user_bubble(text, pending=True)
        self._auto_pending.append((text, bubble))
        card = self._auto_card
        if card is not None and not card.answered and self._auto_worker:
            gate = card.is_gate
            if gate and text.lower() in ("stop", "s", "n", "no", "cancel", "abort", "halt"):
                # "stop" typed at a pause means stop, not "carry on and stop".
                self._auto_pending.pop()
                self._auto_view.remove_item(bubble)
                self._on_auto_stop()
                return
            card.mark("continued" if gate else "denied")
            self._auto_card = None
            self._auto_worker.resolve(Decision.APPROVE if gate else Decision.DENY, text)
            self._set_status("Agent working")
            return
        self._auto_control.inject_message(text)
        if self._auto_planned and not self._auto_plan_noted:
            self._auto_plan_noted = True
            self._auto_note("Plan-first run: your message reaches the step in progress "
                            "and is passed on to the later steps; it does not rewrite "
                            "the plan.", "warn")

    def _auto_confirm_pending(self, text: str) -> bool:
        """The loop read a queued message: un-dim it, at the point it was read."""
        for n, (sent, bubble) in enumerate(self._auto_pending):
            if sent == text:
                del self._auto_pending[n]
                bubble.set_pending(False)
                self._auto_view.move_to_end(bubble)
                return True
        return False

    def _on_auto_pause(self):
        if not self._auto_control or not self._auto_running:
            return
        if self._auto_control.paused:
            self._auto_control.resume()
            self._auto_pause_btn.setText("Pause")
            self._auto_clock.start()
            self._auto_tick()
        else:
            self._auto_control.request_pause()
            self._auto_pause_btn.setText("Resume")
            self._auto_clock.stop()
            self._auto_status.setText("Paused — it stops before its next step.")

    def _on_auto_stop(self):
        """Interrupt the turn. The conversation stays; the next message
        continues it."""
        if not (self._auto_control and self._auto_running):
            return
        from core.agent_loop import Decision
        self._auto_control.request_stop()
        self._auto_set_phase("Interrupting")
        card = self._auto_card
        if card is not None and not card.answered:
            card.mark("stopped")
            self._auto_card = None
            if self._auto_worker:
                self._auto_worker.resolve(Decision.STOP)

    def _on_auto_new(self):
        if self._auto_running:
            self._auto_status.setText("It is still working — press Stop first.")
            return
        self._auto_runner = None
        self._auto_history = None
        self._auto_control = None
        self._auto_live = self._auto_row = self._auto_card = self._auto_bubble = None
        self._auto_pending = []
        self._auto_last_text = ""
        self._auto_plan_noted = False
        self._auto_view.clear_chat()
        self._set_ctx("agent", 0, 0)
        self._auto_status.setText(self._AUTO_READY)
        self._auto_input.setFocus()

    def _auto_finish_reply(self, ev):
        """The round's reply is complete: the thinking fold (kept after the
        round) and the text, rendered as markdown."""
        text = (ev.text or "").strip()
        thinking = getattr(ev, "thinking", "") or ""
        bubble, self._auto_live = self._auto_live, None
        if not text and not thinking:
            if bubble is not None:
                self._auto_view.remove_item(bubble)
            return
        if bubble is None:
            bubble = self._auto_view.add_bubble("assistant")
        if thinking:
            bubble.add_widget(ThinkFold(thinking, getattr(ev, "think_s", 0.0) or 0.0),
                              top=True)
        bubble.set_markdown(text)
        self._auto_bubble = (bubble, text) if text else None
        if text:
            self._auto_last_text = text
        self._auto_view.scroll_to_bottom()

    def _auto_trim_bubble(self):
        """The reply called a tool: its bubble keeps the prose only, the tool
        row under it shows the call."""
        held, self._auto_bubble = self._auto_bubble, None
        if not held:
            return
        bubble, raw = held
        prose = strip_tool_syntax(raw)
        if prose != raw:
            bubble.set_markdown(prose)

    def _on_auto_event(self, ev):
        k = ev.kind
        # Stream chunks are batched (20 updates/s at most); anything else
        # flushes them first so the conversation keeps its order.
        if k == "assistant_chunk":
            self._auto_log_batcher.add(ev.text or "")
            self._auto_set_phase("Writing")
            return
        if k == "thinking_chunk":
            self._auto_think_batcher.add(ev.text or "")
            self._auto_set_phase("Thinking")
            return
        self._auto_log_batcher.flush_now()
        self._auto_think_batcher.flush_now()
        row = self._auto_row
        if k == "round_start":
            self._auto_row = None
            self._auto_bubble = None
            self._auto_set_phase("Thinking")
            if ev.round and ev.round > 1:
                # Keep rounds apart in the live thinking pane.
                self._auto_think_batcher.add("\n\n")
        elif k == "user_message":
            if not self._auto_confirm_pending(ev.text or ""):
                self._auto_user_bubble(ev.text or "")
        elif k == "assistant_message":
            self._auto_finish_reply(ev)
            stats = getattr(ev, "stats", None) or {}
            self._auto_tokens += int(stats.get("completion_tokens") or 0)
        elif k == "context":
            st = getattr(ev, "stats", None) or {}
            self._set_ctx("agent", st.get("used"), st.get("window"), st.get("estimated"))
        elif k == "action_proposed":
            self._auto_trim_bubble()
            risk = getattr(ev.decision, "risk_level", None)
            self._auto_row = self._auto_view.add_item(ToolRow(
                ev.action.type, ev.action.display, full_request(ev.action),
                risk.name if risk is not None else ""))
        elif k == "action_started":
            if row is not None:
                row.set_state("▶", "run")
            self._auto_set_phase(f"Running {ev.action.type}")
        elif k == "action_result":
            out = (ev.output or "").strip()
            n = len(out.splitlines())
            if row is not None:
                row.set_state("✓" if ev.success else "✗", "ok" if ev.success else "bad",
                              f"{n} line{'' if n == 1 else 's'}" if n else "no output")
                row.set_output(out, failed=not ev.success)
            self._auto_row = None
        elif k == "blocked":
            if row is not None:
                row.set_state("⊘", "bad", "blocked")
                row.set_reason(f"BLOCKED: {ev.reason}")
            self._auto_row = None
        elif k == "denied":
            if row is not None:
                row.set_state("⊘", "", "skipped")
            self._auto_row = None
        elif k == "breaker_tripped":
            self._auto_note(f"⚡ circuit breaker: {ev.reason}", "warn")
        elif k == "gate_pause":
            self._auto_note(f"⏸ checkpoint: {ev.reason}", "warn")
        elif k == "compacted":
            self._auto_note(f"⤵ context compacted: {ev.reason}")
        elif k == "git":
            self._auto_note(f"[git] {ev.text}")
        elif k == "approval_remembered":
            self._auto_note(f"✓ {ev.text}")
        elif k == "auto_approved":
            self._auto_note(f"✓ auto-approved: {ev.reason}")
        elif k == "format_retry":
            self._auto_note(f"nudged the model: {ev.reason}", "warn")
        elif k == "error":
            self._auto_note(f"! error: {ev.reason}", "bad")
        elif k == "stopped":
            self._auto_note(f"■ stopped: {ev.reason}", "warn")
        elif k == "plan":
            self._auto_note("☰ plan:\n" + "\n".join(
                "   " + line for line in (ev.text or "").splitlines()))
        elif k == "step":
            self._auto_note(f"▶ {ev.text}")
        elif k == "step_done":
            self._auto_note(f"✓ step done: {(ev.summary or '')[:200]}", "good")
        elif k == "step_stopped":
            self._auto_note(f"■ step stopped: {ev.reason}", "warn")
        elif k == "verify":
            first = (ev.text or "").splitlines()[0] if ev.text else ""
            self._auto_note(f"[auto-check] {first}", "good" if ev.success else "warn")
        elif k == "note":
            self._auto_note(f"📌 note: {ev.text}")
        elif k in ("attempt", "attempts", "judge"):
            self._auto_note(f"◆ {ev.text}")
        elif k == "done":
            # A turn that ended on a plain reply already showed it; a summary
            # that came another way (the finish tool, a planned run) has not.
            summary = (ev.summary or "").strip()
            if summary and summary != self._auto_last_text:
                self._auto_last_text = summary
                self._auto_view.add_bubble("assistant").set_markdown(summary)

    def _on_auto_approval(self, payload):
        action = payload.get("action")
        decision = payload.get("decision")
        reason = payload.get("reason") or ""
        if action is not None:
            risk = getattr(decision, "risk_level", None)
            why = [f"risk {risk.name}"] if risk is not None else []
            policy = reason or getattr(decision, "reason", "") or ""
            if policy:
                why.append(policy)
            card = ApprovalCard(f"{action.type}  {full_request(action)}",
                                " — ".join(why), gate=False)
            if self._auto_row is not None:
                self._auto_row.set_state("?", "")
        else:
            # Gate / circuit-breaker pause: nothing to remember or deny.
            card = ApprovalCard(reason or "It is waiting on you.", gate=True)
        card.decided.connect(self._auto_resolve)
        self._auto_card = self._auto_view.add_item(card, follow=True)
        self._auto_set_phase("Waiting for your approval")
        self._set_status("The agent is waiting for your approval (AGENT tab)")

    def _auto_resolve(self, which: str):
        from core.agent_loop import Decision
        card, self._auto_card = self._auto_card, None
        if card is not None:
            card.mark({"approve": "continued" if card.is_gate else "approved",
                       "always": "always", "deny": "denied",
                       "stop": "stopped"}.get(which, "answered"))
        if self._auto_worker:
            self._auto_worker.resolve(
                {"approve": Decision.APPROVE, "always": Decision.APPROVE_ALWAYS,
                 "deny": Decision.DENY,
                 "stop": Decision.STOP}.get(which, Decision.APPROVE))
        self._auto_set_phase("Working")
        self._set_status("Agent working")

    def _on_auto_finished(self, result):
        self._auto_log_batcher.flush_now()
        self._auto_think_batcher.flush_now()
        if self._auto_live is not None:        # a reply that never completed
            self._auto_live.finalize_stream()
            self._auto_live = None
        if self._auto_row is not None:
            self._auto_row.set_state("■", "", "interrupted")
            self._auto_row = None
        if self._auto_card is not None:
            self._auto_card.mark("closed")
            self._auto_card = None
        # Messages the turn never read (it was interrupted first) go back in
        # the box; a turn that ends by itself keeps going on them instead.
        if self._auto_pending:
            left = [t for t, _ in self._auto_pending]
            for _, bubble in self._auto_pending:
                self._auto_view.remove_item(bubble)
            self._auto_pending = []
            cur = self._auto_input.toPlainText()
            self._auto_input.setPlainText((cur + "\n" if cur else "") + "\n".join(left))
        self._auto_running = False
        self._auto_set_working(False)
        status = str(result.status or "")
        if status.startswith("error"):
            self._auto_note(f"! {result.summary or status}", "bad")
        tail = f"  ({result.rounds} rounds, {result.actions_run} actions)"
        if status.startswith("done"):
            self._auto_status.setText("Ready — reply to continue." + tail)
        elif status == "stopped:user":
            self._auto_status.setText("Interrupted — reply to continue." + tail)
        else:
            self._auto_status.setText(
                f"Stopped ({status.replace('stopped:', '')}) — reply to continue." + tail)
        self._set_status("Agent turn finished")
        self._auto_view.scroll_to_bottom()

    def _on_auto_worker_cleanup(self):
        w = self._auto_worker
        if w is not None:
            w.deleteLater()
            self._auto_worker = None

    def _on_copy(self):
        """Copy last assistant response to clipboard."""
        # Find last assistant message
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant":
                QApplication.clipboard().setText(msg.get("content", ""))
                self._set_status("Copied to clipboard")
                return
        self._set_status("Nothing to copy")

    def _base_system_prompt(self) -> str:
        """The assistant system prompt with full context (workspace, knowledge,
        session map, absorbed .artifex). The autonomous loop wraps this with its
        own preamble + goal, so this stays preamble-free."""
        from core.prompts import build_assistant_prompt
        profile = get_context_profile()
        return build_assistant_prompt(
            self._system_info, os.getcwd(),
            workspace_text=self.km.get_workspace_summary(
                max_tokens=profile.workspace_token_budget),
            knowledge_text=self.km.render_for_prompt(
                token_budget=profile.knowledge_token_budget),
            session_map_text=self.session_map.render(
                token_budget=profile.session_map_token_budget),
            agent_context=(self._agent_inject_text if self._agent_inject_on else ""),
        )

    def _update_system_prompt(self, mode: str = "ASSISTANT"):
        """Refresh self.messages[0] with the current full-context system prompt."""
        try:
            self.messages[0]["content"] = self._base_system_prompt()
        except Exception as e:
            _log.warning("System prompt update failed: %s", e)

    # ═══════════════════════════════════════════════════════════════════
    # RESOURCE MONITOR
    # ═══════════════════════════════════════════════════════════════════

    def _setup_resource_timer(self):
        # Sampled on a worker thread (ui.qt_workers.ResourceMonitor). The
        # VRAM figure is device-wide, all processes (DXGI/PDH on Windows):
        # the old torch.cuda.memory_allocated() only counted this process's
        # own tensors, so it read ~0 with a llama-server or Ollama model
        # loaded, and it needed torch, which chat-only installs don't have.
        self._resource_monitor = ResourceMonitor(interval_s=3.0)
        self._resource_monitor.sample.connect(self._on_resource_sample)
        self._resource_monitor.start()

    def _on_resource_sample(self, data):
        parts = []
        vram = data.get("vram")
        if vram:
            used, total, frac, detail = vram
            parts.append(f"VRAM (all apps): {detail}")
            self._meters["VRAM"].set_value(frac, f"{used:.1f}/{total:.0f}G")
        ram = data.get("ram")
        if ram:
            ram_used, ram_total, ram_frac = ram
            parts.append(f"RAM: {ram_used:.1f}/{ram_total:.0f}GB")
            self._meters["RAM"].set_value(ram_frac, f"{ram_used:.1f}/{ram_total:.0f}G")
        cpu = data.get("cpu")
        if cpu is not None:
            parts.append(f"CPU: {cpu:.0f}%")
            self._meters["CPU"].set_value(cpu / 100, f"{cpu:.0f}%")

        tip = " | ".join(parts)
        for meter in self._meters.values():
            meter.setToolTip(tip)

    # ═══════════════════════════════════════════════════════════════════
    # SHUTDOWN
    # ═══════════════════════════════════════════════════════════════════

    def closeEvent(self, event):
        self.hide()            # disappear at once; the wait below is short
        self._shutdown()
        super().closeEvent(event)

    def _shutdown(self):
        """Stop every worker before the window (and its QThreads) go away.

        Runs once, from closeEvent or QApplication.aboutToQuit. Without it a
        close during a generation, pipeline or autonomous run destroyed
        running QThreads at interpreter teardown, which aborts the process.
        """
        if self._shutting_down:
            return
        self._shutting_down = True

        # Ask everything to stop.
        self._cancel_event.set()
        if self._auto_control is not None:
            self._auto_control.request_stop()
        if self._auto_worker is not None:
            try:
                from core.agent_loop import Decision
                self._auto_worker.resolve(Decision.STOP)   # a pending approval
            except Exception as e:
                _log.debug("auto worker stop: %s", e)
        monitor = getattr(self, "_resource_monitor", None)
        if monitor is not None:
            monitor.stop()
        for stream in (getattr(self, "_ptt_stream", None),
                       getattr(self._mic_recorder, "_stream", None)):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._ptt_stream = None

        # Give them a moment (one shared deadline, not one each).
        workers = [self._current_worker, self._current_action_worker,
                   self._auto_worker, self._backend_worker, monitor,
                   *self._retired_workers]
        still_running = wait_for_workers(workers, timeout_s=5.0)

        if not still_running:
            self._drop_engine()
            return

        # Something would not stop in time (a model mid-load, a tool action
        # mid-command). Tearing down a running QThread aborts the process
        # with no log, so leave deliberately instead: flush the logs and
        # exit. Model servers started here die with this process
        # (core.proc_tree.tie_children_to_this_process).
        _log.warning("Closing with %d worker(s) still running: exiting now",
                     len(still_running))
        import logging
        for handler in logging.getLogger().handlers:
            try:
                handler.flush()
            except Exception:
                pass
        os._exit(0)

    # ═══════════════════════════════════════════════════════════════════
    # PUSH-TO-TALK (hold Space in Voice Assistant mode)
    # ═══════════════════════════════════════════════════════════════════

    def keyPressEvent(self, event):
        """Hold Space to start recording in Voice Assistant mode."""
        if (event.key() == Qt.Key.Key_Space
                and not event.isAutoRepeat()
                and self._mode_combo.currentText() == "Voice Assistant"
                and not self._prompt_input.hasFocus()
                and not self._ptt_active
                and not self._engine_in_use()
                and not self._backend_switching):
            self._ptt_active = True
            self._ptt_audio_data = []
            self._ptt_stream = None
            try:
                import sounddevice as sd
                self._ptt_stream = sd.InputStream(
                    samplerate=16000, channels=1, dtype="float32",
                    callback=self._ptt_audio_callback, blocksize=1024,
                )
                self._ptt_stream.start()
                self._set_status("Listening... (release Space to send)")
                self._set_recording_look(True)
                self._mic_recorder._status_label.setText("Recording...")
            except Exception as e:
                self._ptt_active = False
                self._set_status(f"Mic error: {e}")
            return
        super().keyPressEvent(event)

    def _ptt_audio_callback(self, indata, frames, time_info, status):
        """Collect audio samples during push-to-talk."""
        self._ptt_audio_data.append(indata.copy())

    def keyReleaseEvent(self, event):
        """Release Space to stop recording and auto-send."""
        if (event.key() == Qt.Key.Key_Space
                and not event.isAutoRepeat()
                and self._ptt_active):
            self._ptt_active = False

            # Stop the stream
            if self._ptt_stream:
                self._ptt_stream.stop()
                self._ptt_stream.close()
                self._ptt_stream = None

            self._set_recording_look(False)
            self._mic_recorder._status_label.setText("Ready")

            if not self._ptt_audio_data:
                self._set_status("No audio captured")
                return

            # Convert to numpy and send directly to voice pipeline
            import numpy as np
            audio = np.concatenate(self._ptt_audio_data, axis=0).flatten()

            if np.max(np.abs(audio)) < 0.01:
                self._set_status("No speech detected — try again")
                return

            self._set_status("Processing speech...")
            self._run_voice_from_audio(audio)
            return
        super().keyReleaseEvent(event)
