"""Desktop GUI context meter (CTX in the status bar): the real methods run
against a stand-in window, as in test_qt_gui_guards. Skipped without PyQt6."""
import os
import types
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets", exc_type=ImportError)
pytest.importorskip("PyQt6.QtMultimedia", exc_type=ImportError)
try:
    import ui.qt_gui as gui
except Exception as e:
    pytest.skip(f"ui.qt_gui not importable here: {e}", allow_module_level=True)
from core.agent_loop import AgentEvent

W = gui.ArtifexMainWindow
_REAL = ("_ctx_tab", "_set_ctx", "_engine_window", "_estimate_chat_ctx",
         "_note_chat_ctx", "_show_ctx", "_on_auto_event")


def make_win(tab="CHAT", ctx=65536, stats=None):
    win = MagicMock()
    win._ctx_use = {"chat": None, "agent": None}
    win._tabs.tabText.return_value = tab
    win.engine = MagicMock()
    win.engine.get_context_size.return_value = ctx
    win.engine._last_gen_stats = stats
    win.messages = [{"role": "system", "content": "S"}]
    win._auto_row = None
    for name in _REAL:
        setattr(win, name, types.MethodType(getattr(W, name), win))
    return win


def last_meter(win):
    return win._ctx_meter.set_value.call_args.args


def test_chat_turn_measured_from_the_engine():
    win = make_win(stats={"prompt_tokens": 12000, "completion_tokens": 595})
    win._note_chat_ctx()
    frac, text = last_meter(win)
    assert text == "12.3K/64K" and abs(frac - 12595 / 65536) < 1e-9
    assert "51.7K left" in win._ctx_meter.setToolTip.call_args.args[0]


def test_chat_turn_estimated_when_the_engine_counts_nothing():
    win = make_win(stats=None)
    win.messages.append({"role": "user", "content": "x" * 4000})
    win._note_chat_ctx()
    assert last_meter(win)[1].startswith("~")


def test_meter_follows_the_tab_and_resets():
    win = make_win(tab="AGENT")
    win._set_ctx("chat", 1000, 8192)
    assert last_meter(win) == (None, "--")          # AGENT tab: its own (empty) conversation
    win._on_auto_event(AgentEvent("context", round=3,
                                  stats={"used": 7000, "window": 8192, "left": 1192,
                                         "estimated": False}))
    frac, text = last_meter(win)
    assert text == "6.8K/8K" and frac > 0.85
    win._tabs.tabText.return_value = "CHAT"
    win._show_ctx()
    assert last_meter(win)[1] == "1000/8K"
    win._set_ctx("chat", 0, 0)                       # Clear
    assert last_meter(win) == (None, "--")
