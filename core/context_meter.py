"""How much of the context window a chat or an agent run has used.

Every front end shows the same thing: tokens in the conversation (what the
model reads next turn), the window, what is left, and a bar. This module is
the arithmetic and the wording, so the CLI, the desktop GUI and the agent
loop agree; the web pages (api/static/app.html, webgpu) carry a copy of the
same few lines in JavaScript.

"Used" is the last request's prompt plus its reply: the whole conversation is
sent again on every turn (and every agent round), so the newest request is
the conversation's size. Summing prompt_tokens over turns would count the
same history again each time.
"""
from __future__ import annotations

# Same thresholds as the GUI's HudMeter colors: yellow from 60%, red from 85%.
WARN_AT = 0.60
FULL_AT = 0.85


def measure(used, window) -> dict:
    """{"used", "window", "left", "frac"}; window 0 = unknown (frac None)."""
    used = max(int(used or 0), 0)
    window = max(int(window or 0), 0)
    if window <= 0:
        return {"used": used, "window": 0, "left": 0, "frac": None}
    return {"used": used, "window": window, "left": max(window - used, 0),
            "frac": min(used / window, 1.0)}


def turn_used(stats) -> int:
    """Tokens in the conversation after one request, from an engine's
    stats dict: the server's own context_tokens when it sent one, else the
    prompt plus the reply."""
    if not isinstance(stats, dict):
        return 0
    ct = stats.get("context_tokens")
    if isinstance(ct, (int, float)) and ct > 0:
        return int(ct)
    return int(stats.get("prompt_tokens") or 0) + int(stats.get("completion_tokens") or 0)


def fmt_tokens(n) -> str:
    """850, 12.3K, 64K, 1.0M. K = 1024, the way context sizes are named
    (65536 = 64K), so used + left add up to the window."""
    n = int(n or 0)
    if n < 1024:
        return str(n)
    if n < 1024 * 1024:
        k = n / 1024
        return f"{k:.1f}K" if k < 100 and round(k, 1) != round(k) else f"{round(k)}K"
    return f"{n / (1024 * 1024):.1f}M"


def level(frac) -> str:
    """"ok", "warn" or "full" (for colors)."""
    if frac is None:
        return "ok"
    return "full" if frac >= FULL_AT else "warn" if frac >= WARN_AT else "ok"


def summary(used, window, estimated: bool = False) -> str:
    """'Context 12.3K / 64K (19%) - 51.7K left'; '~' marks an estimate."""
    m = measure(used, window)
    approx = "~" if estimated else ""
    if m["frac"] is None:
        return f"Context {approx}{fmt_tokens(m['used'])} tokens (window unknown)"
    return (f"Context {approx}{fmt_tokens(m['used'])} / {fmt_tokens(m['window'])} "
            f"({round(m['frac'] * 100)}%) - {fmt_tokens(m['left'])} left")


def text_bar(used, window, width: int = 20, full: str = "█", empty: str = "░") -> str:
    """A fixed-width bar for terminals: '███░░░░░░░'. Empty when the window
    is unknown."""
    m = measure(used, window)
    if m["frac"] is None or width <= 0:
        return ""
    filled = round(m["frac"] * width)
    if m["used"] > 0 and filled == 0:
        filled = 1          # something is in it: never draw it empty
    return full * filled + empty * (width - filled)
