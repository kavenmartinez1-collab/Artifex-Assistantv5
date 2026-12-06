"""
Artifex-Assistant v5 — General-purpose tool execution for ASSISTANT mode.
Enables shell commands, Python execution, web search, file reading, and web page reading.
"""

import logging
import os
import io
import re
import sys
import shutil
import tempfile
import subprocess
import math
import signal
import socket
import ipaddress
import threading
import time
import random

_log = logging.getLogger(__name__)
from collections import namedtuple
from urllib.request import urlopen, Request, HTTPRedirectHandler, build_opener
from urllib.error import URLError, HTTPError
from urllib.parse import urlencode

from core.config import IS_WINDOWS, ASSISTANT_DANGEROUS_PATTERNS, WEB_GATEWAY_URL, GATEWAY_AUTH_TOKEN
from core.hardware import sense_system
from core.sandbox.proc_sandbox import (
    MAX_COMMAND_TIMEOUT,
    MAX_PYTHON_TIMEOUT,
    scrub_env,
)
from core.sandbox.fs_sandbox import path_is_sensitive, split_grep_content

# HTML parsing: lxml for quality, stdlib HTMLParser always available as fallback
from html.parser import HTMLParser
try:
    import lxml.html
    _HAS_LXML = True
except ImportError:
    _HAS_LXML = False

# JSON support for gateway communication
import json
from urllib.parse import urljoin


# ─────────────────────────────────────────────────────────────────────────────
# Web Gateway helpers (route through Docker proxy when available)
# ─────────────────────────────────────────────────────────────────────────────

_gateway_available = None  # None = not checked, True/False = cached result
_gateway_checked_at = 0.0
_GATEWAY_CACHE_TTL = 30  # re-check every 30s if previously unavailable


def _check_gateway():
    """Check if the web gateway is reachable. Caches success permanently,
    retries failures every 30s so a late-starting Docker container is found."""
    global _gateway_available, _gateway_checked_at
    if _gateway_available:
        return True
    if not WEB_GATEWAY_URL:
        return False
    now = time.monotonic()
    if _gateway_available is not None and now - _gateway_checked_at < _GATEWAY_CACHE_TTL:
        return _gateway_available
    try:
        req = Request(f"{WEB_GATEWAY_URL}/health", method="GET")
        with urlopen(req, timeout=3) as resp:
            _gateway_available = resp.status == 200
    except Exception as e:
        _log.debug("Web gateway health check failed: %s", e)
        _gateway_available = False
    _gateway_checked_at = now
    return _gateway_available


def _gateway_post(endpoint, payload, timeout=60):
    """POST JSON to the web gateway. Returns (success, data_dict) or (False, error_str)."""
    url = f"{WEB_GATEWAY_URL}{endpoint}"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if GATEWAY_AUTH_TOKEN:
        headers["X-Gateway-Token"] = GATEWAY_AUTH_TOKEN
    req = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return True, data
    except HTTPError as e:
        try:
            err_body = json.loads(e.read().decode("utf-8"))
            return False, err_body.get("detail", f"HTTP {e.code}")
        except Exception:
            return False, f"HTTP {e.code}: {e.reason}"
    except Exception as e:
        return False, str(e)


def _gateway_delete(endpoint):
    """DELETE request to the web gateway."""
    url = f"{WEB_GATEWAY_URL}{endpoint}"
    headers = {}
    if GATEWAY_AUTH_TOKEN:
        headers["X-Gateway-Token"] = GATEWAY_AUTH_TOKEN
    req = Request(url, method="DELETE", headers=headers)
    try:
        with urlopen(req, timeout=10) as resp:
            return True, json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return False, str(e)


def reset_gateway_cache():
    """Reset the gateway availability cache (e.g., after Docker starts)."""
    global _gateway_available
    _gateway_available = None


# ─────────────────────────────────────────────────────────────────────────────
# Platform-aware shell + Python detection (resolved once at import time)
# ─────────────────────────────────────────────────────────────────────────────

def _find_git_bash():
    """Find Git Bash on Windows (not WSL bash)."""
    if not IS_WINDOWS:
        return None
    bash = shutil.which("bash")
    if bash and "git" in bash.lower():
        return bash
    # Common install paths
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


_GIT_BASH = _find_git_bash()

# Common Unix commands that signal bash syntax (first word of command)
_BASH_COMMANDS = frozenset({
    "ls", "cat", "grep", "awk", "sed", "find", "head", "tail", "wc",
    "chmod", "chown", "mkdir", "cp", "mv", "rm", "touch", "tar",
    "curl", "wget", "ssh", "scp", "rsync", "df", "du", "ps", "kill",
    "sort", "uniq", "cut", "tr", "xargs", "tee", "diff", "which",
    "export", "source", "echo",
})


def _is_bash_syntax(command):
    """Detect if a command uses bash/Unix syntax vs PowerShell."""
    # Bash operators
    if "&&" in command or "||" in command:
        return True
    # Heredocs are bash-only — PowerShell has no equivalent syntax
    if re.search(r"<<-?\s*['\"]?[A-Za-z_]\w*", command):
        return True
    # Bash redirects with fd: 2>&1, 2>/dev/null
    if re.search(r"\d+>&\d+|/dev/null", command):
        return True
    # Bash loops/conditionals: `for f in a b; do ...; done`, `if ...; then`.
    # PowerShell has no do/done/then/fi keywords, and these went to
    # PowerShell as a parse error (2026-11-28 agent bench).
    if re.search(r"(;|^|\n)\s*(do|then)\b(?!\s*\{)|(;|^|\n)\s*(done|fi)\s*($|[;|&>\n])",
                 command, re.MULTILINE):
        return True
    # Check first word of command (strip leading env vars like VAR=val)
    stripped = re.sub(r"^(\w+=\S+\s+)*", "", command.strip())
    first_word = stripped.split()[0] if stripped.split() else ""
    if first_word in _BASH_COMMANDS:
        return True
    # Pipe to Unix commands: | grep, | awk, | sort, etc.
    pipe_cmds = re.findall(r"\|\s*(\w+)", command)
    if any(c in _BASH_COMMANDS for c in pipe_cmds):
        return True
    return False


# PowerShell is detected BEFORE the bash heuristics: a PowerShell script
# whose first line happens to be `echo ...`, or that mentions `2>&1`, is
# still PowerShell, and Git Bash would choke on its `$var = ...` lines.
# Shared with the risk policy, which only trusts PowerShell-only read
# idioms when the script really runs in PowerShell.
from core.sandbox.policy import looks_powershell as _looks_powershell  # noqa: E402


def _bash_to_powershell(command):
    """Quick-translate the most common bash patterns to PowerShell."""
    cmd = command
    # && → ; (sequential execution)
    cmd = cmd.replace(" && ", " ; ")
    # || → ; (best-effort, PS doesn't have direct equivalent)
    cmd = cmd.replace(" || ", " ; ")
    # 2>&1 → *>&1 (redirect all streams)
    cmd = cmd.replace("2>&1", "*>&1")
    # /dev/null → $null
    cmd = cmd.replace("/dev/null", "$null")
    return cmd


def _find_venv_python():
    """Find the best Python interpreter — prefer the venv running Artifex."""
    # sys.executable is the interpreter that launched us (venv-aware)
    if sys.executable and os.path.isfile(sys.executable):
        return sys.executable
    # Fallback
    return "python" if IS_WINDOWS else "python3"


_PYTHON_BIN = _find_venv_python()


def _is_likely_command(line):
    """Heuristic: does this stripped line look like a shell command (not prose)?"""
    if not line or line.startswith("#") or line.startswith("\\"):
        return False
    if (re.match(r"^[A-Z]", line)
            and re.search(r"[.!?:]\s*$", line)
            and not re.search(r"[|><;$`\\=]", line)):
        return False
    if re.match(
        r"^(Output|Example|Note|Result|Expected|Usage|Then|Next|First|"
        r"Now|After|Before|Step|This|The|You|If|Or|And)\b",
        line, re.IGNORECASE,
    ) and not re.search(r"[|><;$`\\=\-]", line):
        return False
    return True


# ===== ACTION TYPES =====
AgentAction = namedtuple("AgentAction", ["type", "content", "display"])
# type: "shell" | "python" | "search" | "read_file" | "web_read" | "download"
#      | "glob" | "grep" | "edit_file"
#      | "find_symbol" | "find_references" | "trace_imports" | "architecture"
# content: the raw code/query/path string
# display: human-friendly summary for confirmation prompt


def full_request(action) -> str:
    """The complete tool request, untruncated, for the agent UIs.

    `display` is a one-line label (it is also fed back to the model and used
    in commit messages), so it stays short. This renders everything the model
    actually asked for: the whole command or script, both sides of an edit,
    every argument.
    """
    atype = str(getattr(action, "type", "") or "")
    content = str(getattr(action, "content", "") or "")
    display = str(getattr(action, "display", "") or "")
    if atype in ("shell", "python"):
        return content or display
    if atype == "edit_file":
        parts = content.split("\x00")
        if len(parts) == 3:
            path, old, new = parts
            if old == OVERWRITE_MARK:
                return f"write_file (overwrite): {path}\n{new}"
            if not old:
                return f"write_file: {path}\n{new}"
            return f"edit_file: {path}\n--- OLD\n{old}\n+++ NEW\n{new}"
    if content and content not in display:
        return f"{display}\nargs: {content}" if display else content
    return display or content

# Per-tool output limits (chars fed back to the model).
# Shared by CLI and GUI so they stay in sync.
# These are the STANDARD baseline values — actual limits scale with the active
# context profile via get_tool_output_limit().
TOOL_OUTPUT_LIMITS = {
    "shell":           4000,
    "python":          4000,
    "search":          5000,
    "read_file":       3500,
    "web_read":        4000,
    "download":        2000,
    "glob":            3000,
    "grep":            3500,
    "edit_file":       1000,
    "find_symbol":     3000,
    "find_references": 3500,
    "trace_imports":   3000,
    "architecture":    4000,
    "read_function":   3500,
}
DEFAULT_OUTPUT_LIMIT = 4000

# Ratios relative to the profile's base tool_output_limit (4000 for STANDARD).
# Tools not listed here get the base limit (ratio = 1.0).
_TOOL_LIMIT_RATIOS = {
    "edit_file": 0.25,    # 1000 @ base=4000
    "download":  0.50,    # 2000 @ base=4000
    "search":    1.25,    # 5000 @ base=4000
}


def get_tool_output_limit(tool_type=None):
    """Get the output char limit for a tool type, scaled by context profile."""
    from core.config import get_context_profile
    base = get_context_profile().tool_output_limit
    if tool_type and tool_type in _TOOL_LIMIT_RATIOS:
        return int(base * _TOOL_LIMIT_RATIOS[tool_type])
    return base

# Cache search results so @web_read(N) can reference them.
_last_search_results = []

# 2026-09-30: number search results across searches instead of restarting at
# [1] every time. Each @search() used to overwrite the cache, so two searches in
# one round made @web_read(N) resolve against whichever list ran LAST — agent run
# b23bad6e17c1 asked for result 4 of its first search (abliterlitics.dev) and
# fetched drugs.com, result 4 of the second (an off-topic eye-drop list). Results
# now get fresh numbers ([1]-[8], then [9]-[16], ...) so N is never ambiguous,
# whatever order searches and reads run in.
# Revert: ARTIFEX_WEB_READ_PER_SEARCH_NUMBERING=1 (old overwrite-per-search cache).
_SEARCH_RESULTS_KEEP = 256  # oldest numbers expire past this; read by URL instead
_search_result_base = 0     # number of _last_search_results[0], minus 1


def _per_search_numbering():
    return os.getenv("ARTIFEX_WEB_READ_PER_SEARCH_NUMBERING", "").strip().lower() in ("1", "true", "yes", "on")


def _remember_search_results(results):
    """Cache results for @web_read(N); return the number the first one gets."""
    global _last_search_results, _search_result_base
    if _per_search_numbering():
        _last_search_results = list(results)
        _search_result_base = 0
        return 1
    first = _search_result_base + len(_last_search_results) + 1
    _last_search_results.extend(results)
    excess = len(_last_search_results) - _SEARCH_RESULTS_KEEP
    if excess > 0:
        del _last_search_results[:excess]
        _search_result_base += excess
    return first


def _lookup_search_result(n):
    """Return (result, None) for result number n, or (None, error message)."""
    if not _last_search_results:
        return None, "No search results cached. Run @search(\"query\") first."
    idx = n - 1 - _search_result_base
    if 0 <= idx < len(_last_search_results):
        return _last_search_results[idx], None
    if 0 < n <= _search_result_base:
        return None, f"Result {n} has expired. Pass its URL to @web_read instead."
    last = _search_result_base + len(_last_search_results)
    return None, f"Invalid result number {n}. Valid results are {_search_result_base + 1}-{last}."


def _extract_fenced_blocks(text, languages, validate=None):
    """Extract content from fenced code blocks using string scanning.

    Safe for arbitrarily large input — O(n) with no regex backtracking.

    validate: optional callable(content) -> bool used to pick the CLOSING
    fence. When the block's content itself contains ``` (a python block
    writing a markdown file with code fences inside a string literal — a
    real Qwen3.6 agent behavior that used to truncate the code mid-string),
    the first close fence is wrong. With a validator, each candidate close
    is tried in order and the first whose content validates wins; if none
    validates, the first fence is used (legacy behavior, so genuinely
    broken code still surfaces its own error).

    Returns (offset, content) pairs; offset is where the fence starts, so
    callers can run actions in the order they were written.
    """
    return [(start, content) for start, _end, content
            in _extract_fenced_spans(text, languages, validate=validate)]


def _is_bare_fence(text, idx):
    """True if the ``` at idx sits alone on its line (a closing fence)."""
    line_start = text.rfind("\n", 0, idx) + 1
    if text[line_start:idx].strip():
        return False
    line_end = text.find("\n", idx)
    rest = text[idx + 3: line_end if line_end != -1 else len(text)]
    return not rest.strip()


def _extract_fenced_spans(text, languages, validate=None, bare_close=False):
    """_extract_fenced_blocks, returning (start, end, content) triples.

    end is the offset just past the closing fence, so callers can tell what
    was written INSIDE a block (text, not an action of its own).

    bare_close: only a ``` alone on its line may close the block (any ```
    when there is none). An ```edit``` block that writes a markdown file has
    ```bash openers in its NEW text; those are content, not the end.
    """
    blocks = []
    pos = 0
    while pos < len(text):
        fence_start = text.find("```", pos)
        if fence_start == -1:
            break
        line_end = text.find("\n", fence_start)
        if line_end == -1:
            break
        tag = text[fence_start + 3:line_end].strip().lower()
        if tag not in languages:
            pos = fence_start + 3
            continue
        content_start = line_end + 1

        candidates = []
        search = content_start
        while True:
            c = text.find("```", search)
            if c == -1:
                break
            candidates.append(c)
            search = c + 3
        if not candidates:
            break
        if bare_close:
            bare = [c for c in candidates if _is_bare_fence(text, c)]
            candidates = bare or candidates

        close = None
        if validate is not None:
            for c in candidates:
                try:
                    if validate(text[content_start:c]):
                        close = c
                        break
                except Exception:
                    continue
        if close is None:
            close = candidates[0]

        blocks.append((fence_start, close + 3, text[content_start:close]))
        pos = close + 3
    return blocks


def _fences_balanced(content):
    """True if every ``` line inside an ```edit``` block's text is paired.

    Picks the edit block's real closing fence: at the inner close of a
    ```bash example the text so far holds one fence line (odd); at the
    block's own close it holds the pair (even).
    """
    n = sum(1 for line in content.split("\n") if line.lstrip().startswith("```"))
    return n % 2 == 0


def _drop_nested_actions(found, containers):
    """Drop actions written INSIDE another block's content.

    containers: (start, end) spans of ```python``` blocks that parse and of
    ```edit``` blocks. A ```bash fence or an @tool(...) line inside the file
    an edit writes, or inside a python string literal, is that block's text.
    It used to be extracted as an action of its own and run: a python block
    writing a README with "```bash / pip install x" in it also ran
    `pip install x`. A container nested in an earlier one is content too.
    """
    kept = []
    for start, end in sorted(containers):
        if kept and start < kept[-1][1]:
            continue
        kept.append((start, end))
    if not kept:
        return found
    return [(off, action) for off, action in found
            if not any(start < off < end for start, end in kept)]


def _python_parses(code):
    """AST-validity check used to disambiguate nested fences in ```python```."""
    import ast
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


_MARKER_TOOL_NAMES = (
    "search|read_file|read_function|find_symbol|find_references"
    "|grep|glob|web_read|download|trace_imports|architecture"
    "|view_image|describe_images"
)

# Hybrid syntax some chat-template-trained models (Qwen3.x under --jinja)
# emit: the marker wrapped in their native tool-call tag, e.g.
#   <tool_call>:glob("config.ini")   or   <tool_call>@grep("x", ".")
# Normalized back to plain @marker form before marker matching.
_HYBRID_TOOL_CALL_RE = re.compile(
    rf'<tool_call>\s*[:@]?\s*({_MARKER_TOOL_NAMES}|done|finish)\s*\(',
)

# Fully-native JSON tool calls: <tool_call>{"name": ..., "arguments": ...}</tool_call>
_JSON_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# Native XML tool calls — the dialect Qwen3.x emits under --jinja once its
# template's tool section is live:
#   <tool_call>
#   <function=grep>
#   <parameter=pattern>TODO</parameter>
#   <parameter=path>.</parameter>
#   </function>
#   </tool_call>
# and the degenerate no-<parameter> form observed on Qwen3.8-27B (2026-09-20),
# where the single argument sits raw in the function body:
#   <tool_call>\n<function=glob>\n**/*\n</function>\n</tool_call>
# Unparsed, both read as prose — the run ends "done" having executed nothing.
_XML_TOOL_CALL_RE = re.compile(
    r"<function\s*=\s*([A-Za-z_]\w*)\s*>(.*?)</function\s*>", re.DOTALL)
_XML_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z_]\w*)\s*>(.*?)</parameter\s*>", re.DOTALL)

# Argument-name aliases seen in the wild for the JSON form.
_JSON_ARG_ALIASES = {
    "path": ("path", "file", "filepath", "file_path", "filename"),
    "pattern": ("pattern", "glob", "query"),
    "name": ("name", "symbol", "function", "function_name"),
    "query": ("query", "q", "search", "text"),
    "url": ("url", "link", "href"),
    "command": ("command", "cmd", "shell"),
    "code": ("code", "script", "source"),
    "content": ("content", "text", "new_str", "new_string", "new", "body", "data"),
    "old": ("old_str", "old_string", "old", "search"),
}

# Which argument a bare-body XML call is filling in, per tool. Tools needing
# two arguments (write_file: path AND content) are deliberately absent — a
# single raw body cannot carry both, and guessing would write the content to
# a file named after the content.
_PRIMARY_ARG = {
    "read_file": "path", "trace_imports": "path",
    "glob": "pattern", "grep": "pattern",
    "search": "query", "web_read": "url", "download": "url",
    "find_symbol": "name", "find_references": "name",
    "shell": "command", "bash": "command", "run_shell": "command",
    "execute": "command", "python": "code", "run_python": "code",
    "view_image": "path", "describe_images": "path",
}


def _json_arg(args, canonical):
    for key in _JSON_ARG_ALIASES.get(canonical, (canonical,)):
        if key in args and args[key] is not None:
            return str(args[key])
    return None


def _strip_inline_code(text):
    """Blank out `inline code` spans and **bold-wrapped markers** OUTSIDE
    fenced blocks.

    The system prompt promises that backticked tool markers are inert
    ("when listing tools, use prose or backticks") — without this, a model
    politely listing its tools in a table fires every one of them. Models
    also render tool listings as **@tool("path")** bold items (observed on
    Qwen3.6 via agent_bench); a marker fully enclosed in bold is
    documentation, not a call. Fenced ``` blocks are preserved untouched
    (shell/python/edit extraction and the marker-recovery path depend on
    their contents).

    Length-preserving (blanked spans become spaces) so match offsets in the
    result are offsets in the original response — actions are ordered by
    where they were written.
    """
    def _blank(m, keep):
        return keep + " " * (len(m.group(0)) - 2 * len(keep)) + keep

    out = []
    pos = 0
    while True:
        fence = text.find("```", pos)
        segment = text[pos: fence if fence != -1 else len(text)]
        segment = re.sub(r"`[^`\n]*`", lambda m: _blank(m, "`"), segment)
        segment = re.sub(r"\*\*@[^*\n]{0,200}\*\*", lambda m: _blank(m, "**"), segment)
        out.append(segment)
        if fence == -1:
            break
        close = text.find("```", fence + 3)
        if close == -1:
            out.append(text[fence:])
            break
        out.append(text[fence:close + 3])
        pos = close + 3
    return "".join(out)


def _action_from_call(name, args):
    """Build an AgentAction from one parsed native tool call, or None.

    Shared by every native dialect (JSON payload, XML <function=...>) so a
    tool reachable through one is reachable through all of them. Only tools
    with an existing executor are mapped; unknown names return None —
    better a stall the loop can nudge than a hallucinated capability.
    """
    if name == "read_file":
        path = _json_arg(args, "path")
        if path:
            return AgentAction("read_file", f"{path}|1", f'read_file: "{path}"')
    elif name == "read_function":
        path, fn = _json_arg(args, "path"), _json_arg(args, "name")
        if path and fn:
            return AgentAction("read_function", f"{path}|{fn}",
                               f'read_function: "{fn}" in {os.path.basename(path)}')
    elif name == "glob":
        pattern = _json_arg(args, "pattern")
        if pattern:
            return AgentAction("glob", pattern, f'glob: "{pattern}"')
    elif name == "grep":
        pattern, path = _json_arg(args, "pattern"), _json_arg(args, "path") or "."
        if pattern:
            return AgentAction("grep", f"{pattern}|{path}|",
                               f'grep: "{pattern}" in {path}')
    elif name == "search":
        query = _json_arg(args, "query")
        if query:
            return AgentAction("search", query, f'search: "{query}"')
    elif name == "web_read":
        ref = _json_arg(args, "url")
        if ref:
            return AgentAction("web_read", ref, f"web_read: {ref}")
    elif name == "download":
        url = _json_arg(args, "url")
        if url:
            fname = url.split("/")[-1].split("?")[0] or "file"
            return AgentAction("download", url, f'download: "{fname}"')
    elif name == "find_symbol":
        sym = _json_arg(args, "name")
        if sym:
            return AgentAction("find_symbol", sym, f'find_symbol: "{sym}"')
    elif name == "find_references":
        sym = _json_arg(args, "name")
        if sym:
            return AgentAction("find_references", sym, f'find_references: "{sym}"')
    elif name == "trace_imports":
        path = _json_arg(args, "path")
        if path:
            return AgentAction("trace_imports", path, f'trace_imports: "{path}"')
    elif name == "architecture":
        return AgentAction("architecture", "", "architecture: project map")
    elif name == "sysinfo":
        return AgentAction("sysinfo", "", "sysinfo: machine specs")
    elif name == "view_image":
        path = _json_arg(args, "path")
        if path:
            question = args.get("question") or args.get("prompt") or ""
            content = f"{path}|{question}" if question else path
            return AgentAction("view_image", content, f'view_image: "{path}"')
    elif name == "describe_images":
        folder = args.get("folder") or args.get("directory") or _json_arg(args, "path")
        if folder:
            out = args.get("output") or args.get("catalog") or args.get("out") or ""
            prompt = args.get("prompt") or args.get("instructions") or ""
            content = "|".join([str(folder), str(out), str(prompt)]).rstrip("|")
            return AgentAction("describe_images", content,
                               f'describe_images: "{folder}"')
    elif name in ("shell", "bash", "run_shell", "execute"):
        cmd = _json_arg(args, "command")
        if cmd:
            return AgentAction("shell", cmd, cmd[:80])
    elif name in ("python", "run_python"):
        code = _json_arg(args, "code")
        if code:
            first = code.strip().split("\n")[0]
            return AgentAction("python", code, first[:80])
    elif name in ("edit_file", "write_file", "create_file", "save_file"):
        # run_edit_file's create form: an empty OLD against a path that does
        # not exist writes the file. This is the ONLY native call that makes
        # "save the finished file" a single action — without it the model has
        # to smuggle the whole payload through a python string literal.
        path, content = _json_arg(args, "path"), _json_arg(args, "content")
        if path and content is not None:
            old = _json_arg(args, "old") or ""
            verb = "edit_file" if old else "write_file"
            return AgentAction("edit_file", f"{path}\x00{old}\x00{content}",
                               f'{verb}: "{path}"')
    return None


def _extract_json_tool_calls(response):
    """Parse native <tool_call>{JSON}</tool_call> calls into AgentActions.

    Qwen3.x models running under llama-server --jinja are trained on this
    format and occasionally fall back to it despite the @marker prompt.
    Returns (offset, action) pairs.
    """
    actions = []
    for m in _JSON_TOOL_CALL_RE.finditer(response):
        try:
            obj = json.loads(m.group(1))
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name", "")).lower().strip()
        args = obj.get("arguments") or obj.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        action = _action_from_call(name, args)
        if action:
            actions.append((m.start(), action))
    return actions


def _extract_xml_tool_calls(response):
    """Parse native <function=name>...</function> calls into AgentActions.

    Handles both the documented <parameter=key>value</parameter> form and
    the bare-body form, where the function body IS the single argument.
    The bare body is only honored for tools whose one required argument is
    unambiguous (_PRIMARY_ARG) — a two-argument tool with no parameter tags
    is left unparsed so the loop nudges instead of guessing.
    Returns (offset, action) pairs.
    """
    actions = []
    for m in _XML_TOOL_CALL_RE.finditer(response):
        name = m.group(1).lower().strip()
        body = m.group(2)
        args = {k.lower(): v.strip("\r\n") for k, v in _XML_PARAM_RE.findall(body)}
        if name in _WRAPPER_TOOL_NAMES:
            name = _unwrap_tool_name(args) or name
        if not args:
            raw = _XML_PARAM_RE.sub("", body).strip()
            key = _PRIMARY_ARG.get(name)
            if raw and key:
                args = {key: raw}
        action = _action_from_call(name, args)
        if action:
            actions.append((m.start(), action))
    # Collapsed wrapper form, no <function=...> tag at all (Qwen3.8, agent
    # bench 2026-10-06; the run died on it after two format retries):
    #   <tool_call>\nfunction=tool_use\n<parameter=tool_name>\narchitecture\n</parameter>
    # The tool is named by the tool_name parameter; anything else is its args.
    for m in _TOOL_CALL_BLOCK_RE.finditer(response):
        block = m.group(1)
        if _XML_TOOL_CALL_RE.search(block):
            continue
        args = {k.lower(): v.strip() for k, v in _XML_PARAM_RE.findall(block)}
        name = _unwrap_tool_name(args)
        if not name:
            continue
        action = _action_from_call(name, args)
        if action:
            actions.append((m.start(), action))
    return actions


_WRAPPER_TOOL_NAMES = {"tool_use", "use_tool", "call_tool", "tool", "invoke", "tool_call"}
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)(?=</tool_call>|<tool_call>|\Z)", re.DOTALL)


def _unwrap_tool_name(args: dict) -> str:
    """Pop and return the real tool name from a wrapper call's arguments."""
    for key in ("tool_name", "name", "tool"):
        v = args.pop(key, None)
        if v and re.fullmatch(r"[A-Za-z_]\w*", v.strip()):
            return v.strip().lower()
    return ""


def extract_agent_actions(response):
    """
    Extract executable actions from an ASSISTANT mode response.

    Detects:
      1. ```bash / ```sh / ```shell / ```cmd / ```powershell blocks -> shell actions
      2. ```python / ```py blocks -> python actions
      3. @search("query") markers -> search actions
      4. Native <tool_call> forms (hybrid @marker and JSON) from
         chat-template-trained models

    Markers inside `inline code` spans are documentation, not calls, and are
    ignored (fenced blocks keep their existing semantics).

    Actions come back in the order they were WRITTEN. They used to come back
    grouped by kind — every shell block, then python, ..., then edits — so a
    reply that wrote a script with an ```edit``` block and then ran it ran
    the script first, against a file that did not exist yet (agent run
    6024eea3124b, round 2).

    Returns list of AgentAction tuples.
    """
    found = []   # (offset in response, AgentAction)

    # Marker regexes run against a normalized copy: inline code spans blanked
    # (backticked mentions stay inert) and native tool-call wrappers folded
    # back into @marker form. Fenced-block extraction uses the raw response.
    # Every substitution keeps the length, so offsets line up with response.
    marker_text = _strip_inline_code(response)
    marker_text = _HYBRID_TOOL_CALL_RE.sub(
        lambda m: " " * (len(m.group(0)) - len(m.group(1)) - 2) + "@" + m.group(1) + "(",
        marker_text)
    marker_text = marker_text.replace("</tool_call>", " " * len("</tool_call>"))

    # Tool marker pattern — lines that are @tool(...) calls, not shell commands.
    # Some models (especially Ollama) mistakenly wrap these in code blocks.
    _TOOL_MARKER_RE = re.compile(
        r'^\s*@(?:search|read_file|read_function|find_symbol|find_references'
        r'|grep|glob|web_read|download|trace_imports|architecture'
        r'|view_image|describe_images)\s*\(',
    )

    # --- Shell code blocks: the WHOLE block is one script ---
    # It used to be split into one process per line unless it contained a
    # `|` or `\`, so `$wsh = New-Object ...` and `$wsh.SendKeys(...)` ran in
    # separate PowerShells (the variable was gone by line 2) and an Add-Type
    # here-string ran as five broken one-liners. A block now runs the way it
    # reads — like a .ps1 or .sh file — and its variables, here-strings,
    # loops and heredocs all hold together.
    shell_blocks = _extract_fenced_blocks(
        response, {"bash", "sh", "shell", "console", "cmd", "powershell", "ps1",
                   "pwsh", "zsh"},
    )
    for start, block in shell_blocks:
        lines = [l for l in block.strip().split("\n") if not _TOOL_MARKER_RE.match(l)]
        # Copy-paste prompt prefixes ("$ ls", "> dir"). A PowerShell variable
        # is `$name` — never `$ name` — so this cannot eat one.
        lines = [re.sub(r"^\s*[$>]\s+", "", l) for l in lines]
        if not any(_is_likely_command(l.strip()) for l in lines):
            continue
        script = "\n".join(lines).strip()
        cmd_lines = [l.strip() for l in lines if _is_likely_command(l.strip())]
        display = cmd_lines[0][:80]
        if len(cmd_lines) > 1:
            display += f"  (+{len(cmd_lines) - 1} more lines)"
        found.append((start, AgentAction("shell", script, display)))

    # --- Python code blocks (AST-validated close: content may embed ```) ---
    containers = []   # spans whose inside is text, not actions
    python_blocks = _extract_fenced_spans(response, {"python", "py"},
                                          validate=_python_parses)
    for start, end, block in python_blocks:
        code = block.strip()
        if not code:
            continue
        if _python_parses(block):
            containers.append((start, end))
        lines = code.split("\n")
        if len(lines) == 1:
            display = code[:80]
        else:
            display = f"{lines[0]}  ({len(lines)} lines)"
        found.append((start, AgentAction("python", code, display)))

    # --- Web search markers ---
    for m in re.finditer(r'@search\(["\'](.+?)["\']\)', marker_text):
        query = m.group(1)
        found.append((m.start(), AgentAction("search", query, f'search: "{query}"')))

    # --- File read markers: @read_file("path"), @read_file("path", chunk=N),
    #     or a line range @read_file("path", START, END) / ("path", START) ---
    for m in re.finditer(
            r'@read_file\(["\'](.+?)["\']\s*(?:,\s*chunk\s*=\s*(\d+)'
            r'|,\s*(?:start\s*=\s*)?(\d+)\s*(?:,\s*(?:end\s*=\s*)?(\d+))?)?\s*\)',
            marker_text):
        filepath, chunk = m.group(1), m.group(2) or ""
        if m.group(3):
            start = int(m.group(3))
            end = int(m.group(4)) if m.group(4) else start + _RANGE_DEFAULT_LINES - 1
            content = f"{filepath}|L{start}-{end}"
            display = f'read_file: "{filepath}" (lines {start}-{end})'
        else:
            # "c1" = chunk 1 asked for by number: the raw text, not the
            # skeleton view a large .py otherwise answers a first read with.
            chunk_num = ("c1" if chunk == "1" else chunk) if chunk else "1"
            content = f"{filepath}|{chunk_num}"
            display = f'read_file: "{filepath}"'
            if chunk:
                display += f" (chunk {chunk})"
        found.append((m.start(), AgentAction("read_file", content, display)))

    # --- Web read markers: @web_read("url") or @web_read(N) ---
    for m in re.finditer(r'@web_read\((?:["\'](.+?)["\']|(\d+))\)', marker_text):
        ref = m.group(1) if m.group(1) else m.group(2)
        found.append((m.start(), AgentAction("web_read", ref, f"web_read: {ref}")))

    # --- Download markers: @download("url") or @download("url", "filename") ---
    for m in re.finditer(
            r'@download\(["\'](.+?)["\']\s*(?:,\s*["\'](.+?)["\'])?\)',
            marker_text):
        dl_url, dl_name = m.group(1), m.group(2) or ""
        content = f"{dl_url}|{dl_name}" if dl_name else dl_url
        fname = dl_name or dl_url.split("/")[-1].split("?")[0] or "file"
        found.append((m.start(), AgentAction("download", content, f'download: "{fname}"')))

    # --- Glob markers: @glob("pattern") or @glob("pattern", "base_dir") or @glob("pattern", "+all") ---
    for m in re.finditer(
            r'@glob\(["\'](.+?)["\']\s*(?:,\s*["\'](.+?)["\'])?\s*(?:,\s*["\'](.+?)["\'])?\)',
            marker_text):
        pattern, arg2, arg3 = m.group(1), m.group(2) or "", m.group(3) or ""
        # arg2 can be a base_dir or "+all" flag; arg3 is optional "+all" if arg2 was a dir
        if arg2.strip().lower() == "+all":
            content = f"{pattern}||+all"
            display = f'glob: "{pattern}" (+all)'
        elif arg3.strip().lower() == "+all":
            content = f"{pattern}|{arg2}|+all"
            display = f'glob: "{pattern}" in {arg2} (+all)'
        elif arg2:
            content = f"{pattern}|{arg2}"
            display = f'glob: "{pattern}" in {arg2}'
        else:
            content = pattern
            display = f'glob: "{pattern}"'
        found.append((m.start(), AgentAction("glob", content, display)))

    # --- Grep markers: @grep("pattern", "path") or @grep("pattern", "path", "flags") ---
    for m in re.finditer(
            r'@grep\(["\'](.+?)["\']\s*,\s*["\'](.+?)["\']\s*(?:,\s*["\']([^"\']*)["\'])?\)',
            marker_text):
        pattern, path, flags = m.group(1), m.group(2), m.group(3) or ""
        content = f"{pattern}|{path}|{flags}"
        found.append((m.start(), AgentAction("grep", content, f'grep: "{pattern}" in {path}')))

    # --- Edit file blocks: ```edit ... ``` ---
    # Format:
    #   FILE: path/to/file
    #   OLD:
    #   exact text to replace
    #   NEW:
    #   replacement text
    edit_blocks = _extract_fenced_spans(response, {"edit"},
                                        validate=_fences_balanced,
                                        bare_close=True)
    for start, end, block in edit_blocks:
        containers.append((start, end))
        file_m = re.search(r"^FILE:[ \t]*(.+)$", block, re.MULTILINE)
        # \n? before NEW: — an empty OLD (create-file form) is written as
        # "OLD:\nNEW:" with no blank line between them.
        old_m = re.search(r"^OLD:[ \t]*\n?(.*?)\n?NEW:", block, re.DOTALL | re.MULTILINE)
        # \Z (absolute end), NOT $: with MULTILINE, a lazy (.*?)$ stops at the
        # FIRST newline, silently truncating every multi-line NEW replacement
        # to its first line (found via agent_bench edit_block_format probe).
        new_m = re.search(r"^NEW:[ \t]*\n(.*?)\s*\Z", block, re.DOTALL | re.MULTILINE)
        if not (file_m and old_m and new_m):
            continue
        path = file_m.group(1).strip()
        old_str = old_m.group(1)
        new_str = new_m.group(1)
        # Use a safe internal delimiter unlikely to appear in code
        content = "\x00".join([path, old_str, new_str])
        preview = old_str.strip()[:50].replace("\n", "↵")
        display = f'edit: {path} ("{preview}...")'
        found.append((start, AgentAction("edit_file", content, display)))

    # --- Codebase intelligence markers ---

    # @find_symbol("name") or @find_symbol("name", "class")
    for m in re.finditer(r'@find_symbol\(["\'](.+?)["\']\s*(?:,\s*["\'](\w+)["\'])?\)',
                         marker_text):
        name, kind = m.group(1), m.group(2) or ""
        content = f"{name}|{kind}" if kind else name
        display = f'find_symbol: "{name}"' + (f" ({kind})" if kind else "")
        found.append((m.start(), AgentAction("find_symbol", content, display)))

    # @find_references("symbol")
    for m in re.finditer(r'@find_references\(["\'](.+?)["\']\)', marker_text):
        name = m.group(1)
        found.append((m.start(), AgentAction("find_references", name,
                                             f'find_references: "{name}"')))

    # @trace_imports("filepath")
    for m in re.finditer(r'@trace_imports\(["\'](.+?)["\']\)', marker_text):
        path = m.group(1)
        found.append((m.start(), AgentAction("trace_imports", path,
                                             f'trace_imports: "{path}"')))

    # @architecture()
    m = re.search(r'@architecture\(\s*\)', marker_text)
    if m:
        found.append((m.start(), AgentAction("architecture", "", "architecture: project map")))

    # @sysinfo()
    m = re.search(r'@sysinfo\(\s*\)', marker_text)
    if m:
        found.append((m.start(), AgentAction("sysinfo", "", "sysinfo: machine specs")))

    # @view_image("path") or @view_image("path", "question")
    for m in re.finditer(
            r'@view_image\(["\'](.+?)["\']\s*(?:,\s*["\'](.+?)["\'])?\s*\)',
            marker_text):
        path, question = m.group(1), m.group(2) or ""
        content = f"{path}|{question}" if question else path
        found.append((m.start(), AgentAction("view_image", content, f'view_image: "{path}"')))

    # @describe_images("folder") / ("folder", "catalog.md") / (..., "prompt")
    for m in re.finditer(
            r'@describe_images\(["\'](.+?)["\']\s*(?:,\s*["\'](.*?)["\'])?'
            r'\s*(?:,\s*["\'](.+?)["\'])?\s*\)',
            marker_text):
        folder, out, prompt = m.group(1), m.group(2) or "", m.group(3) or ""
        content = "|".join([folder, out, prompt]).rstrip("|")
        found.append((m.start(), AgentAction("describe_images", content,
                                             f'describe_images: "{folder}"')))

    # @read_function("filepath", "function_name")
    for m in re.finditer(
            r'@read_function\(["\'](.+?)["\']\s*,\s*["\'](.+?)["\']\)',
            marker_text):
        fpath, fname = m.group(1), m.group(2)
        content = f"{fpath}|{fname}"
        display = f'read_function: "{fname}" in {os.path.basename(fpath)}'
        found.append((m.start(), AgentAction("read_function", content, display)))

    # --- Gemma 4 tool call format: <|tool_call>call:func{k:v,...}<tool_call|> ---
    for m in re.finditer(
            r'<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>',
            marker_text, re.DOTALL):
        func_name, args_str = m.group(1), m.group(2)
        # Parse Gemma 4 arguments: key:<|"|>value<|"|> or key:plain_value
        args = {}
        for key, quoted_val, plain_val in re.findall(
            r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', args_str
        ):
            args[key] = (quoted_val or plain_val).strip()

        # Map to existing action types where possible
        if func_name == "search" and "query" in args:
            action = AgentAction("search", args["query"], f'search: "{args["query"]}"')
        elif func_name == "read_file" and "path" in args:
            action = AgentAction("read_file", args["path"], f'read_file: "{args["path"]}"')
        else:
            # Any other tool goes through the mapper the JSON/XML dialects
            # use. A name with no executor yields NO action: it used to
            # become a shell action whose whole script was a "# Gemma tool:"
            # comment, which ran, did nothing and was reported as a success.
            action = _action_from_call(func_name.lower(), args)
        if action:
            found.append((m.start(), action))

    # --- Pinned notes: @note("text") (kept by the agent loop across compaction) ---
    for m in re.finditer(r'(?m)^\s*@note\(\s*(["\'])(.+?)\1\s*\)\s*$', marker_text, re.S):
        text = m.group(2).strip()
        if text:
            found.append((m.start(), AgentAction("note", text, f"note: {text[:60]}")))

    # --- Scoreboard (core/scoreboard.py): @set_check("cmd"), @restore_best() ---
    for m in re.finditer(r'(?m)^\s*@set_check\(\s*(["\'])(.+?)\1\s*\)\s*$', marker_text, re.S):
        cmd = m.group(2).strip()
        if cmd:
            found.append((m.start(), AgentAction("set_check", cmd, f"set_check: {cmd[:72]}")))
    for m in re.finditer(r'(?m)^\s*@restore_best\(\s*\)\s*$', marker_text):
        found.append((m.start(), AgentAction("restore_best", "", "restore_best")))

    # --- Native JSON tool calls: <tool_call>{"name": ...}</tool_call> ---
    found.extend(_extract_json_tool_calls(response))

    # --- Native XML tool calls: <function=name>...</function> ---
    found.extend(_extract_xml_tool_calls(response))

    found = _drop_nested_actions(found, containers)

    # Stable sort: actions at the same offset keep their extraction order.
    found.sort(key=lambda pa: pa[0])
    return [action for _, action in found]


def _check_dangerous(command):
    """Soft guard against obvious LLM hallucinations (rm -rf /, format c:, etc.).

    NOT a security boundary — commands that pass are executed via shell=True with
    full filesystem access. Do not expose the LLM session to untrusted input.
    """
    cmd_lower = command.lower()

    # Standard pattern matching
    for pattern in ASSISTANT_DANGEROUS_PATTERNS:
        if pattern.lower() in cmd_lower:
            return f"Blocked dangerous pattern: {pattern}"

    # Detect command substitution that could hide dangerous commands
    # e.g., $(echo 'rm -rf /') or `echo 'rm -rf /'`
    subst_contents = re.findall(r'\$\((.+?)\)', command, re.DOTALL)
    subst_contents += re.findall(r'`(.+?)`', command)
    for inner in subst_contents:
        inner_check = _check_dangerous(inner)
        if inner_check:
            return f"Blocked dangerous pattern in command substitution: {inner.strip()[:60]}"

    # Detect eval/exec wrappers: eval "cmd", bash -c "cmd", sh -c "cmd"
    eval_match = re.search(
        r'(?:eval|bash\s+-c|sh\s+-c|cmd\s+/c)\s+["\'](.+?)["\']',
        command, re.IGNORECASE,
    )
    if eval_match:
        inner_check = _check_dangerous(eval_match.group(1))
        if inner_check:
            return f"Blocked dangerous pattern in eval/exec wrapper"

    # Detect quote-splitting bypasses: r''m, r""m -> rm
    # Remove all single and double quotes and re-check
    stripped = re.sub(r"['\"]", "", command)
    if stripped != command:
        for pattern in ASSISTANT_DANGEROUS_PATTERNS:
            if pattern.lower() in stripped.lower():
                return f"Blocked dangerous pattern (quote bypass): {pattern}"

    return None


def _get_clean_env():
    """Get a clean environment for command execution.

    Strips secrets via scrub_env() so child processes never see API keys,
    cloud credentials, or the agent key. Then layers on the encoding hints
    we actually want children to inherit.

    Also puts the venv's Scripts/bin dir at the front of PATH so shell
    commands resolve `python`/`pip`/`pytest` to the SAME interpreter that
    ```python``` blocks use. Without this the agent lives in a split-brain
    world: python blocks ran in the venv while `python -m pytest` in a
    shell hit the bare system Python (no pytest) and `pip` wasn't found
    at all (agent_bench s3 failure mode).
    """
    env = scrub_env()
    env["PYTHONIOENCODING"] = "utf-8"
    if IS_WINDOWS:
        env["PYTHONUTF8"] = "1"
    bin_dir = os.path.dirname(_PYTHON_BIN) if os.path.isabs(_PYTHON_BIN) else ""
    if bin_dir:
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        venv_root = os.path.dirname(bin_dir)
        if os.path.isfile(os.path.join(venv_root, "pyvenv.cfg")):
            env["VIRTUAL_ENV"] = venv_root
    return env


def _kill_process_tree(proc):
    """Kill a child and everything it started."""
    try:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, timeout=15,
                           stdin=subprocess.DEVNULL)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception as e:
        _log.debug("process tree kill failed for pid %s: %s", proc.pid, e)
    try:
        proc.kill()
    except Exception:
        pass


# Per-thread "has the user interrupted?" check, set by the agent loop around
# each action it runs. Thread-local: a chat tool running a command on another
# thread is not this run's to cancel.
_cancel_local = threading.local()


class CommandInterrupted(Exception):
    """The user interrupted the run while this command was executing."""

    def __str__(self):
        return "interrupted by the user before it finished"


def set_cancel_check(fn):
    """fn() -> bool, polled while a command runs on THIS thread; None clears it."""
    _cancel_local.check = fn


def _cancel_requested() -> bool:
    fn = getattr(_cancel_local, "check", None)
    try:
        return bool(fn and fn())
    except Exception:
        return False


def _run_capture(args, timeout, **kwargs):
    """subprocess.run(capture_output=True) whose timeout ends the WHOLE tree.

    subprocess.run kills only the direct child (the shell) and then waits
    for the output pipes to close. A grandchild still holding them — the
    `python server.py` or `npm run dev` the shell started — kept the wait
    going: a 2 s timeout returned after 12 s behind a 12 s sleep, and never
    behind a server. The tree is killed first, and the drain is bounded.

    The wait is taken in short slices so an interrupt (set_cancel_check) can
    end the tree the same way, raising CommandInterrupted.
    """
    if not IS_WINDOWS:
        kwargs.setdefault("start_new_session", True)   # own group, for killpg
    proc = subprocess.Popen(args, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **kwargs)
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while True:
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                raise subprocess.TimeoutExpired(args, timeout)
            try:
                out, err = proc.communicate(
                    timeout=0.25 if left is None else min(0.25, left))
                break
            except subprocess.TimeoutExpired:
                if _cancel_requested():
                    raise CommandInterrupted()
    except (subprocess.TimeoutExpired, CommandInterrupted):
        _kill_process_tree(proc)
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass   # something detached still holds the pipe; stop waiting
        raise
    except BaseException:
        _kill_process_tree(proc)
        raise
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


# `powershell -NoProfile -Command "<script>"` as the WHOLE command. Models that
# are unsure which shell a command lands in (bash or PowerShell, see
# _is_bash_syntax) wrap their script this way to be safe. The wrapper then goes
# through PowerShell twice: the outer one expands every $variable inside the
# double quotes (to nothing) and does not know `\"`, so the inner one gets a
# different script. Seen with Qwen3.8-Flash-Next (agent bench 2026-11-11):
#   powershell -NoProfile -Command "... | ForEach-Object { '{0}' -f $_.FullName }"
#     -> "You must provide a value expression following the '-f' operator"
#   powershell -NoProfile -Command "Set-Content app.js -Value 'console.log(\"ready\");'"
#     -> exit 0, and app.js holds  console.log(" ready\);
#   powershell -NoProfile -Command "$root='My Documents'; Remove-Item \"$root\Old Stuff\" -Recurse -Force"
#     -> $root is empty by the time the inner shell runs: the path is \Old Stuff
_PS_WRAPPER_RE = re.compile(
    r"^\s*(?:powershell|pwsh)(?:\.exe)?"
    r"(?:\s+-(?:NoProfile|NoP|NoLogo|NonInteractive|NonI|ExecutionPolicy\s+\S+|ep\s+\S+))*"
    r"\s+-(?:Command|c)\s+", re.IGNORECASE)


def unwrap_powershell_wrapper(command):
    """(script, True) when `command` is nothing but a PowerShell one-shot
    wrapper around one quoted script; otherwise (command, False).

    Only unwraps what it can read exactly: one double-quoted argument whose
    inner double quotes are all escaped (`\\"` or backtick), or one
    single-quoted argument. Anything after the closing quote, an unquoted
    script, or a -File / -EncodedCommand call is left alone.
    """
    m = _PS_WRAPPER_RE.match(command or "")
    if not m:
        return command, False
    rest = command[m.end():].strip()
    if len(rest) < 2:
        return command, False
    if rest[0] == '"' and rest[-1] == '"':
        inner = rest[1:-1]
        # every inner double quote has to be escaped, or the argument ended early
        if re.search(r'(?<![\\`])"', inner):
            return command, False
        inner = inner.replace('\\"', '"').replace('`"', '"')
    elif rest[0] == "'" and rest[-1] == "'":
        inner = rest[1:-1]
        if re.search(r"(?<!')'(?!')", inner.replace("''", "")):
            return command, False
        inner = inner.replace("''", "'")
    else:
        return command, False
    if not inner.strip():
        return command, False
    return inner.strip("\r\n"), True


_SHELL_NOTES = {
    "bash": ("[this command ran in Git Bash, because its text looked like bash. "
             "PowerShell cmdlets do not exist there, and an argument that starts "
             "with / is rewritten as a Windows path]"),
    "powershell": ("[this command ran in Windows PowerShell 5.1. Bash syntax does "
                   "not work there: no &&, no `ls -la`, no heredocs. Write plain "
                   "PowerShell, with no `powershell -Command \"...\"` around it]"),
    "pwsh": ("[this command ran in PowerShell 7. Bash-only syntax (`ls -la`, "
             "heredocs) does not work there. Write plain PowerShell, with no "
             "`pwsh -Command \"...\"` around it]"),
}


def run_shell_command(command, timeout=300, cwd=None):
    """
    Execute a shell command.
    On Windows: routes bash-style commands to Git Bash if available,
    otherwise translates common patterns to PowerShell.
    On Linux/Mac: uses /bin/sh.
    Returns (success, output) tuple.

    Timeout is capped at MAX_COMMAND_TIMEOUT from the sandbox so a misbehaving
    caller can't pin a child process indefinitely.
    """
    timeout = min(timeout, MAX_COMMAND_TIMEOUT)
    blocked = _check_dangerous(command)
    if blocked:
        return False, blocked
    # A script the model wrapped in `powershell -Command "..."` runs as the
    # script itself: PowerShell reads it once, not twice.
    command, was_wrapped = unwrap_powershell_wrapper(command)

    # stdin=DEVNULL everywhere: nothing the agent runs can be typed into —
    # there is no keyboard on the other end. Without it a command that
    # prompts (Read-Host, a y/N confirm, an interactive CLI) sat blocked until
    # the timeout; now the prompt reads EOF and fails at once with an error
    # the model can act on.
    ps_file = None
    shell_used = ""
    try:
        if IS_WINDOWS:
            use_bash = (not was_wrapped and not _looks_powershell(command)
                        and _is_bash_syntax(command))

            if use_bash and _GIT_BASH:
                # Route bash-style commands through Git Bash
                shell_used = "bash"
                # Same python3/pip3 shim as the PowerShell prelude below: in
                # Git Bash `python3` hit the Microsoft Store alias stub
                # ("Python was not found"), which broke a model's script loop
                # in the 2026-11-28 agent bench. Functions (exported for
                # subshells) on the command's own line keep line numbers.
                bash_prelude = ('python3() { python "$@"; }; pip3() { pip "$@"; }; '
                                'export -f python3 pip3 2>/dev/null; ')
                result = _run_capture(
                    [_GIT_BASH, "-c", bash_prelude + command],
                    text=True, timeout=timeout,
                    cwd=cwd, env=_get_clean_env(), stdin=subprocess.DEVNULL,
                    encoding="utf-8", errors="replace",
                )
            else:
                # PowerShell path — translate bash-isms if no Git Bash
                ps_cmd = _bash_to_powershell(command) if use_bash else command
                ps_bin = shutil.which("pwsh") or shutil.which("powershell")
                if ps_bin:
                    shell_used = "pwsh" if "pwsh" in os.path.basename(ps_bin).lower() else "powershell"
                    # Windows PowerShell 5.1 writes UTF-16 for `>` redirects,
                    # producing NUL-riddled files no downstream tool can read
                    # (agent_bench s5: result.txt was UTF-16 "57"). Force
                    # UTF-8 for redirects and console output.
                    # python3/pip3 don't exist in a Windows venv Scripts dir —
                    # python3 resolves to the Microsoft Store alias stub.
                    # Shim both onto the venv interpreter.
                    # $ProgressPreference: progress bars have no console to
                    # draw on and only add noise to captured output.
                    # The prelude shares line 1 with the script, so error
                    # positions ("At line:4") match the lines the model wrote.
                    ps_prelude = (
                        "$PSDefaultParameterValues['Out-File:Encoding']='utf8'; "
                        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
                        "$ProgressPreference='SilentlyContinue'; "
                        "function python3 { & python @args }; "
                        "function pip3 { & pip @args }; "
                    )
                    script = ps_prelude + ps_cmd
                    # The whole multi-line script goes in as ONE -Command
                    # argument (newlines, quotes and here-strings survive;
                    # -EncodedCommand would be tidier but turns stderr into
                    # CLIXML). Past the ~32k Windows command-line limit it
                    # runs from a temp .ps1 instead.
                    if len(script) < 24000:
                        ps_args = [ps_bin, "-NoProfile", "-NonInteractive",
                                   "-Command", script]
                    else:
                        fd, ps_file = tempfile.mkstemp(suffix=".ps1", prefix="artifex_")
                        with os.fdopen(fd, "w", encoding="utf-8-sig") as f:
                            f.write(script)
                        ps_args = [ps_bin, "-NoProfile", "-NonInteractive",
                                   "-ExecutionPolicy", "Bypass", "-File", ps_file]
                    result = _run_capture(
                        ps_args,
                        text=True, timeout=timeout,
                        cwd=cwd, env=_get_clean_env(), stdin=subprocess.DEVNULL,
                        encoding="utf-8", errors="replace",
                    )
                else:
                    # Fallback to cmd.exe
                    result = _run_capture(
                        ps_cmd, shell=True,
                        text=True, timeout=timeout,
                        cwd=cwd, env=_get_clean_env(), stdin=subprocess.DEVNULL,
                        encoding="utf-8", errors="replace",
                    )
        else:
            result = _run_capture(
                command, shell=True,
                text=True, timeout=timeout,
                cwd=cwd, env=_get_clean_env(), stdin=subprocess.DEVNULL,
                encoding="utf-8", errors="replace",
            )

        output = result.stdout
        if result.stderr:
            output += result.stderr
        ok = result.returncode == 0
        output = output.strip()
        if not ok and shell_used:
            # Which shell a command lands in is decided from its text (see
            # _is_bash_syntax). A model cannot see that choice, and its
            # failures then look random: the same `ls -la` works in one call
            # and fails in the next (agent bench 2026-11-11, a run stopped on
            # "too many consecutive failures" this way). Say it on failure.
            output += "\n" + _SHELL_NOTES[shell_used]
        return ok, output

    except subprocess.TimeoutExpired:
        return False, f"Command timed out after {timeout}s"
    except FileNotFoundError:
        tool_name = command.split()[0]
        return False, f"Tool not found: {tool_name}. Is it installed and in PATH?"
    except Exception as e:
        return False, f"Execution error: {e}"
    finally:
        if ps_file:
            try:
                os.remove(ps_file)
            except OSError:
                pass


def run_python_snippet(code, timeout=30, cwd=None):
    """
    Execute a Python code snippet using the venv's interpreter.
    Single-line: python -c. Multi-line: temp file.
    Returns (success, output) tuple.

    Timeout is capped at MAX_PYTHON_TIMEOUT from the sandbox.

    cwd sets the working directory for the child, so relative paths in the
    snippet resolve where the caller means them to. None inherits this
    process's cwd, which is what the agent loop wants (it chdirs into the
    run's workspace); callers with no cwd of their own — the chat tools —
    pass one explicitly.
    """
    timeout = min(timeout, MAX_PYTHON_TIMEOUT)
    blocked = _check_dangerous(code)
    if blocked:
        return False, blocked

    if cwd and not os.path.isdir(cwd):
        return False, f"Working directory does not exist: {cwd}"

    try:
        lines = code.strip().split("\n")

        if len(lines) == 1:
            result = _run_capture(
                [_PYTHON_BIN, "-c", code],
                text=True, timeout=timeout,
                env=_get_clean_env(), cwd=cwd, stdin=subprocess.DEVNULL,
                encoding="utf-8", errors="replace",
            )
        else:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as f:
                f.write(code)
                tmp_path = f.name
            try:
                result = _run_capture(
                    [_PYTHON_BIN, tmp_path],
                    text=True, timeout=timeout,
                    env=_get_clean_env(), cwd=cwd, stdin=subprocess.DEVNULL,
                    encoding="utf-8", errors="replace",
                )
            finally:
                os.unlink(tmp_path)

        output = result.stdout
        if result.stderr:
            output += result.stderr
        return (result.returncode == 0), output.strip()

    except subprocess.TimeoutExpired:
        return False, f"Python snippet timed out after {timeout}s"
    except Exception as e:
        return False, f"Python execution error: {e}"


def _ddgs_search_with_retry(query, max_results, retries=3):
    """Try DDGS library up to `retries` times with exponential backoff.
    Returns list of result dicts or None."""
    from duckduckgo_search import DDGS  # caller already checked importability

    for attempt in range(retries):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
            if results:
                return results
        except Exception as e:
            err = str(e).lower()
            # Known rate-limit indicators
            if "ratelimit" in err or "202" in err or "429" in err:
                pass  # expected, retry after sleep
            else:
                pass  # unknown error, still worth retrying

        # Exponential backoff with jitter
        if attempt < retries - 1:
            delay = (2 ** attempt) + random.uniform(0.5, 1.5)
            time.sleep(delay)

    return None


def _search_ddg_lite(query, max_results=8):
    """Fallback: scrape DuckDuckGo Lite HTML page using only stdlib.
    Returns list of {"title":..., "href":..., "body":...} dicts or None."""
    try:
        data = urlencode({"q": query}).encode("utf-8")
        req = Request(
            "https://lite.duckduckgo.com/lite/",
            data=data,
            headers={
                "User-Agent": _USER_AGENT,
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        with urlopen(req, timeout=10) as resp:
            if resp.status in (202, 403):
                return None  # rate limited
            body = resp.read(512_000)  # 512 KB max

        html_str = body.decode("utf-8", errors="replace")
        parser = _DDGLiteParser(max_results=max_results)
        parser.feed(html_str)

        if parser.results:
            return parser.results
        return None

    except Exception as e:
        _log.debug("DDG lite search failed: %s", e)
        return None


SEARCH_QUERY_MAX_WORDS = 8   # a plain query up to this long is sent as-is
_SEARCH_OPERATOR = re.compile(r"^(?:OR|AND|NOT)$|^-?site:\S*$|^-\S+$")
_SEARCH_NUMBER = re.compile(r"^(?:0x[0-9a-f]+|\d+(?:\.\d+)?)$", re.I)
SEARCH_SHORT_WORDS = 4


def search_query_variants(query):
    """The query/queries actually sent to the search engine.

    Qwen's hosted search does not rely on the model writing search-engine
    queries: the platform rewrites the query (several times) before retrieval.
    Bench 2026-12-04: self-hosted Qwen4 wrote 9-20 word, quoted, OR-joined,
    field-name queries; the engines timed out or returned unrelated pages.
    So, without telling the model anything: a plain query of up to 8 words
    goes as-is; otherwise send (1) the query without quotes/operators and
    (2) a short one - its first few topic words, numbers and repeats dropped.
    """
    q = " ".join((query or "").split())
    words = q.split()
    has_ops = '"' in q or any(_SEARCH_OPERATOR.match(w) for w in words)
    if len(words) <= SEARCH_QUERY_MAX_WORDS and not has_ops:
        return [q]
    cleaned = [w.strip('"\'()[]{}') for w in q.replace('"', " ").split()]
    cleaned = [w for w in cleaned if w and not _SEARCH_OPERATOR.match(w)]
    full = " ".join(cleaned[:12])
    short, seen = [], set()
    for w in cleaned:
        k = w.lower()
        if _SEARCH_NUMBER.match(w) or k in seen:
            continue
        seen.add(k)
        short.append(w)
        if len(short) == SEARCH_SHORT_WORDS:
            break
    out = []
    for v in (" ".join(short), full):
        if v and v not in out:
            out.append(v)
    return out or [q]


def _gateway_search_merged(variants, max_results):
    """Run each variant through the gateway in parallel; interleave, dedupe by URL.

    Drops results whose URL has no host (SearXNG's Brave engine returns
    "http:///go/v1/..." redirect stubs): web_read can never open them.
    A variant that has not answered in 40 s is skipped (long queries are what
    time out at the gateway), so one slow query cannot stall the round.
    """
    from concurrent.futures import ThreadPoolExecutor, wait
    from urllib.parse import urlparse
    pool = ThreadPoolExecutor(max_workers=max(1, len(variants)))
    futs = [pool.submit(_gateway_post, "/search", {"query": v, "max_results": max_results + 5})
            for v in variants]
    wait(futs, timeout=40)
    pool.shutdown(wait=False)
    lists = []
    for f in futs:
        ok, data = f.result() if f.done() else (False, None)
        lists.append([r for r in ((data or {}).get("results") or [] if ok else [])
                      if urlparse(r.get("url", "")).hostname])
    merged, seen = [], set()
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x) and x[i].get("url") not in seen:
                seen.add(x[i].get("url"))
                merged.append(x[i])
    return merged[:max_results]


def run_web_search(query, max_results=8):
    """
    Run a web search with retry and fallback.

    Layer 0: Web Gateway (SearXNG via Docker proxy, sanitized).
    Layer 1: duckduckgo-search library with 3 retries + backoff.
    Layer 2: DuckDuckGo Lite HTML scrape (stdlib only).
    Layer 3: Informative error message.

    Results are cached in _last_search_results so the model can
    follow up with @web_read(N) to read a specific result page.
    """
    global _last_search_results

    # --- Layer 0: Web Gateway (preferred — sanitized, SearXNG-backed) ---
    if _check_gateway():
        variants = search_query_variants(query)
        gw_results = _gateway_search_merged(variants, max_results)
        if gw_results:
            first = _remember_search_results([
                {"title": r.get("title", ""), "url": r.get("url", ""), "body": r.get("snippet", "")}
                for r in gw_results
            ])
            lines = []
            if variants != [query.strip()]:
                # Factual, like the queries Qwen's hosted search reports back; no advice.
                lines += ["Searched: " + " | ".join(f'"{v}"' for v in variants), ""]
            for i, r in enumerate(gw_results, first):
                lines.append(f"[{i}] {r.get('title', 'No title')}")
                lines.append(f"    {r.get('url', '')}")
                snippet = r.get("snippet", "")
                if snippet:
                    lines.append(f"    {snippet[:400]}")
                lines.append("")
            lines.append("Use @web_read(N) to read the full page for result N.")
            return True, "\n".join(lines)

    # --- Layer 1: DDGS library with retry (fallback for non-Docker use) ---
    results = None
    try:
        from duckduckgo_search import DDGS  # noqa: F401 — import test
        results = _ddgs_search_with_retry(query, max_results)
    except ImportError:
        pass  # library not installed, skip to fallback

    # --- Layer 2: Lite HTML fallback ---
    if not results:
        results = _search_ddg_lite(query, max_results)

    # --- Layer 3: Both failed ---
    if not results:
        if _per_search_numbering():
            _last_search_results = []
        # Was "DuckDuckGo may be rate-limiting requests. Try again in a minute": with the
        # gateway up, the usual cause is a long query that timed out (gateway 504), and the
        # model read the old text as "search is down" and never searched again (bench v31).
        return True, "No results found."   # neutral: the old "DuckDuckGo may be rate-limiting" text made a model give up on search

    # --- Format results (same as before) ---
    first = _remember_search_results([
        {"title": r.get("title", ""), "url": r.get("href", ""), "body": r.get("body", "")}
        for r in results
    ])

    lines = []
    for i, r in enumerate(results, first):
        lines.append(f"[{i}] {r.get('title', 'No title')}")
        lines.append(f"    {r.get('href', '')}")
        body = r.get("body", "")
        if body:
            lines.append(f"    {body[:400]}")
        lines.append("")

    lines.append("Use @web_read(N) to read the full page for result N.")
    return True, "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Chunked file reader
# ─────────────────────────────────────────────────────────────────────────────

_READ_CHUNK_SIZE = 3000   # chars per chunk (legacy default — use _get_read_chunk_size())


def _get_read_chunk_size():
    """Get chunk size from the active context profile."""
    from core.config import get_context_profile
    return get_context_profile().read_chunk_size
_MAX_FILE_SIZE = 1_048_576  # 1 MB hard cap


_RANGE_DEFAULT_LINES = 80
_RANGE_MAX_LINES = 400


def run_read_file(content):
    """
    Read a file in chunks that fit the model's context, or a line range.

    content format: "filepath|chunk_num" (chunk_num defaults to 1) or
    "filepath|L<start>-<end>" for numbered lines start..end.
    If the filepath is a URL, redirect to run_web_read() automatically.
    Returns (success, output) tuple.
    """
    parts = content.rsplit("|", 1)
    filepath = parts[0].strip()
    spec = parts[1].strip() if len(parts) > 1 else "1"
    line_range = None
    explicit_chunk = False   # "cN": the raw chunk, even where a skeleton applies
    m = re.fullmatch(r"L(\d+)-(\d+)", spec)
    if m:
        line_range = (int(m.group(1)), int(m.group(2)))
        chunk_num = 1
    else:
        mc = re.fullmatch(r"[cC](\d+)", spec)
        if mc:
            explicit_chunk = True
            spec = mc.group(1)
        try:
            chunk_num = int(spec)
        except ValueError:
            chunk_num = 1

    # Auto-detect URLs and redirect to web_read
    if filepath.startswith(("http://", "https://", "www.")):
        return run_web_read(filepath)

    # Resolve relative paths from cwd
    if not os.path.isabs(filepath):
        filepath = os.path.join(os.getcwd(), filepath)

    if not os.path.isfile(filepath):
        # Models write the line into the path: "a.py|348", "a.py:348",
        # "a.py:300-380", "a.py#L348" (observed: Qwen3.8 twice in one run,
        # both failed). Read that region instead of failing.
        m = re.fullmatch(r"(.+?\.\w{1,8})\s*(?:\||:|#L?)\s*(\d+)(?:\s*-\s*(\d+))?",
                         filepath)
        if m and os.path.isfile(m.group(1)):
            filepath = m.group(1)
            first = int(m.group(2))
            line_range = ((first, int(m.group(3))) if m.group(3) else
                          (max(1, first - 20), first + _RANGE_DEFAULT_LINES - 21))
        else:
            return False, f"File not found: {filepath}"

    # Size check
    file_size = os.path.getsize(filepath)
    if file_size > _MAX_FILE_SIZE:
        return False, (
            f"File too large: {file_size / 1_048_576:.1f} MB "
            f"(max {_MAX_FILE_SIZE // 1_048_576} MB). "
            "Use a shell command to read specific sections instead."
        )

    # Binary detection (check first 512 bytes for null bytes)
    try:
        with open(filepath, "rb") as f:
            sample = f.read(512)
        if b"\x00" in sample:
            return False, (
                f"Binary file detected: {os.path.basename(filepath)}. "
                "Cannot display binary content. Use a shell command to inspect it."
            )
    except Exception as e:
        return False, f"Cannot read file: {e}"

    # Read with encoding fallback
    text = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(filepath, "r", encoding=encoding) as f:
                text = f.read()
            break
        except (UnicodeDecodeError, ValueError):
            continue

    if text is None:
        return False, "Cannot decode file — unsupported encoding."

    lines = text.split("\n")
    total_lines = len(lines)

    if line_range is not None:
        start, end = line_range
        start = max(1, start)
        if start > total_lines:
            return False, f"Line {start} is past the end ({total_lines} lines)."
        end = min(total_lines, max(start, end), start + _RANGE_MAX_LINES - 1)
        width = len(str(end))
        body = "\n".join(f"{i:>{width}}| {lines[i - 1]}" for i in range(start, end + 1))
        return True, (f"File: {os.path.basename(filepath)} (lines {start}-{end} of "
                      f"{total_lines}; the 'N| ' prefix is not part of the file)\n---\n"
                      f"{body}\n---")

    # Smart skeleton for large Python files (chunk 1 only)
    if (filepath.endswith(".py") and total_lines > 200 and chunk_num == 1
            and not explicit_chunk):
        skeleton = _python_file_skeleton(filepath, text, lines)
        if skeleton is not None:
            return True, skeleton

    # Build chunks on line boundaries
    chunk_size = _get_read_chunk_size()
    chunks = []
    current_chunk = []
    current_size = 0

    for line in lines:
        line_len = len(line) + 1  # +1 for the newline
        # If a single line exceeds chunk size, force-split it
        if line_len > chunk_size and not current_chunk:
            for i in range(0, len(line), chunk_size):
                chunks.append(line[i:i + chunk_size])
            continue

        if current_size + line_len > chunk_size and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = []
            current_size = 0

        current_chunk.append(line)
        current_size += line_len

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    total_chunks = len(chunks)

    if chunk_num < 1 or chunk_num > total_chunks:
        return False, f"Invalid chunk {chunk_num} — file has {total_chunks} chunk(s)."

    chunk_text = chunks[chunk_num - 1]

    # Calculate line range for this chunk
    lines_before = sum(c.count("\n") + 1 for c in chunks[:chunk_num - 1])
    chunk_lines = chunk_text.count("\n") + 1
    start_line = lines_before + 1
    end_line = lines_before + chunk_lines

    # Build output
    fname = os.path.basename(filepath)
    header = f"File: {fname} (chunk {chunk_num}/{total_chunks}, lines {start_line}-{end_line} of {total_lines})"

    result = [header]

    if chunk_num < total_chunks:
        result.append(f'[Next: @read_file("{filepath}", chunk={chunk_num + 1})]')

    result.extend(["---", chunk_text, "---"])

    return True, "\n".join(result)


# ─────────────────────────────────────────────────────────────────────────────
# Smart file reading — skeleton view + function-level drill-down
# ─────────────────────────────────────────────────────────────────────────────

def _python_file_skeleton(filepath, text, lines):
    """Generate a skeleton view for a large Python file.

    Returns a structured overview (imports + symbol listing) instead of raw
    source.  Returns None if AST extraction fails so the caller can fall back
    to chunked reading.
    """
    try:
        from tools.codebase_tools import _extract_python_symbols
    except ImportError:
        return None

    try:
        rel_path = os.path.relpath(filepath)
    except ValueError:   # Windows: the file is on another drive than the cwd
        rel_path = filepath
    try:
        symbols = _extract_python_symbols(filepath, rel_path)
    except Exception:
        return None

    total_lines = len(lines)

    # Header: imports and module docstring (up to first def/class, max 40 lines)
    header_end = 0
    for i, line in enumerate(lines[:50]):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "class ", "async def ")):
            header_end = i
            break
    else:
        header_end = min(40, total_lines)

    header = "\n".join(lines[:header_end]).rstrip()

    # Symbol listing grouped by kind
    classes = [s for s in symbols if s.kind == "class"]
    functions = [s for s in symbols if s.kind == "function"]
    methods = [s for s in symbols if s.kind == "method"]

    sym_lines = []
    if classes:
        sym_lines.append("CLASSES:")
        for s in classes:
            sym_lines.append(f"  L{s.line}: {s.signature}")
    if functions:
        sym_lines.append("FUNCTIONS:")
        for s in functions:
            sym_lines.append(f"  L{s.line}: {s.signature}")
    if methods:
        sym_lines.append(f"METHODS ({len(methods)}):")
        for s in methods:
            sym_lines.append(f"  L{s.line}: {s.parent}.{s.name}()")

    chunk_size = _get_read_chunk_size()
    total_chunks = max(1, len(text) // chunk_size + 1)

    result = [
        f"File: {os.path.basename(filepath)} ({total_lines} lines) — SKELETON VIEW",
        f"Large file. Showing structure + imports. "
        f'Use @read_function("{rel_path}", "name") to read a specific function/class.',
        "---",
        "IMPORTS + HEADER:",
        header,
        "---",
        f"SYMBOLS ({len(symbols)} definitions):",
        "\n".join(sym_lines) if sym_lines else "  (no symbols found)",
        "---",
        f'Drill into a function: @read_function("{rel_path}", "function_name")',
        f'Read raw chunks: @read_file("{rel_path}", chunk=N) (N = 1 to about {total_chunks})',
    ]
    return "\n".join(result)


def run_read_function(content):
    """Read a specific function/class from a Python file using AST line ranges.

    content format: "filepath|function_name"
    Returns (success, output) tuple.
    """
    import ast as _ast

    parts = content.split("|", 1)
    if len(parts) != 2:
        return False, 'Usage: @read_function("path/to/file.py", "function_name")'

    filepath, name = parts[0].strip(), parts[1].strip()

    if not os.path.isabs(filepath):
        filepath = os.path.join(os.getcwd(), filepath)

    if not os.path.isfile(filepath):
        return False, f"File not found: {filepath}"

    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError as e:
        return False, f"Cannot read file: {e}"

    file_lines = source.split("\n")

    try:
        tree = _ast.parse(source, filename=filepath)
    except SyntaxError as e:
        return False, f"Syntax error in {os.path.basename(filepath)}: {e}"

    # Find the target node — check top-level and class methods
    target = None
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
            if node.name == name:
                target = node
                break

    if target is None:
        # Try class.method format: "ClassName.method_name"
        if "." in name:
            cls_name, method_name = name.rsplit(".", 1)
            for node in _ast.walk(tree):
                if isinstance(node, _ast.ClassDef) and node.name == cls_name:
                    for child in _ast.iter_child_nodes(node):
                        if isinstance(child, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                            if child.name == method_name:
                                target = child
                                break

    if target is None:
        return False, f"Symbol '{name}' not found in {os.path.basename(filepath)}"

    start = target.lineno - 1   # 0-indexed
    end = target.end_lineno     # end_lineno is 1-indexed, correct for slicing

    func_lines = file_lines[start:end]
    func_text = "\n".join(func_lines)

    header = (
        f"Function: {name} "
        f"(lines {start + 1}-{end} of {len(file_lines)} in {os.path.basename(filepath)})"
    )

    return True, f"{header}\n---\n{func_text}\n---"


# ─────────────────────────────────────────────────────────────────────────────
# Web page reader / condenser
# ─────────────────────────────────────────────────────────────────────────────

_WEB_READ_MAX_BODY = 5_242_880   # 5 MB max download (PDFs can be larger)
_WEB_READ_TIMEOUT = 20           # seconds (PDFs need more time)
# chars of clean text to return; 3500 was the 8K-ctx-era value — at modern
# ctx windows a fuller page beats a lossy cut.
_WEB_READ_TRUNCATE = int(os.environ.get("ARTIFEX_WEB_READ_TRUNCATE", "12000"))

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# Tags that contain boilerplate, not article content
_STRIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "iframe"}


def _is_pdf_url(url):
    """Check if a URL points to a PDF file."""
    # Strip query params and fragments for extension check
    path = url.split("?")[0].split("#")[0].lower()
    return path.endswith(".pdf")


def _extract_pdf_text(pdf_bytes, max_pages=30):
    """
    Extract text from PDF bytes using pypdf (preferred) or PyPDF2 (fallback).
    Returns extracted text or None if no PDF library is available.
    """
    # Try pypdf first (modern, actively maintained)
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for i, page in enumerate(reader.pages[:max_pages]):
            text = page.extract_text()
            if text and text.strip():
                pages.append(f"--- Page {i + 1} ---\n{text.strip()}")
        if pages:
            result = "\n\n".join(pages)
            if len(reader.pages) > max_pages:
                result += f"\n\n[...showing first {max_pages} of {len(reader.pages)} pages]"
            return result
        return "(PDF contained no extractable text — may be scanned/image-based.)"
    except ImportError:
        pass
    except Exception as e:
        _log.debug("pypdf extraction failed: %s", e)

    # Fallback: PyPDF2 (older but commonly installed)
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for i, page in enumerate(reader.pages[:max_pages]):
            text = page.extract_text()
            if text and text.strip():
                pages.append(f"--- Page {i + 1} ---\n{text.strip()}")
        if pages:
            result = "\n\n".join(pages)
            if len(reader.pages) > max_pages:
                result += f"\n\n[...showing first {max_pages} of {len(reader.pages)} pages]"
            return result
        return "(PDF contained no extractable text — may be scanned/image-based.)"
    except ImportError:
        pass
    except Exception as e:
        _log.debug("PyPDF2 extraction failed: %s", e)

    return None  # No PDF library available


def _extract_page_text_lxml(html_bytes, encoding="utf-8"):
    """Use lxml to parse HTML and extract clean text."""
    try:
        doc = lxml.html.fromstring(html_bytes)
    except Exception as e:
        _log.debug("lxml HTML parse failed, falling back to raw decode: %s", e)
        return html_bytes.decode(encoding, errors="replace")

    # Remove boilerplate tags
    for tag in _STRIP_TAGS:
        for el in doc.iter(tag):
            el.getparent().remove(el)

    text = doc.text_content()
    # Collapse runs of whitespace / blank lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


class _SimpleHTMLStripper(HTMLParser):
    """Stdlib fallback: strips tags and extracts text."""

    def __init__(self):
        super().__init__()
        self._parts = []
        self._skip = False
        self._skip_tags = _STRIP_TAGS

    def handle_starttag(self, tag, attrs):
        if tag in self._skip_tags:
            self._skip = True

    def handle_endtag(self, tag):
        if tag in self._skip_tags:
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)

    def get_text(self):
        text = " ".join(self._parts)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()


class _DDGLiteParser(HTMLParser):
    """Parse DuckDuckGo Lite HTML results into structured dicts."""

    def __init__(self, max_results=8):
        super().__init__()
        self.results = []
        self._max = max_results
        self._state = "IDLE"       # IDLE -> TITLE -> SNIPPET_WAIT -> SNIPPET
        self._current = {}
        self._text_buf = []

    def handle_starttag(self, tag, attrs):
        if len(self.results) >= self._max:
            return
        attrs_dict = dict(attrs)

        if tag == "a" and self._state == "IDLE":
            cls = attrs_dict.get("class", "")
            href = attrs_dict.get("href", "")
            # DDG Lite uses class="result-link" for result links
            if "result-link" in cls or (href.startswith("http") and "duckduckgo" not in href):
                self._state = "TITLE"
                self._current = {"href": href}
                self._text_buf = []

        elif tag == "td" and self._state == "SNIPPET_WAIT":
            cls = attrs_dict.get("class", "")
            if "result-snippet" in cls:
                self._state = "SNIPPET"
                self._text_buf = []

    def handle_endtag(self, tag):
        if len(self.results) >= self._max:
            return

        if tag == "a" and self._state == "TITLE":
            self._current["title"] = " ".join(self._text_buf).strip()
            self._state = "SNIPPET_WAIT"
            self._text_buf = []

        elif tag == "td" and self._state == "SNIPPET":
            self._current["body"] = " ".join(self._text_buf).strip()
            if self._current.get("href"):
                self.results.append(self._current)
            self._current = {}
            self._state = "IDLE"

    def handle_data(self, data):
        if self._state in ("TITLE", "SNIPPET"):
            self._text_buf.append(data.strip())


def _extract_page_text_stdlib(html_bytes, encoding="utf-8"):
    """Stdlib fallback for HTML → text."""
    html_str = html_bytes.decode(encoding, errors="replace")
    parser = _SimpleHTMLStripper()
    try:
        parser.feed(html_str)
    except Exception:
        return html_str
    return parser.get_text()


def _private_address_reason(url):
    """Why `url` must not be fetched directly, or None.

    The web gateway refuses private, loopback and link-local targets; the
    direct fallback fetched anything, so a page the model read could send it
    to http://127.0.0.1:<port>/ or a cloud metadata address and get the
    answer back as "page text". Every address the host resolves to is
    checked. A name that does not resolve is left to the fetch to report.
    ARTIFEX_WEB_READ_ALLOW_PRIVATE=1 turns the check off (local dev servers).
    """
    if os.environ.get("ARTIFEX_WEB_READ_ALLOW_PRIVATE", "").strip().lower() in (
            "1", "true", "yes", "on"):
        return None
    from urllib.parse import urlparse
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return "unparseable URL"
    if not host:
        return "no host in URL"
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return None
    for info in infos:
        addr = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return f"{host} resolves to a private or local address ({ip})"
    return None


class _PublicOnlyRedirects(HTTPRedirectHandler):
    """Apply the private-address check to every redirect hop as well."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        reason = _private_address_reason(newurl)
        if reason:
            raise URLError(f"redirect blocked: {reason}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def run_web_read(ref):
    """
    Fetch a web page and extract its main text content.

    ref: a URL string, or a result number N as printed by @search() (numbering
         continues across searches, so N is unique).
    Returns (success, output) tuple.

    When the web gateway is available, content is fetched and sanitized through
    the gateway (trafilatura extraction, prompt injection detection).
    Falls back to direct fetch for non-Docker use.
    """
    # Resolve reference — number means search result index
    url = None
    title = None
    if ref.isdigit():
        hit, err = _lookup_search_result(int(ref))
        if err:
            return False, err
        url = hit["url"]
        title = hit["title"]
    else:
        url = ref.strip()

    if not url:
        return False, "No URL to fetch."

    # Ensure URL has a scheme
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    # --- Gateway path (preferred — sanitized + prompt injection detection) ---
    if _check_gateway():
        ok, data = _gateway_post("/fetch", {"url": url, "max_chars": _WEB_READ_TRUNCATE})
        if ok:
            text = data.get("text", "")
            gw_title = data.get("title") or title or url
            warnings = data.get("warnings", [])

            if not text:
                return True, "(Page returned no readable text content.)"

            header = f"Source: {gw_title}\nURL: {data.get('url', url)}\n---"

            if warnings:
                header += f"\n[Security warnings: {'; '.join(warnings)}]"

            if len(text) > _WEB_READ_TRUNCATE:
                text = text[:_WEB_READ_TRUNCATE]
                return True, f"{header}\n[Truncated — content is partial.]\n{text}"

            return True, f"{header}\n{text}"
        else:
            # Gateway returned an error — include it
            return False, f"Web gateway error: {data}"

    # --- Direct fallback (non-Docker use) ---

    blocked = _private_address_reason(url)
    if blocked:
        return False, (f"Blocked: {blocked}. Pages on this machine or the "
                       "local network are not fetched.")

    # Detect if this is a PDF URL
    is_pdf = _is_pdf_url(url)

    # Fetch
    try:
        req = Request(url, headers={"User-Agent": _USER_AGENT})
        with build_opener(_PublicOnlyRedirects).open(
                req, timeout=_WEB_READ_TIMEOUT) as resp:
            # Check content length if available
            cl = resp.headers.get("Content-Length")
            if cl and int(cl) > _WEB_READ_MAX_BODY:
                return False, f"Page too large ({int(cl) // 1024} KB). Cannot fetch."

            body = resp.read(_WEB_READ_MAX_BODY)

            # Detect content type
            ct = resp.headers.get("Content-Type", "")
            if "application/pdf" in ct:
                is_pdf = True

            # Detect encoding from Content-Type header
            encoding = "utf-8"
            if "charset=" in ct:
                encoding = ct.split("charset=")[-1].split(";")[0].strip()

    except HTTPError as e:
        return False, f"HTTP {e.code}: {e.reason} — {url}"
    except URLError as e:
        return False, f"Network error: {e.reason}"
    except TimeoutError:
        return False, f"Request timed out after {_WEB_READ_TIMEOUT}s — {url}"
    except Exception as e:
        return False, f"Fetch error: {e}"

    # --- PDF handling ---
    if is_pdf:
        header = f"Source: {title or url}\nURL: {url}\nType: PDF\n---"
        text = _extract_pdf_text(body)
        if text is None:
            return False, (
                f"{header}\n"
                "Cannot extract PDF text — no PDF library installed.\n"
                "Install one with: pip install pypdf\n"
                "Then try @web_read again."
            )

        if len(text) > _WEB_READ_TRUNCATE:
            text = text[:_WEB_READ_TRUNCATE]
            return True, f"{header}\n[PDF truncated. Use @download to save full PDF locally.]\n{text}"

        return True, f"{header}\n{text}"

    # --- HTML handling ---
    if _HAS_LXML:
        text = _extract_page_text_lxml(body, encoding)
    else:
        text = _extract_page_text_stdlib(body, encoding)

    if not text:
        return True, "(Page returned no readable text content.)"

    # Build output with source info
    header = f"Source: {title or url}\nURL: {url}\n---"

    if len(text) > _WEB_READ_TRUNCATE:
        text = text[:_WEB_READ_TRUNCATE]
        return True, f"{header}\n[Page truncated. Content is partial.]\n{text}"

    return True, f"{header}\n{text}"


def run_download(content):
    """
    Download a file from a URL.

    content format: "url" or "url|filename"
    Returns (success, output) tuple.

    When the web gateway is available, files are downloaded to a quarantined
    tmpfs directory (RAM-backed, auto-deleted on session end). Falls back to
    direct download to ./output/ for non-Docker use.
    """
    parts = content.split("|", 1)
    url = parts[0].strip()
    custom_name = parts[1].strip() if len(parts) > 1 else None

    # Ensure URL has a scheme
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    # --- Gateway path (preferred — quarantined in tmpfs) ---
    if _check_gateway():
        payload = {"url": url}
        if custom_name:
            payload["filename"] = custom_name
        ok, data = _gateway_post("/download", payload)
        if ok:
            qid = data.get("quarantine_id", "unknown")
            fname = data.get("filename", "unknown")
            size = data.get("size_bytes", 0)
            if size > 1024 * 1024:
                size_str = f"{size / (1024*1024):.1f} MB"
            else:
                size_str = f"{size // 1024} KB"
            return True, (
                f"Downloaded: {fname} ({size_str})\n"
                f"Quarantine ID: {qid}\n"
                f"Status: Held in secure quarantine (RAM-backed, auto-deleted on session end).\n"
                f"Content type: {data.get('content_type', 'unknown')}"
            )
        else:
            return False, f"Download blocked by web gateway: {data}"

    # --- Direct fallback (non-Docker use) ---

    # Determine filename
    if custom_name:
        filename = os.path.basename(custom_name)  # strip path traversal
    else:
        # Extract from URL path
        from urllib.parse import urlparse
        path = urlparse(url).path
        filename = os.path.basename(path) or "downloaded_file"

    # Sanitize filename: remove dangerous chars, .., and cap length
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    filename = filename.replace("..", "")
    filename = filename.strip(". ")  # no leading/trailing dots or spaces
    if not filename:
        filename = "downloaded_file"
    if len(filename) > 200:
        ext = os.path.splitext(filename)[1][:20]
        filename = filename[:200 - len(ext)] + ext
    dest = os.path.join(os.getcwd(), filename)

    # Download
    try:
        req = Request(url, headers={"User-Agent": _USER_AGENT})
        with urlopen(req, timeout=30) as resp:
            cl = resp.headers.get("Content-Length")
            if cl and int(cl) > 50_000_000:  # 50 MB hard limit
                return False, f"File too large ({int(cl) // 1_048_576} MB). Max 50 MB."

            with open(dest, "wb") as f:
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 50_000_000:
                        f.close()
                        os.unlink(dest)
                        return False, "Download exceeded 50 MB limit. Aborted."
                    f.write(chunk)

        size_kb = os.path.getsize(dest) / 1024
        if size_kb > 1024:
            size_str = f"{size_kb / 1024:.1f} MB"
        else:
            size_str = f"{size_kb:.0f} KB"

        return True, (
            f"Downloaded: {filename} ({size_str})\n"
            f"Saved to: {dest}\n"
            f"Use @read_file(\"{filename}\") to read its contents."
        )

    except HTTPError as e:
        return False, f"HTTP {e.code}: {e.reason} — {url}"
    except URLError as e:
        return False, f"Network error: {e.reason}"
    except TimeoutError:
        return False, f"Download timed out after 30s — {url}"
    except Exception as e:
        return False, f"Download error: {e}"


def run_glob(content):
    """
    Find files matching a glob pattern.

    content format: "pattern" or "pattern|base_dir" or "pattern|base_dir|+all"
    The +all flag disables venv/node_modules filtering (for troubleshooting).
    Returns (success, output) tuple.
    """
    import glob as _glob

    parts = content.split("|")
    pattern = parts[0].strip()
    base_dir = parts[1].strip() if len(parts) > 1 and parts[1].strip() else os.getcwd()
    include_all = any(p.strip().lower() == "+all" for p in parts[2:])

    if not os.path.isabs(base_dir):
        base_dir = os.path.join(os.getcwd(), base_dir)

    # Directories excluded by default (override with +all flag)
    _GLOB_SKIP = {"venv", ".venv", "env", "node_modules", "__pycache__",
                   ".git", ".mypy_cache", ".pytest_cache", ".tox",
                   "dist", "build", "egg-info", ".idea", ".vs", ".vscode"}

    full_pattern = os.path.join(base_dir, pattern)
    raw_matches = sorted(_glob.glob(full_pattern, recursive=True))

    if include_all:
        matches = raw_matches
    else:
        # Filter out matches inside skipped directories
        matches = []
        for m in raw_matches:
            rel = os.path.relpath(m, base_dir)
            seg = rel.replace("\\", "/").split("/")
            if not any(p in _GLOB_SKIP for p in seg):
                matches.append(m)

    if not matches:
        skipped = len(raw_matches) - len(matches) if raw_matches else 0
        msg = f"No files matched: {pattern}"
        if skipped:
            msg += f" ({skipped} matches in venv/node_modules/etc excluded — use +all flag to include)"
        return True, msg

    lines = [f"Found {len(matches)} match(es) for: {pattern}"]
    for m in matches[:100]:
        try:
            rel = os.path.relpath(m, base_dir)
            if os.path.isfile(m):
                size = os.path.getsize(m)
                size_str = f"{size:,}B" if size < 1024 else f"{size//1024}KB"
                lines.append(f"  {rel} ({size_str})")
            else:
                lines.append(f"  {rel}/")
        except ValueError:
            lines.append(f"  {m}")

    if len(matches) > 100:
        lines.append(f"  ... and {len(matches) - 100} more")

    return True, "\n".join(lines)


def run_grep(content):
    """
    Search file contents with a regex pattern.

    content format: "pattern|path|flags"
    path can be a file, directory, or glob pattern.
    flags: "i" for case-insensitive (optional).
    Returns (success, output) tuple.
    """
    import glob as _glob

    # Split from the RIGHT: the pattern is a regex and `a|b` is its commonest
    # construct. Split from the left, "foo|bar|src|" searched for "foo" in a
    # path called "bar" and reported "no matches in 0 files".
    pattern, path, flags_str = split_grep_content(content)
    pattern = pattern.strip()
    path = path.strip() or os.getcwd()
    flags_str = flags_str.strip().lower()

    re_flags = re.IGNORECASE if "i" in flags_str else 0

    try:
        regex = re.compile(pattern, re_flags)
    except re.error as e:
        return False, f"Invalid regex: {e}"

    # Resolve path
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)

    # Collect files to search
    _TEXT_EXTS = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".c", ".cpp", ".h",
        ".cs", ".rb", ".php", ".sh", ".bat", ".ps1", ".yaml", ".yml", ".json", ".toml",
        ".ini", ".cfg", ".conf", ".txt", ".md", ".rst", ".html", ".css", ".xml", ".sql",
    }
    _SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache"}

    files = []
    if os.path.isfile(path):
        files = [path]
    elif os.path.isdir(path):
        for root, dirs, fnames in os.walk(path):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            for fname in fnames:
                if os.path.splitext(fname)[1].lower() in _TEXT_EXTS:
                    files.append(os.path.join(root, fname))
    else:
        # Treat as glob
        files = _glob.glob(path, recursive=True)

    results = []
    files_searched = 0
    sensitive_skipped = 0
    for filepath in files[:200]:
        if not os.path.isfile(filepath):
            continue
        # The policy hook sees only the path as written. A glob ("./.en*")
        # or a directory walk reaches key material it would have refused by
        # name, so every file is checked again here.
        if path_is_sensitive(filepath):
            sensitive_skipped += 1
            continue
        files_searched += 1
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    if regex.search(line):
                        try:
                            rel = os.path.relpath(filepath)
                        except ValueError:
                            rel = filepath
                        results.append(f"{rel}:{lineno}: {line.rstrip()}")
                        if len(results) >= 100:
                            break
        except Exception as e:
            _log.debug("File grep skipped %s: %s", filepath, e)
        if len(results) >= 100:
            results.append("... (limit reached — refine your pattern)")
            break

    skipped_note = (f" ({sensitive_skipped} protected file(s) such as .env or "
                    "credentials were not searched.)" if sensitive_skipped else "")
    if not results:
        return True, (f"No matches for '{pattern}' in {files_searched} file(s) "
                      f"searched.{skipped_note}")

    header = f"Found {len(results)} match(es) for '{pattern}':{skipped_note}\n"
    return True, header + "\n".join(results)


# OLD value of an edit_file action that means "replace the whole file": the
# native write_file tool called with overwrite=true (core/native_agent_tools.py).
OVERWRITE_MARK = "\x01overwrite"


def run_edit_file(content):
    """
    Make a targeted string replacement in a file.

    content format (NUL-delimited): "path\x00old_string\x00new_string"
    Fails if old_string is not found or appears more than once.
    Returns (success, output) tuple.
    """
    parts = content.split("\x00", 2)
    if len(parts) != 3:
        return False, "Edit format error."

    path, old_str, new_str = parts
    path = path.strip()
    overwrite = old_str == OVERWRITE_MARK
    if overwrite:
        old_str = ""

    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)

    if overwrite and os.path.isfile(path):
        # Whole-file replacement, asked for explicitly. Line endings and a
        # BOM follow the file being replaced.
        if path.endswith(".py"):
            try:
                compile(new_str, path, "exec")
            except SyntaxError as e:
                return False, (f"REJECTED - the new content has a Python syntax error "
                               f"(line {e.lineno}: {e.msg}). {os.path.basename(path)} was not changed.")
        try:
            with open(path, "rb") as f:
                head = f.read(65536)
        except OSError as e:
            return False, f"Cannot read {path}: {e}"
        text = new_str.replace("\r\n", "\n")
        if text and not text.endswith("\n"):
            text += "\n"
        if b"\r\n" in head:
            text = text.replace("\n", "\r\n")
        enc = "utf-8-sig" if head.startswith(b"\xef\xbb\xbf") else "utf-8"
        try:
            with open(path, "w", encoding=enc, newline="") as f:
                f.write(text)
        except OSError as e:
            return False, f"Cannot write {path}: {e}"
        return True, (f"Replaced {os.path.basename(path)} "
                      f"({new_str.count(chr(10)) + 1} lines)")

    if not os.path.isfile(path):
        # Create-file form: empty OLD + nonexistent target. Models reach for
        # this constantly (observed across Qwen3.6 bench runs); it is safe
        # and unambiguous, so support it instead of erroring.
        if not old_str.strip():
            if path.endswith(".py"):
                try:
                    compile(new_str, path, "exec")
                except SyntaxError as e:
                    return False, f"New file has a Python syntax error: {e}"
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(new_str if new_str.endswith("\n") or not new_str
                            else new_str + "\n")
            except OSError as e:
                return False, f"Cannot create {path}: {e}"
            n_lines = new_str.count("\n") + 1
            return True, f"Created {os.path.basename(path)} ({n_lines} lines)"
        return False, f"File not found: {path}"

    # Read with encoding fallback. newline="" keeps the file's own line
    # endings visible: the edit used to read in universal-newline mode and
    # write in the platform's, so one changed character turned every line of
    # an LF file into CRLF on Windows (a whole-file diff in the auto-commit),
    # and a UTF-8 BOM was silently dropped.
    original = None
    used_encoding = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                original = f.read()
            used_encoding = "utf-8" if enc == "utf-8-sig" else enc
            break
        except (UnicodeDecodeError, ValueError):
            continue

    if original is None:
        return False, "Cannot decode file — unsupported encoding."

    try:
        with open(path, "rb") as f:
            had_bom = f.read(3) == b"\xef\xbb\xbf"
    except OSError:
        had_bom = False
    if had_bom and used_encoding == "utf-8":
        used_encoding = "utf-8-sig"
    crlf = "\r\n" in original
    if crlf:
        original = original.replace("\r\n", "\n")
    old_str = old_str.replace("\r\n", "\n")
    new_str = new_str.replace("\r\n", "\n")

    if not old_str.strip():
        # "".count() is len+1, which used to surface as a baffling
        # "appears N times" error. Teach instead.
        # Reached by the text protocol's ```edit``` block with an empty OLD
        # and by the native write_file tool on a file that already exists.
        # The old wording ("use a python code block") meant nothing to a
        # model on native tools: Qwen3.8-Flash-Next deleted the file so that
        # write_file would accept it (agent bench 2026-11-11).
        return False, (
            f"{os.path.basename(path)} already exists, so it was NOT written. "
            "To replace the whole file, call write_file again with "
            "overwrite set to true (text protocol: write it from a python "
            "block). To change part of it, use edit_file with the exact "
            "existing text. Do not delete the file first."
        )

    count = original.count(old_str)
    if count == 0:
        # Give the model a hint about what was found nearby
        snippet = old_str.strip()[:60]
        return False, (
            f"String not found in {os.path.basename(path)}.\n"
            f"Looking for: {snippet!r}\n"
            "Make sure the old_string matches exactly (whitespace, indentation)."
        )
    if count > 1:
        return False, (
            f"Ambiguous: '{old_str.strip()[:60]}' appears {count} times in "
            f"{os.path.basename(path)}. Add more surrounding context to make it unique."
        )

    new_content = original.replace(old_str, new_str, 1)

    # Validate Python syntax before applying (catches model errors)
    if path.endswith(".py"):
        try:
            compile(new_content, path, "exec")
        except SyntaxError as e:
            return False, (
                f"REJECTED — edit would create syntax error in {os.path.basename(path)}:\n"
                f"  Line {e.lineno}: {e.msg}\n"
                "Fix the NEW text and try again."
            )

    if crlf:
        new_content = new_content.replace("\n", "\r\n")
    with open(path, "w", encoding=used_encoding, newline="") as f:
        f.write(new_content)

    fname = os.path.basename(path)
    delta = len(new_str) - len(old_str)
    sign = "+" if delta >= 0 else ""
    return True, f"Edited {fname}: {sign}{delta} chars. Change applied successfully."


# ─── Git commit-per-edit (P3-T15) ──────────────────────────────────────────

def _find_git_root(path: str) -> str | None:
    """Walk up from path to find the repo root (the folder holding .git), or None."""
    d = os.path.abspath(path)
    for _ in range(50):
        # A directory in a normal clone; a FILE in a worktree or submodule.
        if os.path.exists(os.path.join(d, ".git")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


def _git_ignored(repo: str, abs_path: str) -> bool:
    try:
        return subprocess.run(
            ["git", "check-ignore", "-q", "--", abs_path],
            cwd=repo, capture_output=True, timeout=10,
        ).returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def ensure_workspace_git(folder: str) -> tuple[bool, str]:
    """Make an agent workspace commit-able: its own git repo with a local
    identity. Returns (ready, message).

    The API's default workspaces live under the repo's output/, which
    .gitignore excludes — so without this, every auto-commit-on-edit failed
    with git's "pathspec did not match any file(s) known to git" and the
    auto-revert safety net never had anything to revert. A folder that is
    already its own repo, or sits inside a repo that does NOT ignore it (a
    real project the user pointed the run at), is left alone. The identity
    is local to the workspace repo because this box has none configured
    globally, and a commit with no author is the same failure in a new hat.
    """
    folder = os.path.abspath(folder)
    root = _find_git_root(folder)
    if root == folder:
        return True, "workspace repo already present"
    if root and not _git_ignored(root, folder):
        return True, f"inside {root}"
    try:
        r = subprocess.run(["git", "init", "-q", folder], capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            return False, r.stderr.strip() or "git init failed"
        for key, val in (("user.name", "Artifex Agent"), ("user.email", "agent@artifex.local"),
                         ("commit.gpgsign", "false")):
            subprocess.run(["git", "config", key, val], cwd=folder, capture_output=True, timeout=10)
        return True, "initialized workspace repo"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False, str(e)


def git_commit_edit(file_path: str, summary: str) -> tuple[bool, str]:
    """Stage and commit a single file edit. Returns (success, message).

    Only commits if the file is inside a git repo and has changes.
    Commit message includes [agent] prefix for easy filtering.

    The commit is pathspec-limited to this one file. A bare `git commit`
    commits everything already in the index, so an agent edit inside a repo
    that had unrelated staged work (the API's default workspace root lives
    under the repo's output/) would sweep that work into an [agent] commit —
    and git_revert_last would then revert it too.
    """
    repo = _find_git_root(file_path)
    if not repo:
        return False, "Not inside a git repository."
    abs_path = os.path.abspath(file_path)
    if _git_ignored(repo, abs_path):
        rel = os.path.relpath(abs_path, repo)
        return False, (f"Auto-commit skipped: {rel} is excluded by .gitignore in {repo} "
                       f"(the file itself was written; nothing to roll back)")
    try:
        subprocess.run(
            ["git", "add", "--", abs_path],
            cwd=repo, capture_output=True, text=True, timeout=10,
        )
        result = subprocess.run(
            ["git", "commit", "-m", f"[agent] {summary}", "--", abs_path],
            cwd=repo, capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            # "[branch (root-commit) abc1234] msg" — the sha is the last word
            # inside the brackets, not the second word of the line.
            m = re.match(r"\[[^\]]*?([0-9a-f]{4,40})\]", result.stdout.strip())
            short_sha = m.group(1) if m else "?"
            return True, f"Committed: {short_sha}"
        return False, result.stderr.strip() or "git commit failed"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False, str(e)


def git_revert_last(file_path: str) -> tuple[bool, str]:
    """Revert the newest agent edit of `file_path`. Safety check: only
    reverts commits with [agent] prefix in the message.

    The commit is found through the FILE's history, not HEAD. A round that
    edits a.txt and b.txt and is then rolled back calls this once per file:
    after the first revert HEAD is 'Revert "[agent] ..."', and looking at
    HEAD alone refused every further file ("not an agent edit") — only the
    last edit of a round was ever undone. Agent commits that a revert has
    already undone are skipped, so a file edited twice in a round unwinds
    both edits.
    """
    repo = _find_git_root(file_path)
    if not repo:
        return False, "Not inside a git repository."
    abs_path = os.path.abspath(file_path)
    try:
        log = subprocess.run(
            ["git", "log", "-n", "50", "--format=%H%x1f%s", "--", abs_path],
            cwd=repo, capture_output=True, text=True, timeout=10,
            encoding="utf-8", errors="replace",
        )
        target = None
        undone: dict[str, int] = {}
        last_subject = ""
        for line in log.stdout.splitlines():
            sha, _, subject = line.partition("\x1f")
            last_subject = last_subject or subject
            m = re.fullmatch(r'Revert "(.*)"', subject)
            if m:
                undone[m.group(1)] = undone.get(m.group(1), 0) + 1
                continue
            if not subject.startswith("[agent]"):
                break
            if undone.get(subject, 0) > 0:
                undone[subject] -= 1
                continue
            target = sha
            break
        if target is None:
            return False, f"Last commit is not an agent edit: {last_subject!r}"
        result = subprocess.run(
            ["git", "revert", "--no-edit", target],
            cwd=repo, capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return True, "Reverted last agent commit."
        # A revert that stops on a conflict leaves the repo mid-revert.
        subprocess.run(["git", "revert", "--abort"],
                       cwd=repo, capture_output=True, timeout=10)
        return False, result.stderr.strip() or "git revert failed"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False, str(e)


# ─── Agent loop config (P3-T16 / P3-T17) ──────────────────────────────────

# 80, not 30: debugging an unfamiliar repo (find the cause in decompiled code,
# write a binary-file reader, then the fix) took a local model 58-81 rounds
# (pockie-repo bench 2026-11-28); 30 ended such runs mid-investigation. A
# single-file feature still takes 8-17. Runaway runs are still stopped by the
# wall clock, the consecutive-failure limit and the circuit breaker.
MAX_AGENT_ROUNDS = int(os.environ.get("ARTIFEX_MAX_AGENT_ROUNDS", "80"))
AGENT_KEY = os.environ.get("ARTIFEX_AGENT_KEY", "")

# Explicit autonomous-completion marker: a line that is exactly @done(...) or
# @finish(...) (message optional). Anchored to a line so prose mentioning the
# marker doesn't trip it.
_DONE_RE = re.compile(r'(?mi)^\s*@(?:done|finish)\s*(?:\((?P<msg>.*?)\))?\s*$')


def detect_done(response):
    """Return the completion summary if the response declares it is done.

    Returns the message string ("" if the marker carried none) when an @done /
    @finish line is present, or None when absent — so callers can branch on
    `detect_done(r) is not None`.
    """
    if not response:
        return None
    m = _DONE_RE.search(response)
    if not m:
        return None
    return (m.group("msg") or "").strip().strip("'\"")


def agent_auto_exec_enabled() -> bool:
    """True if auto-execution mode is unlocked (ARTIFEX_AGENT_KEY is set)."""
    return bool(AGENT_KEY)


def run_sysinfo() -> tuple[bool, str]:
    """Machine snapshot: OS, CPU, RAM, GPUs, disks. Read-only, no shell.

    Exists because "what are this machine's specs" is a common ask that
    otherwise costs several risk-budgeted shell rounds and tempts the model
    into tools the platform may not ship (wmic). Sources: platform/psutil,
    plus the Windows registry for the CPU name and per-GPU VRAM —
    HardwareInformation.qwMemorySize is the accurate figure; WMI's
    AdapterRAM is a 32-bit field that caps at 4 GB.
    """
    import platform
    lines = [f"OS: {platform.system()} {platform.release()} "
             f"build {platform.version()} ({platform.machine()})"]

    cpu = platform.processor() or "unknown"
    if IS_WINDOWS:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        import psutil
        lines.append(f"CPU: {cpu} — {psutil.cpu_count(logical=False)} cores / "
                     f"{psutil.cpu_count()} threads")
        vm = psutil.virtual_memory()
        lines.append(f"RAM: {vm.total / 2**30:.1f} GB total, "
                     f"{vm.available / 2**30:.1f} GB available")
    except ImportError:
        lines.append(f"CPU: {cpu}")

    if IS_WINDOWS:
        try:
            import winreg
            base = (r"SYSTEM\CurrentControlSet\Control\Class"
                    r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as cls:
                for i in range(32):
                    try:
                        sub = winreg.EnumKey(cls, i)
                    except OSError:
                        break
                    if not sub.isdigit():
                        continue
                    try:
                        with winreg.OpenKey(cls, sub) as k:
                            name = winreg.QueryValueEx(k, "DriverDesc")[0]
                            try:
                                raw = winreg.QueryValueEx(
                                    k, "HardwareInformation.qwMemorySize")[0]
                                vram = int.from_bytes(raw, "little") \
                                    if isinstance(raw, bytes) else int(raw)
                                lines.append(f"GPU: {name} — "
                                             f"{vram / 2**30:.0f} GB VRAM")
                            except OSError:
                                lines.append(f"GPU: {name}")
                    except OSError:
                        continue
        except OSError:
            pass

    try:
        import psutil
        for part in psutil.disk_partitions(all=False):
            try:
                u = psutil.disk_usage(part.mountpoint)
            except OSError:
                continue
            lines.append(f"Disk {part.mountpoint}: {u.free / 2**30:.1f} GB free "
                         f"of {u.total / 2**30:.1f} GB")
    except ImportError:
        pass

    return True, "\n".join(lines)


def _rebase_one(path, cwd):
    """Join a RELATIVE path onto cwd; leave absolute paths and URLs alone."""
    path = path.strip()
    if not path:
        return path
    if path.startswith(("http://", "https://", "ftp://")):
        return path
    if os.path.isabs(path):
        return path
    # A bare drive-relative path ("C:foo") is absolute enough for our
    # purposes and joining it would produce nonsense.
    if len(path) >= 2 and path[1] == ":":
        return path
    return os.path.normpath(os.path.join(cwd, path))


def rebase_action_paths(action_type, content, cwd):
    """Rewrite the path field(s) of an action's content to sit under `cwd`.

    Mirrors the content formats that core.sandbox.fs_sandbox's
    extract_paths_from_content() knows how to read — keep the two in step.
    Shell and python are NOT rebased: their content is a program, not a
    path, and the child process gets `cwd` directly.
    """
    if not cwd or not content:
        return content

    if action_type == "read_file":
        # "path" or "path|chunk" — chunk suffix is optional, path may
        # itself contain no "|", so split off only a trailing numeric part.
        head, sep, tail = content.rpartition("|")
        if sep and tail.strip().isdigit():
            return f"{_rebase_one(head, cwd)}|{tail.strip()}"
        return _rebase_one(content, cwd)

    if action_type == "read_function":
        path, sep, rest = content.partition("|")
        return f"{_rebase_one(path, cwd)}{sep}{rest}"

    if action_type == "edit_file":
        path, sep, rest = content.partition("\x00")
        return f"{_rebase_one(path, cwd)}{sep}{rest}"

    if action_type in ("glob", "grep"):
        # "pattern|dir[|flags]" — field 0 is the PATTERN, field 1 the root.
        # Both tools fall back to os.getcwd() when field 1 is absent, so an
        # omitted root has to be FILLED IN, not just left alone — otherwise
        # the commonest form, @glob("*.py"), silently searches the API's
        # process directory instead of the caller's workspace.
        # grep's pattern is a regex that may itself contain "|", so its
        # fields are counted from the right (see run_grep).
        parts = (content.rsplit("|", 2) if action_type == "grep"
                 else content.split("|"))
        if len(parts) > 1 and parts[1].strip():
            parts[1] = _rebase_one(parts[1], cwd)
        elif len(parts) > 1:
            parts[1] = cwd
        else:
            parts.append(cwd)
        return "|".join(parts)

    # download's second field is a FILENAME, not a path — run_download()
    # basename()s it to strip traversal, so an absolute path would be
    # reduced back to its leaf. Left alone deliberately.

    if action_type == "trace_imports":
        # Whole content is a filepath.
        return _rebase_one(content, cwd)

    if action_type == "view_image":
        # "path|question" — only field 0 is a path.
        path, sep, rest = content.partition("|")
        return f"{_rebase_one(path, cwd)}{sep}{rest}"

    if action_type == "describe_images":
        # "folder|catalog|prompt" — folder and catalog are paths; an empty
        # catalog means "inside the folder" and must stay empty.
        parts = content.split("|", 2)
        parts[0] = _rebase_one(parts[0], cwd)
        if len(parts) > 1 and parts[1].strip():
            parts[1] = _rebase_one(parts[1], cwd)
        return "|".join(parts)

    # find_symbol   — "name" or "name|kind"; field 1 is a KIND
    #                 (function/class/method), NOT a path.
    # find_references — a bare symbol name.
    # architecture  — content ignored entirely; the index picks its own root.
    # sysinfo/search/web_read — no paths.
    # Rebasing any of these would corrupt the argument.
    return content


def run_agent_action(action, confirm_cb=None, policy_check=True, cwd=None):
    """
    Dispatch an AgentAction to the appropriate executor.
    Returns (success, output) tuple.

    Policy enforcement happens HERE, not only at call sites. The sandbox
    policy engine used to be consulted solely by callers that opted in
    (the AgentRunner loop did; the voice pipeline and the Qt action
    worker did not), which left those surfaces running model-authored
    actions with no injection screening, blocklist, or egress checks.
    Centralizing the gate means every current and future caller is
    screened by default.

    Args:
        action: AgentAction to execute.
        confirm_cb: callable(action, decision) -> bool for actions the
            policy marks requires_confirmation. A surface where the human
            already approved the action (e.g. the Qt click-to-run panel)
            passes a callback returning True. When None, confirmation-
            required actions are refused rather than silently executed.
        policy_check: set False ONLY by callers that already ran
            check_policy and obtained approval for this exact action
            (the AgentRunner loop) — re-checking would double-count the
            audit-log and circuit-breaker hooks.
        cwd: working directory for shell/python children, and the base that
            relative paths in file tools resolve against. None = this
            process's cwd, which is what the agent loop relies on (it
            chdirs into the run's workspace for the run's duration).
            Surfaces with no cwd of their own — chat — pass one, because
            the alternative is building in the repo root.
    """
    if policy_check:
        from core.sandbox import check_policy
        decision = check_policy(action.type, action.content)
        if not decision.allowed:
            return False, (
                f"[BLOCKED by sandbox policy — {decision.risk_level.name}] "
                f"{decision.reason}"
            )
        if decision.requires_confirmation:
            if confirm_cb is None:
                return False, (
                    f"[NOT RUN — requires confirmation ({decision.risk_level.name})] "
                    f"This surface has no confirmation flow; action refused: "
                    f"{action.display if hasattr(action, 'display') else action.type}"
                )
            if not confirm_cb(action, decision):
                return False, "[NOT RUN — confirmation declined]"

    if action.type in ("edit_file", "shell", "python"):
        # These change files. The symbol index behind @find_symbol /
        # @find_references / @architecture was built once per process and
        # never refreshed, so it kept reporting pre-edit line numbers and
        # missed new files. Dropped here; the next lookup rebuilds it.
        _ct = sys.modules.get("tools.codebase_tools")
        if _ct is not None:
            try:
                _ct.invalidate_index(".")
                if cwd:
                    _ct.invalidate_index(cwd)
            except Exception:
                pass

    content = action.content
    if cwd:
        # The file tools resolve relative paths against the PROCESS cwd. The
        # agent loop makes that right by chdir'ing into the run's workspace;
        # chat cannot, because chdir is process-global and a chat turn can
        # overlap an agent run that owns it. Rebasing the path out of the
        # action content gets the same result without touching global state.
        content = rebase_action_paths(action.type, content, cwd)

    if action.type == "sysinfo":
        return run_sysinfo()
    elif action.type == "shell":
        return run_shell_command(content, cwd=cwd or os.getcwd())
    elif action.type == "python":
        return run_python_snippet(content, cwd=cwd)
    elif action.type == "search":
        # No steering note on the result (user's call 2026-12-04: notes push the model off its own path;
        # bad queries are rewritten inside run_web_search instead, like Qwen's hosted search).
        return run_web_search(content)
    elif action.type == "read_file":
        return run_read_file(content)
    elif action.type == "web_read":
        return run_web_read(content)
    elif action.type == "download":
        return run_download(content)
    elif action.type == "glob":
        return run_glob(content)
    elif action.type == "grep":
        return run_grep(content)
    elif action.type == "edit_file":
        return run_edit_file(content)
    elif action.type == "read_function":
        return run_read_function(content)
    elif action.type == "view_image":
        from tools.image_tools import run_view_image
        return run_view_image(content)
    elif action.type == "describe_images":
        from tools.image_tools import run_describe_images
        return run_describe_images(content)
    elif action.type in ("find_symbol", "find_references", "trace_imports", "architecture"):
        from tools.codebase_tools import (
            run_find_symbol, run_find_references, run_trace_imports, run_architecture,
        )
        dispatch = {
            "find_symbol": run_find_symbol,
            "find_references": run_find_references,
            "trace_imports": run_trace_imports,
            "architecture": run_architecture,
        }
        return dispatch[action.type](content)
    else:
        return False, f"Unknown action type: {action.type}"


def get_assistant_tools_prompt():
    """
    Build environment description for the ASSISTANT agent prompt.
    Reuses sense_system() from core/hardware.py.
    """
    sys_info = sense_system()
    lines = []

    lines.append(f"OS: {sys_info.get('os_display', sys_info['os'])} ({sys_info['arch']})")

    # Report the ACTUAL execution shell, not just what's installed
    if IS_WINDOWS:
        if shutil.which("pwsh"):
            lines.append("Command shell: PowerShell Core (pwsh) — all commands run via PowerShell")
        elif shutil.which("powershell"):
            lines.append("Command shell: PowerShell — all commands run via PowerShell")
        else:
            lines.append("Command shell: cmd.exe")
    else:
        lines.append(f"Command shell: {sys_info.get('shell', '/bin/sh')}")

    if sys_info.get("has_wsl"):
        lines.append("WSL: Available")
    if sys_info.get("has_bash") and IS_WINDOWS:
        lines.append("Bash: Available (Git Bash)")

    # Runtimes
    if sys_info.get("runtimes"):
        rt = ", ".join(sorted(sys_info["runtimes"].keys()))
        lines.append(f"Runtimes: {rt}")

    # Useful utilities
    if sys_info.get("utilities"):
        utils = ", ".join(sorted(sys_info["utilities"].keys()))
        lines.append(f"Utilities: {utils}")

    return "\n".join(lines)
