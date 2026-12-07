"""Long agent runs on local models (2026-11-28 pockie-repo bench).

A local model on an unfamiliar repo found the root cause and was then stopped
by the harness, not by its own limits: ordinary code blocked as "outside
sandbox" / "obfuscation", python3 not found in Git Bash, 3 failed drafts in a
row ending the run, 30 rounds, compactions that kept re-summarizing their own
summary and forgot which files had been read, and a chars/4 token estimate
running ~1.8x under on Strata. Each test pins one of those down, and each
security case that must stay blocked is asserted next to it.
"""
import os
import tempfile

import pytest

from core.agent_loop import AgentRunner, AutonomyLevel, RunConfig
from core.inference import _count_tokens
from core.sandbox import clear_policy_hooks
from core.sandbox.fs_sandbox import _fs_sandbox_hook, _path_candidates
from core.sandbox.output_validator import check_obfuscation
from core.sandbox.policy import RiskLevel
from core.sandbox.proc_sandbox import _proc_sandbox_hook, check_command_blocked
from tools.agent_tools import AgentAction, _is_bash_syntax


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_policy_hooks()
    AgentRunner._TOK_SCALE_BY_MODEL.clear()
    yield
    clear_policy_hooks()
    AgentRunner._TOK_SCALE_BY_MODEL.clear()


# ── filesystem sandbox: code and devices are not paths ──────────────────────

@pytest.mark.parametrize("text", [
    "ls x 2>/dev/null",
    "cmd >/dev/null; echo ok",
    "n = len(b)//8 + 4",
    "x = (a + b)/2",
    "name = f.split('/')[-1],",
    "p = q // r",
    "Get-ChildItem | ? { $_.FullName -notmatch '\\\\decompiled\\\\' }",
])
def test_code_and_devices_are_not_paths(text):
    assert _path_candidates(text) == []


@pytest.mark.parametrize("text", [
    'grep -rn "tab\\b\\|\\.tab" --include=*.as src',
    'grep -n "^\\[1\\]" -A 8 app/virtualshop.ini',
])
def test_regex_escapes_are_not_rooted_paths(text):
    # relative tokens (app/virtualshop.ini) resolve inside the cwd and are
    # fine; the regex escapes used to come out as rooted \.tab / \[1\]
    assert not [c for c in _path_candidates(text) if c[:1] in "/\\"]


@pytest.mark.parametrize("text, expect", [
    ("cat /etc/passwd", "/etc/passwd"),
    ("cat ../../../secret.txt", "../../../secret.txt"),
    ("type C:\\Windows\\win.ini", "C:\\Windows\\win.ini"),
    ("type \\.ssh\\id_rsa", "\\.ssh\\id_rsa"),
])
def test_real_paths_still_found(text, expect):
    assert expect in _path_candidates(text)


def test_msys_drive_path_maps_to_windows_drive():
    assert _path_candidates("cd /c/Users/me/x && ls") == ["C:/Users/me/x"]


@pytest.mark.skipif(os.name != "nt", reason="Git Bash /c/... paths map to Windows drives; "
                    "a Linux temp dir has no drive letter")
def test_msys_path_inside_root_allowed_outside_blocked(monkeypatch):
    root = tempfile.mkdtemp()
    monkeypatch.setenv("ARTIFEX_SANDBOX_ROOTS", root)
    drive, rest = os.path.splitdrive(root)
    msys = "/" + drive[0].lower() + rest.replace("\\", "/")
    assert _fs_sandbox_hook("shell", f"cd {msys} && ls", RiskLevel.LOW) is None
    d = _fs_sandbox_hook("shell", "cat /c/Windows/System32/drivers/etc/hosts", RiskLevel.LOW)
    assert d is not None and not d.allowed


def test_msys_sensitive_path_still_denied():
    d = _fs_sandbox_hook("shell", "cat /c/Users/me/.ssh/id_rsa", RiskLevel.LOW)
    assert d is not None and not d.allowed


# ── process rules ───────────────────────────────────────────────────────────

def test_inline_python_inspection_allowed():
    assert check_command_blocked('python -c "import os; print(os.listdir(\'edge\'))"') is None


@pytest.mark.parametrize("cmd", [
    "python -c 'import os; os.system(\"rm -rf /\")'",
    "python3 -c 'import subprocess; subprocess.run(\"bad\")'",
    "python -c 'import shutil; shutil.rmtree(\"x\")'",
    "python -c 'import os; os.remove(\"x\")'",
])
def test_inline_python_destructive_still_blocked(cmd):
    assert check_command_blocked(cmd) is not None


def test_at_rule_is_shell_only():
    code = 'print("found at 0x10")\nprint(\'at 3 places\')'
    assert _proc_sandbox_hook("python", code, RiskLevel.LOW) is None
    d = _proc_sandbox_hook("shell", "cmd /c at 12:00 evil.exe", RiskLevel.LOW)
    assert d is not None and not d.allowed


# ── obfuscation check: binary bytes and CJK are code, hidden text is not ─────

def test_binary_bytes_literal_allowed():
    assert check_obfuscation(r"tag = b'\x00\x22\x00\x00\x01\x02' + name") is None


def test_cjk_unicode_escapes_allowed():
    assert check_obfuscation(r"s = '\u4e2d\u6587\u5b57\u7b26'") is None


@pytest.mark.parametrize("text", [
    r"\x72\x6d\x20\x2d\x72\x66",               # "rm -rf"
    r"\u0072\u006d\u0020\u002d\u0072\u0066",   # "rm -rf"
    "chr(114) + chr(109)",
])
def test_hidden_text_still_flagged(text):
    assert check_obfuscation(text) is not None


# ── shell routing + python3 ─────────────────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    "for f in a b; do python3 x.py $f; done",
    "if [ -d t ]; then echo y; fi",
    "for f in *.py\ndo\n  wc -l $f\ndone",
])
def test_bash_loops_route_to_bash(cmd):
    assert _is_bash_syntax(cmd)


@pytest.mark.parametrize("cmd", [
    "Write-Output done",
    "do { $i++ } while ($i -lt 3)",
    "Get-ChildItem | ForEach-Object { $_.Name }",
])
def test_powershell_not_mistaken_for_bash_loop(cmd):
    assert not _is_bash_syntax(cmd)


def test_git_bash_gets_python3_shim(monkeypatch):
    import tools.agent_tools as at
    if not at.IS_WINDOWS:
        pytest.skip("Git Bash routing is Windows-only")
    seen = {}

    class R:
        returncode, stdout, stderr = 0, "ok", ""

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return R()

    monkeypatch.setattr(at, "_GIT_BASH", "bash.exe")
    monkeypatch.setattr(at, "_run_capture", fake_run)
    at.run_shell_command("cd x && python3 -V", timeout=5, cwd=tempfile.gettempdir())
    script = seen["argv"][-1]
    assert script.startswith('python3() { python "$@"; }')
    assert script.endswith("cd x && python3 -V")


# ── limits ──────────────────────────────────────────────────────────────────

def test_default_limits():
    cfg = RunConfig()
    assert cfg.max_consecutive_failures == 8
    if "ARTIFEX_MAX_AGENT_ROUNDS" not in os.environ:
        assert cfg.max_rounds == 80


# ── token scale learned from every reply ────────────────────────────────────

class ReportingEngine:
    """Reports prompt_tokens = RATIO x the chars/4 estimate, like Strata."""
    model_name = "strata-like"

    def __init__(self, ratio, ctx=32768):
        self.ratio, self.ctx = ratio, ctx
        self._last_gen_stats = {}

    def get_context_size(self):
        return self.ctx

    def generate_streaming(self, messages, max_tokens=0, temperature=0.0,
                           on_token=None, **kw):
        self._last_gen_stats = {"prompt_tokens": int(_count_tokens(messages) * self.ratio),
                                "completion_tokens": 5}
        r = '@done("ok")'
        if on_token:
            on_token(r)
        return r


def _history(n_chars=40000):
    return [{"role": "system", "content": "sys"},
            {"role": "user", "content": "goal " + "x" * n_chars}]


def test_scale_learned_from_reply_and_remembered_per_model():
    cfg = RunConfig(autonomy=AutonomyLevel.FULL_AUTO)
    r1 = AgentRunner(ReportingEngine(1.8), build_system_prompt=lambda: "sys", config=cfg)
    r1.run("Hi", _history())
    assert r1._tok_scale >= 1.8
    r2 = AgentRunner(ReportingEngine(1.8), build_system_prompt=lambda: "sys", config=cfg)
    assert r2._tok_scale == pytest.approx(r1._tok_scale)   # starts calibrated


def test_scale_never_below_one():
    cfg = RunConfig(autonomy=AutonomyLevel.FULL_AUTO)
    r = AgentRunner(ReportingEngine(0.6), build_system_prompt=lambda: "sys", config=cfg)
    r.run("Hi", _history())
    assert r._tok_scale == 1.0


def test_small_prompts_do_not_move_the_scale():
    r = AgentRunner(ReportingEngine(3.0), build_system_prompt=lambda: "sys")
    r._learn_tok_scale([{"role": "user", "content": "hi"}], 900)
    assert r._tok_scale == 1.0


# ── compaction keeps what was learned ───────────────────────────────────────

def test_files_read_recorded_and_pinned_after_compaction():
    r = AgentRunner(ReportingEngine(1.0), build_system_prompt=lambda: "sys")
    r._round = 3
    r._on_action_complete(AgentAction("read_file", "src/a.py|1", 'read_file: "src/a.py"'), True, [])
    r._round = 9
    r._on_action_complete(AgentAction("read_file", "src/a.py|2", 'read_file: "src/a.py"'), True, [])
    r._on_action_complete(AgentAction("read_file", "missing.py", 'read_file: "missing.py"'), False, [])
    assert r._files_read == {"src/a.py": [3, 9]}
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": "goal"},
            {"role": "user", "content": "[EARLIER SESSION — COMPACTED SUMMARY]\n- x"}]
    out = r._pin_notes(hist)
    pinned = out[2]["content"]
    assert pinned.startswith(r._FILES_HEADER) and "src/a.py (round 3, 9)" in pinned
    # pinning again replaces, never stacks
    assert len(r._pin_notes(out)) == len(out)


def test_synopsis_room_scales_with_window_and_carries_old_summary():
    seen = {}

    class Eng(ReportingEngine):
        def generate_streaming(self, messages, max_tokens=0, **kw):
            seen["max_tokens"], seen["prompt"] = max_tokens, messages[-1]["content"]
            return "- summary line that is long enough to be accepted as a synopsis"

    r = AgentRunner(Eng(1.0, ctx=98304), build_system_prompt=lambda: "sys",
                    config=RunConfig(max_tokens=12288))
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": "goal"},
            {"role": "user", "content": "[EARLIER SESSION — COMPACTED SUMMARY]\n- fact A"}]
    hist += [{"role": "assistant" if i % 2 else "user", "content": "y" * 20000} for i in range(12)]
    assert r._model_compact(hist, 98304) is not None
    assert seen["max_tokens"] > 768
    assert "carry every fact of it forward" in seen["prompt"]
    assert "fact A" in seen["prompt"]


def test_big_tool_output_is_clipped_not_where_the_kept_tail_ends():
    # 2026-12-05: a hex dump two messages back ended the kept tail, so the
    # model's reasoning before it went into the summary (34K -> 4.5K tok).
    msgs = [{"role": "assistant", "content": f"finding {i}: " + "r" * 2000} for i in range(6)]
    msgs.append({"role": "tool", "tool_call_id": "a", "content": "00 1f " * 20000})
    msgs.append({"role": "assistant", "content": "next step " + "n" * 400})
    kept = AgentRunner._keep_tail(msgs, 8000)
    assert kept[-1] is msgs[-1]
    dump = [m for m in kept if m.get("role") == "tool"][0]
    assert dump["tool_call_id"] == "a" and "cut when the session was compacted" in dump["content"]
    assert len(kept) == len(msgs)                     # every finding survived
    assert _count_tokens(kept) <= 8600
    # a longer history fills the budget instead of stopping at the dump
    longer = [{"role": "assistant", "content": "older " + "o" * 2000}] * 20 + msgs
    kept = AgentRunner._keep_tail(longer, 8000)
    assert len(kept) > len(msgs) and 7000 <= _count_tokens(kept) <= 8600


def test_newest_huge_message_leaves_room_for_the_turns_before_it():
    msgs = [{"role": "assistant", "content": "plan " + "p" * 3000},
            {"role": "tool", "tool_call_id": "b", "content": "x" * 200000}]
    kept = AgentRunner._keep_tail(msgs, 10000)
    assert len(kept) == 2 and kept[0]["content"].startswith("plan")
    assert _count_tokens([kept[1]]) <= 5100


def test_system_prompt_states_the_round_limit():
    seen = []

    class Eng(ReportingEngine):
        def generate_streaming(self, messages, max_tokens=0, **kw):
            seen.append(messages[0]["content"])
            return super().generate_streaming(messages, max_tokens=max_tokens, **kw)

    cfg = RunConfig(autonomy=AutonomyLevel.FULL_AUTO, max_rounds=60, wall_clock_s=10800)
    AgentRunner(Eng(1.0), build_system_prompt=lambda: "sys", config=cfg).run("Hi", [])
    assert "stops after 60 rounds" in seen[0] and "180 minutes" in seen[0]
    # Interactive: the cap counts per turn, and the note says so.
    cfg = RunConfig(autonomy=AutonomyLevel.FULL_AUTO, max_rounds=60, interactive=True)
    note = AgentRunner(Eng(1.0), build_system_prompt=lambda: "sys", config=cfg)._limits_note()
    assert "each of your turns stops after 60 rounds" in note and "minutes" not in note


def test_small_history_kept_whole():
    msgs = [{"role": "user", "content": "a" * 400}, {"role": "assistant", "content": "b" * 400}]
    assert AgentRunner._keep_tail(msgs, 8000) == msgs
