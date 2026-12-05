"""core/agent_assist.py - the harness doing what the 2026-12-02 Flash-Next run
did not: re-run after an edit, compare outputs, look at the repo's own code,
notice a stall, keep untested edits visible across compaction."""
import os
import subprocess

import pytest

from core.agent_assist import RunAssist
from core.agent_loop import AgentRunner, AutonomyLevel, Decision, RunConfig
from core.sandbox import clear_policy_hooks
from tools.agent_tools import AgentAction


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_policy_hooks()
    yield
    clear_policy_hooks()


def _git(d, *args):
    subprocess.run(["git", *args], cwd=d, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "lib.py").write_text("VALUE = 1\n")
    (tmp_path / "scratch" / "run.py").write_text(
        "import sys\nsys.path.insert(0, 'scratch')\nimport lib\nprint(lib.VALUE)\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def shell(cmd):
    return AgentAction("shell", cmd, cmd)


def edit(path):
    return AgentAction("edit_file", f"{path}\x00a\x00b", f"edit: {path}")


def write(path):
    return AgentAction("edit_file", f"{path}\x00\x00x", f"write: {path}")


def _ran(a, act, out, rnd):
    a.before_action(act)
    return a.after_action(act, True, out, rnd)


# -- diffs of repeated runs ---------------------------------------------------

def test_rerun_by_the_model_is_diffed(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    assert _ran(a, cmd, "code=69 FileAttributes\ncode=77", 3) == ""
    same = _ran(a, cmd, "code=69 FileAttributes\ncode=77", 4)
    assert "identical to the run in round 3" in same
    note = _ran(a, cmd, "code=20 junk\ncode=77", 6)
    assert "changed since round 4" in note
    assert "-code=69 FileAttributes" in note and "+code=20 junk" in note


def test_third_distinct_output_lists_the_earlier_ones(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    _ran(a, cmd, "r23 right answer", 23)
    _ran(a, cmd, "r30 wrong", 30)
    note = _ran(a, cmd, "r45 also wrong", 45)
    assert "3 different outputs" in note
    assert "round 23:" in note and "r23 right answer" in note


# -- re-run after an edit -----------------------------------------------------

def test_edit_of_an_imported_module_reruns_the_command(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    _ran(a, cmd, "1", 2)
    _ran(a, edit("scratch/lib.py"), "", 3)
    assert a._abs("scratch/lib.py") in a.dirty
    ran = []
    notes = a.after_round(3, ["scratch/lib.py"], run=lambda act: (ran.append(act), (True, "2"))[1])
    assert ran == [cmd]
    assert any("AUTO-RERUN" in n and "-1" in n and "+2" in n for n in notes)
    assert not a.dirty                      # the re-run tested the edit


def test_no_rerun_when_the_model_already_ran_it(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    _ran(a, cmd, "1", 2)
    _ran(a, edit("scratch/lib.py"), "", 3)
    _ran(a, cmd, "2", 3)
    ran = []
    a.after_round(3, ["scratch/lib.py"], run=lambda act: (ran.append(act), (True, ""))[1])
    assert ran == []


def test_command_that_wrote_files_is_never_rerun(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    a.before_action(cmd)
    (repo / "made_by_the_script.bin").write_bytes(b"x")    # its run changed the tree
    a.after_action(cmd, True, "1", 2)
    _ran(a, edit("scratch/lib.py"), "", 3)
    ran = []
    a.after_round(3, ["scratch/lib.py"], run=lambda act: (ran.append(act), (True, ""))[1])
    assert ran == []


@pytest.mark.parametrize("cmd", ["python scratch/run.py > out.txt",
                                 "python scratch/run.py --apply",
                                 "python scratch/run.py; Remove-Item x"])
def test_command_with_a_write_in_it_is_never_rerun(repo, cmd):
    a = RunAssist(str(repo))
    _ran(a, shell(cmd), "1", 2)
    _ran(a, edit("scratch/lib.py"), "", 3)
    ran = []
    a.after_round(3, ["scratch/lib.py"], run=lambda act: (ran.append(act), (True, ""))[1])
    assert ran == []


def test_shift_operator_is_not_a_redirect(repo):
    a = RunAssist(str(repo))
    cmd = shell('python -c "import sys; sys.path.insert(0, \'scratch\'); import lib; print(lib.VALUE >> 3)"')
    _ran(a, cmd, "0", 2)
    _ran(a, edit("scratch/lib.py"), "", 3)
    ran = []
    a.after_round(3, ["scratch/lib.py"], run=lambda act: (ran.append(act), (True, "1"))[1])
    assert ran == [cmd]


# -- existing code in the repo ------------------------------------------------

def test_new_script_is_pointed_at_repo_code_with_the_same_names(repo):
    tools = repo / "tools"
    tools.mkdir()
    (tools / "export_frames.py").write_text(
        '"""Exports frames."""\nimport struct, zlib\n\n\ndef swf_tags(b):\n'
        '    if b[:3] == b"CWS":\n        b = b[:8] + zlib.decompress(b[8:])\n'
        '    nbits = b[8] >> 3\n    p = 8 + (5 + 4 * nbits + 7) // 8 + 4\n'
        '    h = struct.unpack_from("<H", b, p)[0]\n    code, ln = h >> 6, h & 63\n')
    for i in range(4):   # unrelated files so the names are rare
        (tools / f"other{i}.py").write_text(f"def helper{i}(path):\n    return open(path).read()\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "tools")
    a = RunAssist(str(repo))
    (repo / "scratch" / "swflib.py").write_text(
        "import struct, zlib\n\ndef read_swf(data):\n    if data[:3] == b'CWS':\n"
        "        body = zlib.decompress(data[8:])\n    nbits = body[0] >> 3\n"
        "    h = struct.unpack_from('<H', body, 13)[0]\n    return swf_tags\n")
    a.before_action(write("scratch/swflib.py"))       # does not exist yet -> created
    os.utime(repo / "scratch" / "swflib.py")
    a._edit_is_new = True
    a.after_action(write("scratch/swflib.py"), True, "", 11)
    notes = a.after_round(11, ["scratch/swflib.py"])
    note = next(n for n in notes if "EXISTING CODE" in n)
    assert "tools/export_frames.py lines" in note
    assert "code, ln = h >> 6, h & 63" in note          # the lines themselves
    assert "other0" not in note
    assert a.after_round(12, []) == []                 # once per file


# -- stalls -------------------------------------------------------------------

def test_sixth_edit_of_one_file_asks_for_verified_vs_assumed(repo):
    a = RunAssist(str(repo))
    out = []
    for r in range(1, 8):
        _ran(a, edit("scratch/lib.py"), "", r)
        out += a.after_round(r, ["scratch/lib.py"])
    stall = [n for n in out if "STALL CHECK" in n]
    assert len(stall) == 1 and "6 times" in stall[0]


def test_stall_note_is_facts_only_with_the_earlier_outputs(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    out = []
    for r in range(1, 7):
        _ran(a, edit("scratch/lib.py"), "", r)
        _ran(a, cmd, f"value {r}", r)
        out += a.after_round(r, ["scratch/lib.py"])
    stall = next(n for n in out if "STALL CHECK" in n)
    assert "round 3:" in stall and "value 3" in stall
    for word in ("Before", "write two", "VERIFIED", "state ", "must"):
        assert word not in stall


def test_third_copy_of_a_script_is_a_stall(repo):
    a = RunAssist(str(repo))
    out = []
    for r, name in enumerate(["find_start.py", "find_start2.py", "find_start3.py"], 1):
        (repo / "scratch" / name).write_text("x = 1\n")
        a.created[a._abs("scratch/" + name)] = r
        out += a.after_round(r, ["scratch/" + name])
    assert sum("3 versions of the same script" in n for n in out) == 1


# -- checkpoint and compaction ------------------------------------------------

def _progress(a, r, used, **kw):
    return [n for n in a.after_round(r, [], minutes_used=used, **kw) if "PROGRESS" in n]


def test_progress_line_every_round_with_rounds_left(repo):
    a = RunAssist(str(repo))
    kw = dict(max_rounds=60, minutes_total=180)
    assert _progress(a, 1, 1, **kw) == [
        "[PROGRESS] Round 1 of 60 is done; your next reply is round 2 (59 rounds left including it)."]
    # time far behind the rounds: no "11 of 180 minutes", it read as plenty left
    assert _progress(a, 45, 11, **kw) == [
        "[PROGRESS] Round 45 of 60 is done; your next reply is round 46 (15 rounds left including it)."]
    assert _progress(a, 59, 14, **kw) == [
        "[PROGRESS] Round 59 of 60 is done; your next reply is round 60, the last round."]
    assert _progress(a, 60, 15, **kw) == [
        "[PROGRESS] Round 60 of 60 is done; that was the last round."]
    assert a.after_round(30, [], progress=False, **kw) == []


def test_progress_shows_minutes_when_time_is_the_tighter_limit(repo):
    a = RunAssist(str(repo))
    assert _progress(a, 21, 61, max_rounds=80, minutes_total=120) == [
        "[PROGRESS] Round 21 of 80 is done; your next reply is round 22 (59 rounds left"
        " including it) · 61 of 120 minutes used."]
    assert _progress(a, 5, 30, max_rounds=0, minutes_total=60) == [
        "[PROGRESS] 30 of 60 minutes used."]
    assert _progress(a, 5, 30, max_rounds=0, minutes_total=0) == []


def test_harness_rerun_with_mostly_new_output_shows_the_new_output(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    _ran(a, cmd, "\n".join(f"junk {i}" for i in range(40)), 18)
    _ran(a, edit("scratch/lib.py"), "", 20)
    new = "\n".join(f"tag {i}" for i in range(40))
    notes = a.after_round(20, ["scratch/lib.py"], run=lambda act: (True, new))
    note = next(n for n in notes if "AUTO-RERUN" in n)
    assert "New output:" in note and "tag 0" in note and "junk 0" not in note


def test_own_rerun_with_mostly_new_output_is_one_line(repo):
    a = RunAssist(str(repo))
    cmd = shell("python scratch/run.py")
    _ran(a, cmd, "\n".join(f"junk {i}" for i in range(40)), 3)
    note = _ran(a, cmd, "\n".join(f"tag {i}" for i in range(40)), 4)
    assert note == "[AUTO-DIFF] Output differs from round 3 in most lines."


def test_old_untested_edit_drops_out(repo):
    a = RunAssist(str(repo))
    _ran(a, edit("scratch/lib.py"), "", 10)
    assert "scratch/lib.py" in a.synopsis_note()
    _ran(a, shell("dir"), "x", 25)
    assert a.synopsis_note() == "" and "lib.py" not in a.pinned_state()


def test_untested_edits_and_latest_outputs_survive_compaction(repo):
    a = RunAssist(str(repo))
    _ran(a, shell("python scratch/run.py"), "tag code=69 FileAttributes", 30)
    _ran(a, edit("scratch/lib.py"), "", 36)
    assert "scratch/lib.py (round 36)" in a.synopsis_note()
    pinned = a.pinned_state()
    assert pinned.startswith(RunAssist.PINNED_HEADER)
    assert "NOT run since: scratch/lib.py (round 36)" in pinned
    assert "tag code=69 FileAttributes" in pinned


# -- the loop -----------------------------------------------------------------

def test_loop_reruns_after_an_edit_and_reports_the_change(repo, monkeypatch):
    monkeypatch.chdir(repo)

    def fake(a, **kw):
        if a.type == "edit_file":
            path, old, new = a.content.split("\x00")
            p = repo / path
            p.write_text(p.read_text().replace(old, new))
            return True, "edited"
        return True, "VALUE is " + (repo / "scratch" / "lib.py").read_text().strip()

    monkeypatch.setattr("core.agent_loop.run_agent_action", fake)
    monkeypatch.setattr("core.agent_loop.git_commit_edit",
                        lambda path, summary: (_git(repo, "commit", "-qam", "e"), (True, "c"))[1])
    replies = ["```bash\npython scratch/run.py\n```",
               "```edit\nFILE: scratch/lib.py\nOLD:\nVALUE = 1\nNEW:\nVALUE = 2\n```",
               '@done("ok")']

    class Eng:
        def get_context_size(self):
            return 32768

        def generate_streaming(self, messages, max_tokens=0, temperature=0.0, on_token=None):
            return replies.pop(0) if replies else '@done("x")'

    cfg = RunConfig.default(AutonomyLevel.FULL_AUTO)
    cfg.auto_verify = False
    cfg.repo_map = False
    events = []
    r = AgentRunner(Eng(), build_system_prompt=lambda: "sys", emit=events.append,
                    request_approval=lambda a, d, why: Decision.APPROVE, config=cfg)
    hist = [{"role": "system", "content": "sys"}]
    res = r.run("goal", hist)
    assert res.status == "done"
    assert "auto_rerun" in [e.kind for e in events]
    fb = [m["content"] for m in hist if m["role"] == "user" and "AUTO-RERUN" in m["content"]]
    assert fb and "-VALUE is VALUE = 1" in fb[0] and "+VALUE is VALUE = 2" in fb[0]


def test_assist_off(monkeypatch):
    cfg = RunConfig.default(AutonomyLevel.FULL_AUTO)
    cfg.assist = False
    r = AgentRunner(type("E", (), {"get_context_size": lambda s: 8192,
                                   "generate_streaming": lambda s, m, **k: '@done("x")'})(),
                    build_system_prompt=lambda: "sys", config=cfg)
    r.run("goal", [{"role": "system", "content": "sys"}])
    assert r._assist is None
