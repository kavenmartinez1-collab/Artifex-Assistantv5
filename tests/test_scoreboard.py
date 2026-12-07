"""core/file_integrity.py + core/scoreboard.py."""
import json
import os
import struct
import zlib

import pytest

from core import file_integrity as fi
from core.scoreboard import Scoreboard, _counts

pytestmark = pytest.mark.skipif(not __import__("shutil").which("git"), reason="needs git")


def _tag(code, payload=b""):
    if len(payload) < 0x3F:
        return struct.pack("<H", (code << 6) | len(payload)) + payload
    return struct.pack("<HI", (code << 6) | 0x3F, len(payload)) + payload


def _body(tags):
    # RECT with nbits=0 (1 byte), frame rate 8.8, frame count 1
    return b"\x00" + b"\x00\x18" + b"\x01\x00" + b"".join(tags) + _tag(0)


def _cws(body):
    return b"CWS\x0a" + struct.pack("<I", len(body) + 8) + zlib.compress(body)


def _fws(body):
    return b"FWS\x0a" + struct.pack("<I", len(body) + 8) + body


GOOD_BODY = _body([_tag(26, b"\x26" + b"\x01\x00" * 2 + b"\x00" * 3), _tag(1)])


def test_swf_valid_compressed_and_plain():
    assert fi.validate("a.swf", _cws(GOOD_BODY)) is None
    assert fi.validate("a.swf", _fws(GOOD_BODY)) is None


def test_swf_header_copied_inside_compressed_body_is_caught():
    # v49a: the original 8-byte header ended up inside the compressed body,
    # with a FileLength that matched the bad body.
    bad = b"CWS\x0a" + struct.pack("<I", len(GOOD_BODY) + 8) + GOOD_BODY
    data = b"CWS\x0a" + struct.pack("<I", len(bad) + 8) + zlib.compress(bad)
    assert fi.validate("x.swf", data) is not None


def test_swf_wrong_file_length_and_truncation():
    d = bytearray(_fws(GOOD_BODY))
    d[4] += 1
    assert "FileLength" in fi.validate("x.swf", bytes(d))
    assert fi.validate("x.swf", _cws(GOOD_BODY)[:-3]) is not None
    assert "End tag" in fi.validate("x.swf", _fws(GOOD_BODY[:-2]))   # no End tag


def test_swf_broken_sprite_timeline():
    sprite = _tag(39, b"\x05\x00\x01\x00" + _tag(1) + b"\x40")   # no End inside
    assert "DefineSprite 5" in fi.validate("x.swf", _fws(_body([sprite])))


def _png():
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(b"\x00\x00")) + chunk(b"IEND", b""))


def test_png_and_text_formats():
    p = _png()
    assert fi.validate("a.png", p) is None
    bad = bytearray(p)
    bad[20] ^= 0xFF
    assert "CRC" in fi.validate("a.png", bytes(bad))
    assert fi.validate("a.json", b'{"a": 1}') is None
    assert fi.validate("a.json", b'{"a": ') is not None
    assert fi.validate("a.py", b"def f(:\n") is not None
    assert fi.validate("a.unknownext", b"\x00garbage") is None


def test_counts():
    assert _counts("==== 3 passed, 2 failed in 0.1s") == (3, 2)
    assert _counts("Ran 5 tests\n\nFAILED (failures=1, errors=1)") == (3, 2)
    assert _counts("file1 OK\nfile2 FAIL\nfile3 OK") == (2, 1)
    assert _counts("nothing to see") == (None, None)


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "data.json").write_text('{"v": 1}', encoding="utf-8")
    (tmp_path / "game.swf").write_bytes(_cws(GOOD_BODY))
    (tmp_path / "answer.txt").write_text("wrong", encoding="utf-8")
    return tmp_path


def _checker(ws):
    def run(cmd):
        ok = (ws / "answer.txt").read_text(encoding="utf-8") == "right"
        return ok, "PASS" if ok else "FAIL: answer is not right"
    return run


def test_scoreboard_flags_damage_and_hands_in_best(ws):
    sb = Scoreboard(str(ws), _checker(ws))
    assert sb.enabled
    assert sb.after_round(1) == []                      # nothing changed
    note = sb.set_check("python check.py", 1)
    assert "FAIL" in note
    (ws / "answer.txt").write_text("right", encoding="utf-8")
    note = sb.after_round(2)[0]
    assert "PASS" in note and "Best so far" in note and "Damaged" in note
    # now damage the SWF the way v49a did
    swf = ws / "game.swf"
    bad = b"CWS\x0a" + struct.pack("<I", len(GOOD_BODY) + 8) + GOOD_BODY
    swf.write_bytes(b"CWS\x0a" + struct.pack("<I", len(bad) + 8) + zlib.compress(bad))
    note = sb.after_round(3)[0]
    assert "game.swf" in note and "WORSE than round 2" in note
    held = sb.hold_done()
    assert "not done yet" in held and sb.hold_done() == ""   # once per run
    (ws / "scratch.py").write_text("print(1)\n", encoding="utf-8")
    final = sb.finalize()
    assert "restored round 2" in final
    assert fi.validate("game.swf", swf.read_bytes()) is None
    assert (ws / "answer.txt").read_text(encoding="utf-8") == "right"
    assert (ws / "scratch.py").exists()                 # created later: left alone
    assert not sb.gitdir and not sb.enabled             # private git dir removed


def test_interactive_scoreboard_never_writes_back(ws):
    """hand_in=False (interactive turns): it measures and holds done once,
    but the end of a turn reports a better earlier version instead of
    restoring it; the user may be working in the same folder."""
    sb = Scoreboard(str(ws), _checker(ws), hand_in=False)
    sb.set_check("python check.py", 1)
    (ws / "answer.txt").write_text("right", encoding="utf-8")
    sb.after_round(2)
    (ws / "answer.txt").write_text("changed by the user", encoding="utf-8")
    note = sb.after_round(3)[0]
    assert "WORSE than round 2" in note and "when the run ends" not in note
    held = sb.hold_done()
    assert "not done yet" in held and "hands in" not in held
    final = sb.finalize()
    assert "left as they are" in final and "restored" not in final
    assert (ws / "answer.txt").read_text(encoding="utf-8") == "changed by the user"
    assert not sb.gitdir and not sb.enabled


def test_damage_needs_a_valid_original(ws):
    (ws / "data.json").write_text("{broken", encoding="utf-8")
    sb = Scoreboard(str(ws), lambda c: (True, ""))
    (ws / "data.json").write_text("{still broken", encoding="utf-8")
    note = sb.after_round(1)[0]
    assert "Damaged (parsed as their file type before, do not now): 0" in note
    sb.close()


def test_restore_best_now(ws):
    sb = Scoreboard(str(ws), _checker(ws))
    sb.set_check("check", 1)
    (ws / "answer.txt").write_text("right", encoding="utf-8")
    sb.after_round(2)
    (ws / "answer.txt").write_text("wrong again", encoding="utf-8")
    assert "WORSE" in sb.after_round(3)[0]
    msg = sb.restore_best(4)
    assert "Restored round 2" in msg
    assert (ws / "answer.txt").read_text(encoding="utf-8") == "right"
    assert sb.after_round(5) == []
    assert sb.finalize() == ""


def test_folder_own_git_untouched(ws):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    before = sorted(os.listdir(ws / ".git"))
    sb = Scoreboard(str(ws), lambda c: (True, ""))
    (ws / "data.json").write_text('{"v": 2}', encoding="utf-8")
    sb.after_round(1)
    sb.finalize()
    assert sorted(os.listdir(ws / ".git")) == before


def test_native_tools_listed_only_when_on():
    from core.native_agent_tools import agent_native_tools, call_to_action
    names = [t["function"]["name"] for t in agent_native_tools()]
    assert "set_check" not in names
    names = [t["function"]["name"] for t in agent_native_tools(include_score=True)]
    assert names[-1] == "finish" and {"set_check", "restore_best"} <= set(names)
    act, err, fin = call_to_action({"name": "set_check",
                                    "arguments": json.dumps({"command": "pytest -q"})})
    assert act.type == "set_check" and act.content == "pytest -q"
    act, _, _ = call_to_action({"name": "restore_best", "arguments": "{}"})
    assert act.type == "restore_best"


def test_agent_loop_holds_done_then_hands_in_best(tmp_path, monkeypatch):
    """Through the real loop: set_check, a round that damages a JSON file,
    finish held once, finish again -> the damaged file is restored."""
    from core.agent_loop import AgentRunner, AutonomyLevel, Decision, RunConfig
    from core.sandbox import clear_policy_hooks
    clear_policy_hooks()
    monkeypatch.setenv("ARTIFEX_SCOREBOARD", "1")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.json").write_text('{"ok": true}', encoding="utf-8")

    def fake_run(a, **kw):
        if a.type == "shell" and "break" in a.content:
            (tmp_path / "cfg.json").write_text('{"ok": tru', encoding="utf-8")
        return True, "PASS"
    monkeypatch.setattr("core.agent_loop.run_agent_action", fake_run)

    class Eng:
        def __init__(self):
            self.r = ['@set_check("python check.py")', "```bash\necho break\n```",
                      '@done("first try")', '@done("second try")']

        def get_context_size(self):
            return 8192

        def generate_streaming(self, messages, max_tokens=0, temperature=0.0, on_token=None):
            r = self.r.pop(0) if self.r else '@done("x")'
            if on_token:
                on_token(r)
            return r

    cfg = RunConfig.default(AutonomyLevel.FULL_AUTO)
    cfg.max_rounds = 8
    cfg.auto_verify = False
    events = []
    runner = AgentRunner(Eng(), build_system_prompt=lambda: "SYS", emit=events.append,
                         request_approval=lambda a, d, r: Decision.APPROVE, config=cfg)
    res = runner.run("fix it", [])
    texts = [e.text for e in events if e.kind == "scoreboard"]
    assert any("cfg.json" in t and "WORSE" in t for t in texts)
    assert any("not done yet" in t for t in texts)
    assert res.status == "done" and "restored round" in res.summary
    assert (tmp_path / "cfg.json").read_text(encoding="utf-8") == '{"ok": true}'
    clear_policy_hooks()
