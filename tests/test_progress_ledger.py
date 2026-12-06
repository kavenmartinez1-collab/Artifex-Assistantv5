"""Progress ledger (scoreboard facts on the [PROGRESS] line, a block at 1/4,
1/2, 3/4 of the budget), re-read notes, and the native note tool."""
import os
import shutil

import pytest

from core.agent_assist import RunAssist
from core.agent_loop import AgentAction


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
def test_ledger_splits_existing_and_new_files(tmp_path):
    from core.scoreboard import Scoreboard
    (tmp_path / "game.cfg").write_text("a = 1\n", encoding="utf-8")
    sb = Scoreboard(str(tmp_path), lambda cmd: (True, ""))
    try:
        assert sb.ledger() == {"existing": 0, "existing_round": 0, "added": 0,
                               "check": False, "check_ok": None}
        (tmp_path / "scratch.py").write_text("print(1)\n", encoding="utf-8")
        notes = sb.after_round(3)
        assert "(0 that existed at the start, 1 new)" in notes[0]
        assert sb.ledger()["existing"] == 0 and sb.ledger()["added"] == 1
        (tmp_path / "game.cfg").write_text("a = 2\n", encoding="utf-8")
        sb.after_round(7)
        led = sb.ledger()
        assert led["existing"] == 1 and led["existing_round"] == 7 and led["added"] == 1
        (tmp_path / "scratch2.py").write_text("print(2)\n", encoding="utf-8")
        sb.after_round(9)
        assert sb.ledger()["existing_round"] == 7   # only scratch changed in round 9
    finally:
        sb.close()


LED0 = {"existing": 0, "existing_round": 0, "added": 21, "check": False, "check_ok": None}


def test_progress_line_carries_the_ledger(tmp_path):
    ra = RunAssist(str(tmp_path), rerun=False)
    notes = ra.after_round(10, [], max_rounds=160, ledger=LED0)
    line = [n for n in notes if n.startswith("[PROGRESS]")][0]
    assert "files that existed at the start changed: 0" in line
    assert "new files: 21" in line and "check registered: no" in line
    assert line.endswith(".") and not line.endswith("..")


def test_no_ledger_keeps_the_old_line(tmp_path):
    ra = RunAssist(str(tmp_path), rerun=False)
    notes = ra.after_round(10, [], max_rounds=160)
    assert notes == ["[PROGRESS] Round 10 of 160 is done; your next reply is round 11 "
                     "(150 rounds left including it)."]


def test_milestone_blocks_fire_once_each(tmp_path):
    ra = RunAssist(str(tmp_path), rerun=False)
    blocks = {}
    for rnd in range(1, 161):
        for n in ra.after_round(rnd, [], max_rounds=160, ledger=LED0):
            if n.startswith("[PROGRESS CHECK"):
                blocks[rnd] = n
    assert sorted(blocks) == [40, 80, 120]
    b = blocks[80]
    assert "50% of the round budget: round 80 of 160, 80 left" in b
    assert "have changed: 0 (none in any round so far)" in b
    assert "Registered check (set_check): none" in b


def test_milestone_with_progress_and_check(tmp_path):
    ra = RunAssist(str(tmp_path), rerun=False)
    led = {"existing": 3, "existing_round": 35, "added": 4, "check": True, "check_ok": False}
    b = [n for n in ra.after_round(40, [], max_rounds=160, ledger=led)
         if n.startswith("[PROGRESS CHECK")][0]
    assert "have changed: 3 (last change in round 35)" in b
    assert "Registered check: failing" in b


def test_reread_note_after_a_gap_only(tmp_path):
    ra = RunAssist(str(tmp_path), rerun=False)
    rd = lambda c: AgentAction("read_file", c, "read")
    assert ra.after_action(rd("bug/log.txt"), True, "x", 1) == ""
    assert ra.after_action(rd("bug/log.txt|L200-399"), True, "x", 2) == ""   # next chunk
    note = ra.after_action(rd("bug/log.txt"), True, "x", 47)
    assert "bug/log.txt was also read in rounds 1, 2 (3 reads)" in note
    assert "note tool" in note
    assert ra.after_action(rd("bug/log.txt"), False, "", 60) == ""           # failed read


def test_milestone_lists_rereads(tmp_path):
    ra = RunAssist(str(tmp_path), rerun=False)
    for r in (1, 10, 20, 30):
        ra.after_action(AgentAction("read_file", "ShopScreen.as", "read"), True, "x", r)
    b = [n for n in ra.after_round(40, [], max_rounds=160, ledger=LED0)
         if n.startswith("[PROGRESS CHECK")][0]
    assert "Files read in 3 or more different rounds: ShopScreen.as (4x)" in b


def test_native_note_tool():
    from core.native_agent_tools import agent_native_tools, call_to_action
    names = [t["function"]["name"] for t in agent_native_tools()]
    assert "note" in names and names[-1] == "finish"
    act, err, fin = call_to_action({"name": "note", "arguments": '{"text": "Btn_Shop is in 1 of 9"}'})
    assert err is None and act.type == "note" and act.content == "Btn_Shop is in 1 of 9"
    act, err, fin = call_to_action({"name": "note", "arguments": "{}"})
    assert act is None and "missing" in err
