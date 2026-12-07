"""Scoreboard: a measured score after every round that changes files, and the
best-scoring version of the files kept and handed in at the end.

Two signals, both measured by the harness, never claimed by the model:
  formats  every file changed since the run started is parsed as its own
           type (core/file_integrity.py). A file whose original parsed and
           whose current bytes do not is DAMAGED. Damage ranks first.
  check    the command the model registered with set_check (its tests or a
           checker script), run by the harness on the current files. Exit
           code 0 = pass; pytest / unittest / PASS-FAIL counts break ties.

Snapshots live in a private git directory in the temp folder (GIT_DIR there,
work tree = the run's folder), so the folder's own .git, index and HEAD are
never touched and a folder without git works the same. Nothing is deleted
from the run's folder: a restore writes back the saved bytes of files that
exist in the best version and leaves files created after it alone.

Why (2026-12-05, Qwen4 bench v49a): the run corrupted all 8 files it patched
in its last rounds, its own checker said "valid", and the run ended 2/18 -
worse than not touching the files (10/18). A per-round format check would
have flagged it the round it happened, and handing in the best version
would have kept the 10/18.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from core import file_integrity

_log = logging.getLogger(__name__)

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache",
              ".pytest_cache", ".tox", ".idea", ".vs"}
_EXCLUDE = "\n".join(["__pycache__/", "*.pyc", "*.pyo", "node_modules/", ".venv/",
                      "venv/", ".mypy_cache/", ".pytest_cache/", ".tox/", ""])
_PASSED = re.compile(r"\b(\d+) passed\b")
_FAILED = re.compile(r"\b(\d+) (?:failed|errors?)\b")
_UT_RAN = re.compile(r"\bRan (\d+) tests?\b")
_UT_BAD = re.compile(r"\bFAILED \((?:failures=(\d+))?(?:, )?(?:errors=(\d+))?")
_WORD_PASS = re.compile(r"\b(?:PASS|PASSED|OK)\b")
_WORD_FAIL = re.compile(r"\b(?:FAIL|FAILED|ERROR)\b")
_PATHISH = re.compile(r"[\w./\\-]+\.\w{1,5}\b")


@dataclass
class Score:
    round: int
    tree: str
    commit: str = ""
    changed: int = 0
    # Of `changed`: files that existed when the run started (changed or
    # deleted) vs files created since. Scratch scripts are all "new"; the
    # work a task asks for usually changes existing files.
    existing: List[str] = field(default_factory=list)
    added: int = 0
    damaged: List[Tuple[str, str]] = field(default_factory=list)
    new_bad: List[Tuple[str, str]] = field(default_factory=list)
    check_id: str = ""
    check_ok: Optional[bool] = None
    passed: Optional[int] = None
    failed: Optional[int] = None
    check_tail: List[str] = field(default_factory=list)

    def check_text(self) -> str:
        if self.check_ok is None:
            return ""
        s = "PASS" if self.check_ok else "FAIL"
        if self.passed is not None or self.failed is not None:
            s += f" ({self.passed or 0} passed, {self.failed or 0} failed)"
        return s

    def describe(self) -> str:
        parts = [f"{len(self.damaged)} damaged file{'s' if len(self.damaged) != 1 else ''}"]
        if self.check_ok is not None:
            parts.append("check " + self.check_text())
        return ", ".join(parts)


def _counts(out: str) -> Tuple[Optional[int], Optional[int]]:
    p = sum(int(x) for x in _PASSED.findall(out))
    f = sum(int(x) for x in _FAILED.findall(out))
    if p or f:
        return p, f
    ran = _UT_RAN.findall(out)
    if ran:
        total = int(ran[-1])
        bad = _UT_BAD.findall(out)
        nbad = sum(int(a or 0) + int(b or 0) for a, b in bad[-1:])
        return total - nbad, nbad
    wp, wf = len(_WORD_PASS.findall(out)), len(_WORD_FAIL.findall(out))
    if wp or wf:
        return wp, wf
    return None, None


def _cmp(a: Score, b: Score) -> int:
    """> 0: a is better than b. 0: equal or not comparable."""
    if len(a.damaged) != len(b.damaged):
        return len(b.damaged) - len(a.damaged)
    if a.check_id and a.check_id == b.check_id:
        ka = (bool(a.check_ok), (a.passed or 0) - (a.failed or 0))
        kb = (bool(b.check_ok), (b.passed or 0) - (b.failed or 0))
        if ka != kb:
            return 1 if ka > kb else -1
    return 0


class Scoreboard:
    MAX_FILES = 30000
    MAX_BYTES = 2 << 30
    SHOW_DAMAGED = 6
    TAIL_LINES = 8

    def __init__(self, cwd: str, run_check: Callable[[str], Tuple[bool, str]], *,
                 hand_in: bool = True):
        self.root = os.path.abspath(cwd)
        self.run_check = run_check
        # False (interactive turns): finalize() only reports a better earlier
        # version; restore_best, which the model calls itself, still works.
        self.hand_in = hand_in
        self.enabled = False
        self.check_cmd = ""
        self.gitdir = ""
        self.base: Optional[Score] = None
        self.best: Optional[Score] = None
        self.last: Optional[Score] = None
        self._problems: dict = {}
        self._held = False
        self.existing_round = 0   # last round the set of changed existing files changed
        try:
            self._init()
        except Exception as e:  # noqa: BLE001  never break a run
            _log.warning("scoreboard unavailable: %s", e)
            self.enabled = False

    # ── git plumbing (private GIT_DIR) ───────────────────────────────────────

    def _git(self, *args, binary: bool = False, timeout: int = 300):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_DIR=self.gitdir, GIT_WORK_TREE=self.root,
                   GIT_AUTHOR_NAME="artifex", GIT_AUTHOR_EMAIL="artifex@local",
                   GIT_COMMITTER_NAME="artifex", GIT_COMMITTER_EMAIL="artifex@local")
        r = subprocess.run(["git", *args], cwd=self.root, env=env, capture_output=True,
                           timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"git {args[0]}: {r.stderr.decode('utf-8', 'replace')[:300]}")
        return r.stdout if binary else r.stdout.decode("utf-8", "replace")

    def _init(self) -> None:
        if not shutil.which("git"):
            return
        n = size = 0
        for d, dns, fns in os.walk(self.root):
            dns[:] = [x for x in dns if x not in _SKIP_DIRS]
            n += len(fns)
            for f in fns:
                try:
                    size += os.path.getsize(os.path.join(d, f))
                except OSError:
                    pass
            if n > self.MAX_FILES or size > self.MAX_BYTES:
                _log.info("scoreboard off: folder too big (%d files, %d MB)", n, size >> 20)
                return
        self.gitdir = tempfile.mkdtemp(prefix="artifex-score-")
        self._git("init", "-q")
        for k, v in (("core.autocrlf", "false"), ("core.safecrlf", "false"),
                     ("core.fileMode", "false"), ("core.longpaths", "true"),
                     ("gc.auto", "0"), ("core.quotePath", "false")):
            self._git("config", k, v)
        os.makedirs(os.path.join(self.gitdir, "info"), exist_ok=True)
        with open(os.path.join(self.gitdir, "info", "exclude"), "w", encoding="utf-8") as f:
            f.write(_EXCLUDE)
        tree = self._snapshot()
        self.base = Score(round=0, tree=tree, commit=self._commit(tree, "start"))
        self.best = self.last = self.base
        self.enabled = True

    def _snapshot(self) -> str:
        self._git("add", "-A", "--", ".")
        return self._git("write-tree").strip()

    def _commit(self, tree: str, msg: str) -> str:
        c = self._git("commit-tree", tree, "-m", msg).strip()
        self._git("update-ref", f"refs/artifex/{re.sub(r'[^A-Za-z0-9_-]', '_', msg)}", c)
        return c

    def _diff(self, a: str, b: str) -> List[Tuple[str, str, str, str]]:
        """(status, old blob, new blob, path) for every file that differs a -> b."""
        out = []
        raw = self._git("diff-tree", "-r", "--no-renames", "-z", "--raw", a, b)
        items = raw.split("\0")
        i = 0
        while i + 1 < len(items):
            meta, path = items[i], items[i + 1]
            i += 2
            if not meta.startswith(":"):
                continue
            _, _, osha, nsha, st = meta[1:].split(" ")[:5]
            out.append((st[:1], osha, nsha, path))
        return out

    def _blob(self, sha: str) -> bytes:
        return self._git("cat-file", "blob", sha, binary=True)

    def _problem(self, sha: str, path: str) -> Optional[str]:
        key = (sha, os.path.splitext(path)[1].lower())
        if key not in self._problems:
            self._problems[key] = file_integrity.validate(path, self._blob(sha))
        return self._problems[key]

    # ── scoring ──────────────────────────────────────────────────────────────

    def _check_id(self, cmd: str) -> str:
        h = hashlib.sha1(cmd.encode("utf-8"))
        for tok in sorted(set(_PATHISH.findall(cmd))):
            p = os.path.join(self.root, tok)
            if os.path.isfile(p):
                try:
                    with open(p, "rb") as f:
                        h.update(tok.encode() + b"\0" + f.read())
                except OSError:
                    pass
        return h.hexdigest()[:12]

    def _score(self, rnd: int, tree: str) -> Score:
        s = Score(round=rnd, tree=tree)
        for st, osha, nsha, path in self._diff(self.base.tree, tree):
            s.changed += 1
            if st == "A":
                s.added += 1
            else:
                s.existing.append(path)
            if st == "D" or not file_integrity.known(path):
                continue
            cur = self._problem(nsha, path)
            if not cur:
                continue
            if st == "A":
                s.new_bad.append((path, cur))
            elif not self._problem(osha, path):
                s.damaged.append((path, cur))
        if self.check_cmd:
            s.check_id = self._check_id(self.check_cmd)
            try:
                ok, out = self.run_check(self.check_cmd)
            except Exception as e:  # noqa: BLE001
                ok, out = False, f"ERROR: {e}"
            out = out or ""
            s.check_ok = bool(ok)
            s.passed, s.failed = _counts(out)
            s.check_tail = [l[:160] for l in out.splitlines() if l.strip()][-self.TAIL_LINES:]
        return s

    def _keep(self, s: Score) -> int:
        """Record s; returns _cmp(s, previous best)."""
        c = _cmp(s, self.best)
        if c >= 0:
            s.commit = self._commit(s.tree, f"round_{s.round}")
            self.best = s
        if set(s.existing) != set(self.last.existing):
            self.existing_round = s.round
        self.last = s
        return c

    def ledger(self) -> Optional[dict]:
        """Measured state of the work for the progress line (agent_assist):
        files that existed at the start and changed, files created, the
        registered check and its last result. None when off."""
        if not self.enabled or self.last is None:
            return None
        s = self.last
        return {"existing": len(s.existing), "existing_round": self.existing_round,
                "added": s.added, "check": bool(self.check_cmd),
                "check_ok": s.check_ok if self.check_cmd else None}

    def _render(self, s: Score, c: int, head: str) -> str:
        lines = [head]
        if self.check_cmd:
            lines.append(f"Check `{self.check_cmd}`: {s.check_text()}")
            if not s.check_ok and s.check_tail:
                lines.append("  last lines of its output:")
                lines += ["    " + l for l in s.check_tail]
        else:
            lines.append("No check command registered (set_check).")
        lines.append(f"Files changed since the start: {s.changed} ({len(s.existing)} that "
                     f"existed at the start, {s.added} new). "
                     f"Damaged (parsed as their file type before, do not now): {len(s.damaged)}")
        for path, why in s.damaged[:self.SHOW_DAMAGED]:
            lines.append(f"  - {path}: {why}")
        if len(s.damaged) > self.SHOW_DAMAGED:
            lines.append(f"  ... and {len(s.damaged) - self.SHOW_DAMAGED} more")
        if s.new_bad:
            lines.append("New files that do not parse as their type: " + "; ".join(
                f"{p}: {w}" for p, w in s.new_bad[:3]))
        b = self.best
        if c < 0 and not self.hand_in:
            lines.append(f"This round scores WORSE than round {b.round} ({b.describe()}). "
                         f"restore_best goes back to round {b.round}'s files.")
        elif c < 0:
            lines.append(f"This round scores WORSE than round {b.round} ({b.describe()}). Unless "
                         f"a later round beats it, the harness restores round {b.round}'s files "
                         f"when the run ends. restore_best goes back to them now.")
        elif b is s:
            lines.append(f"Best so far ({s.describe()}); saved as the version to hand in.")
        return "\n".join(lines)

    # ── API used by the agent loop ───────────────────────────────────────────

    def after_round(self, rnd: int) -> List[str]:
        if not self.enabled:
            return []
        tree = self._snapshot()
        if tree == self.last.tree:
            return []
        s = self._score(rnd, tree)
        c = self._keep(s)
        return [self._render(s, c, f"[SCOREBOARD — measured by the harness after round {rnd}]")]

    def set_check(self, cmd: str, rnd: int) -> str:
        if not self.enabled:
            return "[SCOREBOARD] not available for this folder (no git, or the folder is too big)."
        cmd = (cmd or "").strip()
        if not cmd:
            return "[SCOREBOARD] set_check needs a command."
        self.check_cmd = cmd
        s = self._score(rnd, self._snapshot())
        c = self._keep(s)
        return self._render(s, c, "[SCOREBOARD] Check registered. The harness will run it after "
                                  "every round that changes files. Result on the current files:")

    def restore_best(self, rnd: int) -> str:
        if not self.enabled:
            return "[SCOREBOARD] not available for this folder."
        cur = self._snapshot()
        if cur == self.best.tree:
            return f"[SCOREBOARD] The files already are the best version (round {self.best.round})."
        restored, left = self._restore(self.best.tree, cur)
        b = self.best
        self.last = Score(**{**b.__dict__, "round": rnd, "tree": self._snapshot()})
        msg = (f"[SCOREBOARD] Restored round {b.round}'s version ({b.describe()}) of "
               f"{len(restored)} file(s): {', '.join(restored[:8])}"
               + (" ..." if len(restored) > 8 else "") + ".")
        if left:
            msg += f" Files created after round {b.round} were left as they are: {', '.join(left[:8])}."
        return msg

    def _restore(self, target: str, cur: str) -> Tuple[List[str], List[str]]:
        restored, left = [], []
        for st, _osha, nsha, path in self._diff(cur, target):
            if st == "D":                       # created after the best round: keep it
                left.append(path)
                continue
            dest = os.path.join(self.root, path)
            os.makedirs(os.path.dirname(dest) or self.root, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(self._blob(nsha))
            restored.append(path)
        return restored, left

    def hold_done(self) -> str:
        """Once per run: the model wants to finish while its current files
        score worse than the best version."""
        if not self.enabled or self._held:
            return ""
        tree = self._snapshot()
        s = self.last if tree == self.last.tree else self._score(self._round_hint(), tree)
        if tree != self.last.tree:
            self._keep(s)
        b = self.best
        if _cmp(b, s) <= 0:
            return ""
        self._held = True
        if not self.hand_in:
            return (f"[SCOREBOARD — not done yet] Your current files score worse "
                    f"({s.describe()}) than round {b.round}'s ({b.describe()}). Improve on "
                    f"them, call restore_best, or call finish again to keep the files as "
                    f"they are.")
        return (f"[SCOREBOARD — not done yet] Your current files score worse ({s.describe()}) "
                f"than round {b.round}'s ({b.describe()}). If you finish now, the harness hands "
                f"in round {b.round}'s files instead. Improve on them, call restore_best, or "
                f"call finish again to accept round {b.round}'s version.")

    def _round_hint(self) -> int:
        return self.last.round if self.last else 0

    def finalize(self) -> str:
        """End of run: hand in the best version if the final files score worse."""
        if not self.enabled:
            return ""
        try:
            tree = self._snapshot()
            s = self.last if tree == self.last.tree else self._score(self._round_hint(), tree)
            b = self.best
            if _cmp(b, s) <= 0:
                return ""
            if not self.hand_in:
                return (f"[SCOREBOARD] The files as they are now score worse ({s.describe()}) "
                        f"than they did after round {b.round} ({b.describe()}). They were "
                        f"left as they are.")
            restored, left = self._restore(b.tree, tree)
            note = (f"[SCOREBOARD] The final files scored worse ({s.describe()}) than round "
                    f"{b.round}'s ({b.describe()}), so the harness restored round {b.round}'s "
                    f"version of {len(restored)} file(s): {', '.join(restored[:8])}"
                    + (" ..." if len(restored) > 8 else "") + ".")
            if left:
                note += f" Left as they are (created later): {', '.join(left[:8])}."
            return note
        finally:
            self.close()

    def close(self) -> None:
        self.enabled = False
        if self.gitdir:
            # git writes its object files read-only; on Windows rmtree cannot
            # remove those until the flag is cleared.
            def _writable(fn, path, _exc):
                try:
                    os.chmod(path, stat.S_IWRITE)
                    fn(path)
                except OSError:
                    pass
            shutil.rmtree(self.gitdir, onerror=_writable)
            self.gitdir = ""
