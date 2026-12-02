"""Harness help for long autonomous runs: the habits a strong model has and a
local one lacks, done mechanically by the loop.

Measured on the 2026-12-02 Flash-Next bench (pockie A2): the model proved the
root cause in 13 rounds, then spent 57 rounds and 110 minutes on a 3-line SWF
tag-header decode it never got right. Traced through its per-edit commits:
  * it edited its parser and did not re-run it (r19/r20, r27/r29, r36),
  * a CORRECT output (r23) was dropped for a wrong label it had made up,
  * tools/export_frames.py had the exact 3 working lines - it printed that
    file at r7 and only looked at the repo's tools again at r68,
  * a compaction (r38) landed between an untested fix and its test; three
    rounds later it "fixed" the part that was right,
  * find_start.py .. find_start5.py: the same idea rewritten five times.

RunAssist answers each one, all in the tool feedback (never the system prompt,
so the server's prompt cache stays valid):
  re-run    after an edit, re-run the last read-only command that used the
            edited file and show how its output changed (auto_rerun)
  diff      when a command runs again, its output is diffed against the last
            run, and after 3+ different outputs the earlier ones are listed
  existing  a newly created script is compared with the repo's own code of the
            same language; files that use the same rare names are named with
            their line range
  untested  files edited since anything ran them are tracked, put in the
            compaction request and pinned after it with the latest outputs
  stall     the same file edited 6 / 12 times, or a 3rd/5th copy of a script
            (find_start3.py ..): one "verified vs assumed" check-in
  checkpoint every N rounds: rounds and minutes used, the goal, untested edits
"""
from __future__ import annotations

import difflib
import logging
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# Commands with an obvious write in them are never re-run by the harness,
# even when the first run left the git tree unchanged.
_WRITES = re.compile(
    r"\b(Out-File|Set-Content|Add-Content|Remove-Item|Move-Item|Copy-Item|New-Item|"
    r"rm|del|rmdir|mv|move|cp|copy|tee|git|pip|npm|curl|wget|Invoke-WebRequest|"
    r"write_bytes|write_text|shutil|os\.remove|os\.replace|os\.rename|unlink)\b"
    r"|--apply|--write|--fix|--in-place|\.write\(|open\([^)]*['\"][wax]b?\+?['\"]"
    r"|(?<![>=<-])>{1,2}(?!>)\s*(?![\s\d=])\S")
_PY_FILE = re.compile(r"[\w./\\:-]+\.py\b")
# line start, or after ";" / a quote: `python -c "import sys; import lib"`
_IMPORT = re.compile(r"(?:^|[;\"'])\s*(?:from\s+([\w.]+)\s+import|import\s+([\w., ]+))", re.M)
_SYSPATH = re.compile(r"sys\.path\.(?:insert|append)\([^)]*?['\"]([^'\"]+)['\"]")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_CODE_EXT = {".py", ".js", ".ts", ".mjs", ".sh", ".ps1", ".go", ".rs", ".c", ".h",
             ".cpp", ".hpp", ".cs", ".java", ".rb", ".lua", ".php"}
_STOP = set("""
self cls def class return import from print range open path data file files text
line lines args argv main name len int str list dict set tuple bytes bytearray
float bool none true false None True False encoding utf read write append join
split strip format sys for else elif with while break continue try except
finally raise lambda not and the pass global yield assert isinstance enumerate
sorted max min sum abs map zip out result value values key keys items get item
index start end size count total new old type object super init __init__
__name__ __main__ exit print_function os json time this that var let const
function null undefined echo then done fi
are one same save names order these those there their which when what where
will would should could also only into over than them they your you each
other more most some such been have has was were its use used using see
""".split())


@dataclass
class _Cmd:
    action: object
    outputs: List[Tuple[int, str]] = field(default_factory=list)  # distinct, oldest first
    last_round: int = 0
    readonly: Optional[bool] = None       # None = unknown (no git)

    @property
    def text(self) -> str:
        return str(getattr(self.action, "content", "") or "")


def _head(text: str, n: int, width: int = 140) -> List[str]:
    out = [l[:width] for l in (text or "").splitlines() if l.strip()]
    return out[:n]


def _diff(old: str, new: str, cap: int = 24) -> Tuple[int, List[str]]:
    a, b = (old or "").splitlines(), (new or "").splitlines()
    if a == b:
        return 0, []
    d = [l[:160] for l in difflib.unified_diff(a, b, lineterm="", n=0)
         if not l.startswith(("---", "+++", "@@"))]
    more = len(d) - cap
    return len(d), d[:cap] + ([f"... {more} more changed lines"] if more > 0 else [])


class RunAssist:
    """One per run. Every public method is safe to call; failures are logged
    and swallowed by the caller (a helper must never break a run)."""

    MAX_RERUNS_PER_ROUND = 2
    STALL_EDITS = (6, 12)
    FAMILY_SIZES = (3, 5)

    def __init__(self, cwd: Optional[str] = None, *, checkpoint_every: int = 15,
                 rerun: bool = True):
        self.cwd = os.path.abspath(cwd or os.getcwd())
        self.checkpoint_every = checkpoint_every
        self.rerun = rerun
        self.cmds: Dict[str, _Cmd] = {}
        self.dirty: Dict[str, int] = {}          # abs path -> round edited, not run since
        self.edits: Dict[str, List[int]] = {}    # abs path -> rounds edited
        self.created: Dict[str, int] = {}        # abs path -> round created
        self._new_this_round: List[str] = []
        self._stall_fired: set = set()
        self._family_fired: set = set()
        self._edit_is_new = False
        self._status_before: Optional[str] = None
        self._git_root = self._find_git_root()
        self._index = None                       # ext -> (files, df, N)

    # ── paths ────────────────────────────────────────────────────────────────

    def _abs(self, p: str) -> str:
        p = (p or "").strip().strip("\"'")
        return os.path.normcase(os.path.normpath(os.path.join(self.cwd, p)))

    def _rel(self, ap: str) -> str:
        try:
            return os.path.relpath(ap, self.cwd).replace("\\", "/")
        except ValueError:
            return ap

    def _find_git_root(self) -> Optional[str]:
        d = self.cwd
        while True:
            if os.path.isdir(os.path.join(d, ".git")):
                return d
            up = os.path.dirname(d)
            if up == d:
                return None
            d = up

    def _git_status(self) -> Optional[str]:
        if not self._git_root:
            return None
        try:
            r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                               cwd=self._git_root, capture_output=True, text=True,
                               timeout=15, encoding="utf-8", errors="replace")
        except Exception:
            return None
        if r.returncode != 0:
            return None
        keep = [l for l in r.stdout.splitlines()
                if "__pycache__" not in l and not l.rstrip().endswith((".pyc", ".pyo"))]
        return "\n".join(sorted(keep))

    # ── what a command depends on ────────────────────────────────────────────

    def _module_file(self, mod: str, dirs: List[str]) -> Optional[str]:
        rel = mod.replace(".", os.sep)
        for d in dirs:
            for cand in (os.path.join(d, rel + ".py"), os.path.join(d, rel, "__init__.py")):
                if os.path.isfile(cand):
                    return self._abs(cand)
        return None

    def _deps(self, code: str, depth: int = 3, _seen=None) -> set:
        """Local files a command or script uses: the .py files it names and
        the local modules it imports (followed `depth` levels)."""
        seen = _seen if _seen is not None else set()
        found = set()
        dirs = [self.cwd]
        for m in _SYSPATH.finditer(code):
            dirs.append(os.path.join(self.cwd, m.group(1)))
        dirs += sorted({os.path.dirname(p) for p in self.edits})   # scratch/ etc.
        for m in _PY_FILE.finditer(code):
            ap = self._abs(m.group(0))
            if os.path.isfile(ap):
                found.add(ap)
                dirs.append(os.path.dirname(ap))
        for m in _IMPORT.finditer(code):
            names = [m.group(1)] if m.group(1) else [
                n.strip().split(" as ")[0] for n in m.group(2).split(",")]
            for n in names:
                f = self._module_file(n.strip(), dirs) if n.strip() else None
                if f:
                    found.add(f)
        if depth > 0:
            for f in list(found - seen):
                seen.add(f)
                try:
                    src = open(f, encoding="utf-8", errors="replace").read(200_000)
                except OSError:
                    continue
                found |= self._deps(src, depth - 1, seen)
        return found

    # ── per action ───────────────────────────────────────────────────────────

    def before_action(self, action) -> None:
        t = getattr(action, "type", "")
        if t == "edit_file":
            path = str(action.content).split("\x00", 1)[0]
            self._edit_is_new = not os.path.exists(self._abs(path))
        elif t in ("shell", "python") and self.rerun:
            self._status_before = self._git_status()

    def after_action(self, action, ok: bool, out: str, rnd: int) -> str:
        """Bookkeeping after one action. Returns a note for that action's
        output ('' for none): how a re-run command's output changed."""
        t = getattr(action, "type", "")
        if t == "edit_file":
            if ok:
                ap = self._abs(str(action.content).split("\x00", 1)[0])
                self.edits.setdefault(ap, []).append(rnd)
                self.dirty[ap] = rnd
                if self._edit_is_new and ap not in self.created:
                    self.created[ap] = rnd
                    self._new_this_round.append(ap)
            return ""
        if t not in ("shell", "python"):
            return ""
        before, self._status_before = self._status_before, None
        key = str(action.content).strip()
        rec = self.cmds.get(key)
        if rec is None:
            rec = self.cmds[key] = _Cmd(action)
        if before is not None and rec.readonly is not False:
            after = self._git_status()
            rec.readonly = after is not None and after == before
        note = self._record_output(rec, out or "", rnd, ran_by="you")
        for f in self._deps(key):
            self.dirty.pop(f, None)
        return note

    def _record_output(self, rec: _Cmd, out: str, rnd: int, ran_by: str) -> str:
        prev = rec.outputs[-1] if rec.outputs else None
        rec.last_round = rnd
        if prev is None:
            rec.outputs.append((rnd, out))
            return ""
        n, lines = _diff(prev[1], out)
        if n == 0:
            rec.outputs[-1] = (rnd, out)
            return f"[AUTO-DIFF] Output identical to the run in round {prev[0]}."
        rec.outputs.append((rnd, out))
        del rec.outputs[:-6]
        parts = [f"[AUTO-DIFF] Output changed since round {prev[0]} "
                 f"({n} lines differ; - = round {prev[0]}, + = now):"] + lines
        earlier = rec.outputs[:-2]
        if earlier:
            parts.append(f"This command has now printed {len(rec.outputs)} different "
                         "outputs. Before deciding which version of your code was "
                         "right, compare them - the start of each earlier one:")
            for r, text in earlier[-3:]:
                parts.append(f"  round {r}:")
                parts += ["    " + l for l in _head(text, 5)]
        return "\n".join(parts)

    # ── per round ────────────────────────────────────────────────────────────

    def after_round(self, rnd: int, edited: List[str], *,
                    run: Optional[Callable] = None,
                    goal: str = "", max_rounds: int = 0,
                    minutes_used: float = 0.0, minutes_total: float = 0.0,
                    checkpoint: bool = True) -> List[str]:
        """Notes for the end of this round's tool feedback."""
        notes: List[str] = []
        if run is not None and self.rerun:
            notes += self._auto_rerun(rnd, run)
        for ap in self._new_this_round:
            note = self._existing_code_note(ap, why="created")
            if note:
                notes.append(note)
        self._new_this_round = []
        notes += self._stall_notes(edited)
        if checkpoint and self.checkpoint_every and rnd % self.checkpoint_every == 0:
            notes.append(self._checkpoint(rnd, goal, max_rounds, minutes_used, minutes_total))
        return notes

    def _auto_rerun(self, rnd: int, run: Callable) -> List[str]:
        if not self.dirty:
            return []
        dirty = dict(self.dirty)
        cands = []
        for key, rec in self.cmds.items():
            if not rec.readonly or _WRITES.search(key):
                continue
            hit = self._deps(key) & set(dirty)
            if hit and any(dirty[f] >= rec.last_round for f in hit):
                cands.append((rec.last_round, key, rec, hit))
        notes = []
        for _, key, rec, hit in sorted(cands, reverse=True)[:self.MAX_RERUNS_PER_ROUND]:
            try:
                ok, out = run(rec.action)
            except Exception as e:  # noqa: BLE001
                ok, out = False, f"ERROR: {e}"
            out = out or ""
            prev_round = rec.last_round
            files = ", ".join(sorted(self._rel(f) for f in hit))
            head = (f"[AUTO-RERUN — the harness re-ran `{rec.action.display}` "
                    f"(your command from round {prev_round}) because you edited {files}]")
            diff = self._record_output(rec, out, rnd, ran_by="harness")
            for f in self._deps(key):
                self.dirty.pop(f, None)
            if not diff:
                body = "\n".join(_head(out, 30))
            elif diff.startswith("[AUTO-DIFF] Output identical"):
                body = f"Output identical to round {prev_round}: your edit did not change it."
            else:
                body = diff.replace("[AUTO-DIFF] ", "", 1)
            status = "" if ok else "\nThe command FAILED:\n" + "\n".join(_head(out, 12))
            notes.append(head + "\n" + body + status)
        return notes

    def _stall_notes(self, edited: List[str]) -> List[str]:
        notes = []
        for p in dict.fromkeys(self._abs(e) for e in edited):
            rounds = self.edits.get(p, [])
            for n in self.STALL_EDITS:
                if len(rounds) >= n and (p, n) not in self._stall_fired:
                    self._stall_fired.add((p, n))
                    notes.append(self._stall_text(
                        f"You have now changed {self._rel(p)} {len(rounds)} times "
                        f"(rounds {rounds[0]}-{rounds[-1]}).", p))
        fams: Dict[Tuple[str, str], List[str]] = {}
        for p in self.created:
            stem, ext = os.path.splitext(os.path.basename(p))
            fams.setdefault((os.path.dirname(p), re.sub(r"[\d_-]+$", "", stem) + ext), []).append(p)
        for fam, members in fams.items():
            for n in self.FAMILY_SIZES:
                if len(members) >= n and (fam, n) not in self._family_fired:
                    self._family_fired.add((fam, n))
                    names = ", ".join(os.path.basename(m) for m in members)
                    notes.append(self._stall_text(
                        f"You have written {len(members)} versions of the same "
                        f"script ({names}).", members[-1]))
        return notes

    def _stall_text(self, what: str, path: str) -> str:
        text = (f"[STALL CHECK — automated] {what} Before the next change, write two "
                "short lists: VERIFIED (facts real output showed you - name the "
                "round) and ASSUMED (from memory or guesswork, never tested). Then "
                "test the biggest assumption against something known to be right: "
                "working code in this repo, an earlier output, a file whose content "
                "you know. If an earlier output already looked right, find out what "
                "changed since then instead of rewriting again.")
        ref = self._existing_code_note(path, why="stall")
        return text + ("\n" + ref if ref else "")

    def _checkpoint(self, rnd, goal, max_rounds, used, total) -> str:
        budget = f"Round {rnd}" + (f" of {max_rounds}" if max_rounds else "")
        if total:
            budget += f" · {used:.0f} of {total:.0f} minutes used"
        g = " ".join((goal or "").split())
        g = (g[:400] + " ...") if len(g) > 400 else g
        parts = [f"[CHECKPOINT — automated] {budget}."]
        if g:
            parts.append(f"The goal: {g}")
        if self.dirty:
            parts.append("Edited but not run since: " + ", ".join(
                f"{self._rel(p)} (round {r})" for p, r in self.dirty.items()))
        parts.append("Before your next action, state in one or two lines what is "
                     "PROVEN so far (with the round that showed it) and the one "
                     "step that gets you closest to finishing the goal.")
        return "\n".join(parts)

    # ── existing code in the repo ────────────────────────────────────────────

    def _build_index(self, ext: str):
        if self._index is None:
            self._index = {}
        if ext in self._index:
            return self._index[ext]
        files = []
        if self._git_root:
            try:
                r = subprocess.run(["git", "ls-files"], cwd=self._git_root,
                                   capture_output=True, text=True, timeout=20,
                                   encoding="utf-8", errors="replace")
                files = [os.path.join(self._git_root, f) for f in r.stdout.splitlines()]
            except Exception:
                files = []
        if not files:
            for d, dns, fns in os.walk(self.cwd):
                dns[:] = [x for x in dns if not x.startswith(".") and x not in
                          ("node_modules", "__pycache__", "venv", ".venv")]
                files += [os.path.join(d, f) for f in fns]
                if len(files) > 20000:
                    break
        docs = []
        for f in files:
            if os.path.splitext(f)[1].lower() != ext:
                continue
            try:
                if os.path.getsize(f) > 300_000:
                    continue
                text = open(f, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            docs.append((self._abs(f), text, set(_WORD.findall(text)) - _STOP))
            if len(docs) >= 4000:
                break
        df: Dict[str, int] = {}
        for _, _, words in docs:
            for w in words:
                df[w] = df.get(w, 0) + 1
        self._index[ext] = (docs, df, len(docs))
        return self._index[ext]

    def _existing_code_note(self, path: str, why: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext not in _CODE_EXT:
            return ""
        try:
            src = open(path, encoding="utf-8", errors="replace").read(300_000)
        except OSError:
            return ""
        docs, df, n = self._build_index(ext)
        if n < 2:
            return ""
        mine = set(_WORD.findall(src)) - _STOP
        mine = {w for w in mine if df.get(w)}   # names the repo also uses
        own = set(self.created) | {self._abs(path)}
        # the run's own scripts do not count: five drafts of one parser would
        # make its names look common
        df = dict(df)
        for ap, _, words in docs:
            if ap in own:
                n -= 1
                for w in words:
                    df[w] -= 1
        if n < 2:
            return ""
        mine = {w for w in mine if df.get(w, 0) > 0}
        scored = []
        for ap, text, words in docs:
            if ap in own:
                continue
            shared = mine & words
            # rarer names weigh more; a name in half the files says nothing
            rare = {w: math.log(n / df[w]) for w in shared if df[w] <= max(2, n // 2)}
            if len(rare) < 4:
                continue
            scored.append((sum(rare.values()), ap, text, rare))
        if not scored:
            return ""
        scored.sort(key=lambda s: -s[0])
        top = scored[0][0]
        lines = []
        for score, ap, text, rare in scored[:3]:
            if score < top * 0.4:
                break
            a, b, words = self._best_window(text, rare)
            show = ", ".join(sorted(words, key=lambda w: -rare[w])[:8])
            lines.append(f"- {self._rel(ap)} lines {a}-{b} ({show})")
        lead = (f"You just created {self._rel(path)}." if why == "created"
                else f"For {self._rel(path)}:")
        return ("[EXISTING CODE — automated] " + lead + " Code already in this repo "
                "uses the same names. It is existing, working code - a safer "
                "reference than memory for formats, offsets and constants:\n"
                + "\n".join(lines)
                + "\nRead those lines and reuse or compare before building on your own version.")

    @staticmethod
    def _best_window(text: str, rare: Dict[str, float], width: int = 12):
        rows = text.splitlines()
        # Point at code, not at the docstring that describes it: comment and
        # docstring rows do not count toward the window.
        per, in_doc = [], False
        for r in rows:
            s = r.strip()
            quotes = s.count('"""') + s.count("'''")
            is_doc = in_doc or quotes > 0
            if quotes % 2:
                in_doc = not in_doc
            if is_doc or s.startswith(("#", "//", "*", "/*")):
                per.append(set())
            else:
                per.append(set(_WORD.findall(r)) & set(rare))
        best, at = -1.0, 0
        for i in range(max(1, len(rows) - width + 1)):
            ws = set().union(*per[i:i + width]) if per[i:i + width] else set()
            s = sum(rare[w] for w in ws)
            if s > best:
                best, at = s, i
        ws = set().union(*per[at:at + width]) if per else set()
        # trim to the first/last row that holds a match
        idx = [j for j in range(at, min(at + width, len(rows))) if per[j]]
        a, b = (idx[0], idx[-1]) if idx else (at, at)
        return a + 1, b + 1, ws

    # ── compaction ───────────────────────────────────────────────────────────

    def synopsis_note(self) -> str:
        """Measured facts for the compaction request."""
        parts = []
        if self.dirty:
            parts.append("Edited but NOT run since (untested): " + ", ".join(
                f"{self._rel(p)} (round {r})" for p, r in self.dirty.items())
                + ". Say so in the summary: those edits are unverified.")
        if parts:
            return "\n\nFacts measured by the harness - keep them: " + " ".join(parts)
        return ""

    def pinned_state(self, max_cmds: int = 4) -> str:
        """Block put back after a compaction: the latest real outputs, so a
        conclusion drawn from an older output cannot outlive the output."""
        recent = sorted(self.cmds.values(), key=lambda r: -r.last_round)[:max_cmds]
        if not recent and not self.dirty:
            return ""
        lines = [self.PINNED_HEADER]
        if self.dirty:
            lines.append("Edited but NOT run since: " + ", ".join(
                f"{self._rel(p)} (round {r})" for p, r in self.dirty.items()))
        for rec in recent:
            r, text = rec.outputs[-1] if rec.outputs else (rec.last_round, "")
            lines.append(f"- `{getattr(rec.action, 'display', '')}` latest output (round {r}):")
            lines += ["    " + l for l in _head(text, 10)]
        return "\n".join(lines)

    PINNED_HEADER = "[MEASURED STATE — latest real outputs, kept by the harness]"
