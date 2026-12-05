"""
Web Gateway — PDF to text, for /fetch.

The PDF is parsed in a CHILD PROCESS (this file run as a script) so a hostile or
broken file can only hang or crash that child: it gets a memory and CPU limit
(Linux setrlimit, inside the gateway container), the parent kills it after a
wall-clock timeout, and only plain text comes back. pypdf is pure Python (no C
parser), nothing in the PDF is executed (no JavaScript, no attachments), and the
text then goes through the same prompt-injection scan as HTML.

The agent reads a WINDOW of pages per call, sized to fit one tool result:
    https://host/spec.pdf               first pages + the PDF's own outline
    https://host/spec.pdf#page=40       from page 40
    https://host/spec.pdf#search=Name   from the first page containing "Name",
                                         plus the list of matching pages
(#page and #search are the standard PDF open parameters.)
"""

import asyncio
import io
import json
import os
import re
import sys
from typing import Optional
from urllib.parse import unquote_plus

MAX_PAGE_CHARS = 20_000      # one page's text, after extraction (text-bomb guard)
MAX_OUTLINE_ITEMS = 400
OUTLINE_CHARS = 2_500        # outline shown on the first read, at most this much
MAX_SEARCH_HITS = 30


# ── child side ───────────────────────────────────────────────────────────────

def _limit_child():
    """Memory + CPU limits for the parsing process (no-op where unsupported)."""
    try:
        import resource
        mem = int(os.environ.get("PDF_CHILD_MAX_MEM_MB", "768")) * 1024 * 1024
        cpu = int(os.environ.get("PDF_CHILD_MAX_CPU_S", "40"))
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    except Exception:
        pass


def _outline(reader) -> list:
    items = []

    def walk(nodes, depth):
        for n in nodes:
            if len(items) >= MAX_OUTLINE_ITEMS:
                return
            if isinstance(n, list):
                if depth < 3:
                    walk(n, depth + 1)
                continue
            try:
                page = reader.get_destination_page_number(n) + 1
            except Exception:
                page = None
            title = str(getattr(n, "title", "") or "").strip()[:120]
            if title:
                items.append([depth, title, page])

    try:
        walk(reader.outline, 0)
    except Exception:
        pass
    return items


def extract(data: bytes, max_pages: int) -> dict:
    """Parse PDF bytes -> {"total_pages", "pages": [text], "outline", "title"} or {"error"}."""
    import pypdf
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):          # many have an empty user password
                    return {"error": "encrypted PDF (needs a password)"}
            except Exception:
                return {"error": "encrypted PDF (cannot be decrypted here)"}
        total = len(reader.pages)
    except Exception as e:
        return {"error": f"not a readable PDF ({type(e).__name__})"}

    pages = []
    for i in range(min(total, max_pages)):
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception as e:
            t = f"[text extraction failed on this page: {type(e).__name__}]"
        pages.append(t[:MAX_PAGE_CHARS])
    title = None
    try:
        title = (reader.metadata or {}).get("/Title")
        title = str(title)[:200] if title else None
    except Exception:
        pass
    return {"total_pages": total, "pages": pages, "outline": _outline(reader), "title": title}


def _child_main():
    _limit_child()
    max_pages = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    data = sys.stdin.buffer.read()
    try:
        out = extract(data, max_pages)
    except MemoryError:
        out = {"error": "PDF too large to parse (memory limit)"}
    except Exception as e:
        out = {"error": f"PDF parse failed ({type(e).__name__})"}
    sys.stdout.write(json.dumps(out))


# ── parent side ──────────────────────────────────────────────────────────────

async def extract_isolated(data: bytes, max_pages: int, timeout: float) -> dict:
    """Run extract() in a child process; kill it after `timeout` seconds."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-I", os.path.abspath(__file__), str(max_pages),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(data), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return {"error": f"PDF parse timed out after {timeout:.0f}s"}
    if proc.returncode != 0:
        return {"error": f"PDF parser stopped (exit {proc.returncode}; likely a memory or CPU limit)"}
    try:
        return json.loads(out.decode("utf-8", "replace"))
    except ValueError:
        return {"error": "PDF parser returned no result"}


def parse_fragment(fragment: str) -> tuple[Optional[int], Optional[str]]:
    """'page=40' / 'search=PlaceObject2' / 'page=3&search=x' -> (page, search)."""
    page, search = None, None
    for part in (fragment or "").split("&"):
        k, _, v = part.partition("=")
        k = k.strip().lower()
        v = unquote_plus(v).strip().strip('"').strip("'")
        if k == "page" and v.isdigit():
            page = int(v)
        elif k == "search" and v:
            search = v[:100]
    return page, search


def _looks_like_toc(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(lines) and sum(1 for l in lines if re.search(r"\.{8,}", l)) > len(lines) * 0.4


def render(doc: dict, url: str, page: Optional[int] = None,
           search: Optional[str] = None, budget: int = 11_000) -> str:
    """The window of pages for one read, with how to get to the rest."""
    total = doc.get("total_pages") or 0
    pages = doc.get("pages") or []
    n = len(pages)
    if not n:
        return f"[PDF: {total} pages, no extractable text (may be scanned images).]"

    lines = []
    start = max(1, min(page or 1, n))
    if search:
        needle = search.lower()
        hits = [i + 1 for i, t in enumerate(pages) if needle in t.lower()]
        if hits:
            # land on content, not the table of contents (dot-leader pages)
            body_hits = [h for h in hits if not _looks_like_toc(pages[h - 1])] or hits
            after = [h for h in body_hits if h >= start]
            start = after[0] if after else body_hits[0]
            shown = ", ".join(map(str, hits[:MAX_SEARCH_HITS]))
            more = f" (+{len(hits) - MAX_SEARCH_HITS} more)" if len(hits) > MAX_SEARCH_HITS else ""
            lines.append(f'[Search "{search}": found on pages {shown}{more}]')
        else:
            lines.append(f'[Search "{search}": not found in the {n} pages read]')

    if page is None and not search and doc.get("outline"):
        out, used = ["[Outline (title ... page)]"], 0
        for depth, title, pg in doc["outline"]:
            row = f"{'  ' * depth}{title} ... {pg if pg else '?'}"
            if used + len(row) > OUTLINE_CHARS:
                out.append("  [...outline cut]")
                break
            out.append(row)
            used += len(row) + 1
        lines.append("\n".join(out))

    head = "\n".join(lines)
    outline_shown = page is None and not search and bool(doc.get("outline"))
    left = max(budget - len(head) - 400 - (500 if outline_shown else 0), 1_000)   # 500 = footer below
    body, end = [], start - 1
    for i in range(start - 1, n):
        block = f"--- Page {i + 1} ---\n{pages[i].strip()}"
        if body and len(block) > left:
            break
        body.append(block[:left])
        left -= len(block) + 2
        end = i + 1
        if left <= 0:
            break

    base = url.split("#", 1)[0]
    nav = f"[PDF: {total} pages"
    if n < total:
        nav += f", text read for the first {n}"
    nav += f". Showing pages {start}-{end}."
    if end < n:
        nav += f" Next: {base}#page={end + 1}"
    nav += f" Jump: {base}#page=N or {base}#search=word]"
    # Bench 2026-12-04 v34: the model opened a 243-page spec, got the outline (with the
    # exact pages it needed), read the cover/copyright pages that follow, decided "the
    # search engine isn't helpful" and went on from (wrong) memory. The outline sat in the
    # middle of the result; this puts the way to use it LAST, where the model acts on it.
    # Factual only (how to open a section), no advice: v35 Inkling then jumped straight to
    # the header and tag-table pages. Plain URLs, so it reads right in text and native mode.
    footer = ""
    if outline_shown and n > end:
        footer = (f"[Shown: pages {start}-{end} of {total}. Open a section from the outline above "
                  f"with {base}#page=N, or the first page that mentions a term with "
                  f"{base}#search=term.]")
    return "\n\n".join(x for x in (nav, head, "\n\n".join(body), footer) if x)


if __name__ == "__main__":
    _child_main()
