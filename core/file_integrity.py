"""Does a file still parse as its own type? Used by core/scoreboard.py.

validate(name, data) -> None when the bytes parse (or the type is unknown),
else a one-line description of the first problem. Pure standard library and
read-only: every check works on bytes in memory.

The scoreboard only reports a file as damaged when its ORIGINAL bytes passed
the same check, so a lenient reading of a format never turns into a false
alarm about a file that was odd to begin with.

Why it exists (2026-12-05, Qwen4 bench v49a): the agent patched 8 compressed
SWF files, its own checker compared numbers taken from its own output and
said "valid", and all 8 files had the 8-byte header copied inside the
compressed body. Any reader that walked the tag stream would have said so in
the same round.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import struct
import zipfile
import zlib
from typing import Callable, Dict, Optional

Problem = Optional[str]


def _swf_tags(body: bytes, pos: int, end: int, depth: int = 0) -> Problem:
    """Walk one tag stream (the main timeline or a DefineSprite's) to its End tag."""
    n = 0
    while True:
        if pos + 2 > end:
            return f"tag stream ends at byte {pos} (after {n} tags) before its End tag"
        h = struct.unpack_from("<H", body, pos)[0]
        pos += 2
        code, ln = h >> 6, h & 0x3F
        if ln == 0x3F:
            if pos + 4 > end:
                return f"tag #{n} (code {code}) has a cut-off long length at byte {pos - 2}"
            ln = struct.unpack_from("<I", body, pos)[0]
            pos += 4
        if pos + ln > end:
            return (f"tag #{n} (code {code}) at byte {pos} claims {ln} bytes, "
                    f"only {end - pos} left")
        if code == 39 and depth == 0:          # DefineSprite: id, frames, own tags
            if ln < 4:
                return f"DefineSprite tag #{n} is only {ln} bytes"
            p = _swf_tags(body, pos + 4, pos + ln, depth + 1)
            if p:
                sid = struct.unpack_from("<H", body, pos)[0]
                return f"DefineSprite {sid}: {p}"
        pos += ln
        n += 1
        if code == 0:
            # Strict: the End tag closes the stream exactly. A file that
            # carried padding originally fails this too, and the scoreboard
            # never reports a file whose original failed.
            if pos != end:
                return f"End tag after {n} tags at byte {pos}, but the stream is {end} bytes"
            return None


def _swf(data: bytes) -> Problem:
    if len(data) < 8:
        return "shorter than the 8-byte SWF header"
    sig = data[:3]
    if sig not in (b"FWS", b"CWS", b"ZWS"):
        return f"signature {sig!r} is not FWS/CWS/ZWS"
    if sig == b"ZWS":
        return None                            # LZMA body: signature check only
    flen = struct.unpack_from("<I", data, 4)[0]
    if sig == b"CWS":
        d = zlib.decompressobj()
        try:
            body = d.decompress(data[8:])
        except zlib.error as e:
            return f"compressed body does not decompress ({e})"
        if not d.eof:
            return "compressed body is cut off (zlib stream has no end)"
    else:
        body = data[8:]
    if flen != len(body) + 8:
        return f"header FileLength is {flen}, the real length is {len(body) + 8}"
    if not body:
        return "empty body"
    nbits = body[0] >> 3
    pos = (5 + 4 * nbits + 7) // 8 + 4         # frame RECT, frame rate, frame count
    p = _swf_tags(body, pos, len(body))
    return f"main timeline: {p}" if p else None


def _png(data: bytes) -> Problem:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return "missing PNG signature"
    pos = 8
    while pos + 12 <= len(data):
        ln = struct.unpack_from(">I", data, pos)[0]
        ctype = data[pos + 4:pos + 8]
        if pos + 12 + ln > len(data):
            return f"chunk {ctype!r} at byte {pos} runs past the end"
        crc = struct.unpack_from(">I", data, pos + 8 + ln)[0]
        if zlib.crc32(data[pos + 4:pos + 8 + ln]) & 0xFFFFFFFF != crc:
            return f"chunk {ctype!r} at byte {pos} has a bad CRC"
        pos += 12 + ln
        if ctype == b"IEND":
            return None
    return "no IEND chunk"


def _zip(data: bytes) -> Problem:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            bad = z.testzip()
    except (zipfile.BadZipFile, OSError, EOFError, ValueError) as e:
        return f"not a readable zip ({e})"
    return f"member {bad!r} fails its CRC" if bad else None


def _gz(data: bytes) -> Problem:
    try:
        gzip.decompress(data)
    except (OSError, EOFError, zlib.error) as e:
        return f"does not decompress ({e})"
    return None


def _text(data: bytes) -> str:
    return data.decode("utf-8-sig")


def _json(data: bytes) -> Problem:
    try:
        json.loads(_text(data))
    except (UnicodeDecodeError, ValueError) as e:
        return f"not valid JSON ({e})"
    return None


def _xml(data: bytes) -> Problem:
    import xml.etree.ElementTree as ET
    try:
        ET.fromstring(data)
    except ET.ParseError as e:
        return f"not well-formed XML ({e})"
    return None


def _toml(data: bytes) -> Problem:
    try:
        import tomllib
    except ImportError:                        # Python < 3.11
        return None
    try:
        tomllib.loads(_text(data))
    except (UnicodeDecodeError, ValueError) as e:
        return f"not valid TOML ({e})"
    return None


def _py(data: bytes) -> Problem:
    try:
        compile(data, "<file>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError) as e:
        line = getattr(e, "lineno", None)
        return f"Python syntax error{f' on line {line}' if line else ''}: {getattr(e, 'msg', e)}"
    return None


def _jpg(data: bytes) -> Problem:
    if data[:2] != b"\xff\xd8":
        return "missing JPEG start marker"
    if b"\xff\xd9" not in data[-64:]:
        return "missing JPEG end marker"
    return None


def _gif(data: bytes) -> Problem:
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        return "missing GIF signature"
    if not data.rstrip(b"\x00").endswith(b"\x3b"):
        return "missing GIF trailer"
    return None


CHECKS: Dict[str, Callable[[bytes], Problem]] = {
    ".swf": _swf, ".png": _png, ".zip": _zip, ".jar": _zip, ".docx": _zip,
    ".xlsx": _zip, ".pptx": _zip, ".apk": _zip, ".whl": _zip, ".gz": _gz,
    ".json": _json, ".xml": _xml, ".svg": _xml, ".toml": _toml, ".py": _py,
    ".jpg": _jpg, ".jpeg": _jpg, ".gif": _gif,
}


def known(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in CHECKS


def validate(name: str, data: bytes) -> Problem:
    fn = CHECKS.get(os.path.splitext(name)[1].lower())
    if fn is None:
        return None
    try:
        return fn(data)
    except Exception as e:  # noqa: BLE001  a checker bug must never read as damage
        return None if isinstance(e, (MemoryError, RecursionError)) else _soft(e)


def _soft(e: Exception) -> Problem:
    # Unexpected exceptions inside a parser (struct.error on truncated data,
    # IndexError) do mean the bytes did not parse.
    if isinstance(e, (struct.error, IndexError, UnicodeDecodeError, ValueError)):
        return f"does not parse ({type(e).__name__}: {e})"
    return None
