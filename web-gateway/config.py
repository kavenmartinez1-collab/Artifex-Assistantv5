"""
Web Gateway — Configuration.
URL filtering, rate limits, size limits, and safety thresholds.
"""

import os

# ── Service ──────────────────────────────────────────────────────────────────
HOST = os.getenv("GATEWAY_HOST", "0.0.0.0")
PORT = int(os.getenv("GATEWAY_PORT", "8080"))

# SearXNG base URL (internal Docker network)
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://searxng:8080")

# ── Authentication (optional) ───────────────────────────────────────────────
# Set GATEWAY_AUTH_TOKEN on both the gateway and clients to require a shared
# secret on every request. Empty string = auth disabled (default).
GATEWAY_AUTH_TOKEN = os.getenv("GATEWAY_AUTH_TOKEN", "")

# ── Rate Limits ──────────────────────────────────────────────────────────────
# Requests per minute per session
RATE_LIMIT_SEARCH = os.getenv("RATE_LIMIT_SEARCH", "20/minute")
RATE_LIMIT_FETCH = os.getenv("RATE_LIMIT_FETCH", "30/minute")
RATE_LIMIT_DOWNLOAD = os.getenv("RATE_LIMIT_DOWNLOAD", "10/minute")

# ── Size Limits ──────────────────────────────────────────────────────────────
MAX_FETCH_BYTES = int(os.getenv("MAX_FETCH_BYTES", str(5 * 1024 * 1024)))       # 5 MB
MAX_DOWNLOAD_BYTES = int(os.getenv("MAX_DOWNLOAD_BYTES", str(50 * 1024 * 1024))) # 50 MB
MAX_EXTRACTED_TEXT = int(os.getenv("MAX_EXTRACTED_TEXT", str(500_000)))            # 500 KB text
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))

# ── PDF reading (/fetch) ─────────────────────────────────────────────────────
# Parsed in a child process (pdf_text.py) with its own memory/CPU limits
# (PDF_CHILD_MAX_MEM_MB / PDF_CHILD_MAX_CPU_S, read by the child).
MAX_PDF_BYTES = int(os.getenv("MAX_PDF_BYTES", str(20 * 1024 * 1024)))   # 20 MB download
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "500"))        # pages whose text is extracted
PDF_PARSE_TIMEOUT = int(os.getenv("PDF_PARSE_TIMEOUT", "45")) # seconds, wall clock
PDF_WINDOW_CHARS = int(os.getenv("PDF_WINDOW_CHARS", "11000"))  # text per read (agent cap 12000)
PDF_CACHE_DOCS = int(os.getenv("PDF_CACHE_DOCS", "4"))        # parsed PDFs kept for #page reads
PDF_CACHE_TTL = int(os.getenv("PDF_CACHE_TTL", "1800"))       # seconds

# ── Timeouts ─────────────────────────────────────────────────────────────────
FETCH_TIMEOUT = int(os.getenv("FETCH_TIMEOUT", "15"))       # seconds
DOWNLOAD_TIMEOUT = int(os.getenv("DOWNLOAD_TIMEOUT", "60"))  # seconds
SEARCH_TIMEOUT = int(os.getenv("SEARCH_TIMEOUT", "10"))      # seconds

# ── Quarantine ───────────────────────────────────────────────────────────────
QUARANTINE_DIR = os.getenv("QUARANTINE_DIR", "/quarantine")
# Max total quarantine size in bytes (256 MB default)
QUARANTINE_MAX_TOTAL = int(os.getenv("QUARANTINE_MAX_TOTAL", str(256 * 1024 * 1024)))

# ── URL Filtering ────────────────────────────────────────────────────────────
# Blocked URL schemes
BLOCKED_SCHEMES = {"file", "ftp", "data", "javascript", "vbscript", "blob"}

# Blocked TLDs (commonly associated with malware/phishing)
BLOCKED_TLDS = {
    ".zip", ".mov", ".php",   # abused new TLDs
    ".tk", ".ml", ".ga", ".cf", ".gq",  # Freenom TLDs (high abuse rate)
}

# Blocked hosts (exact match)
BLOCKED_HOSTS = {
    "localhost", "127.0.0.1", "0.0.0.0", "::1",
    "metadata.google.internal",           # cloud metadata endpoint
    "169.254.169.254",                    # AWS/GCP metadata
}

# Blocked host patterns (fast-path prefix match — authoritative check is
# _resolves_to_private in sanitizer.py which catches encoding tricks and IPv6)
BLOCKED_HOST_PATTERNS = [
    "10.",            # 10.0.0.0/8 private
    "172.16.", "172.17.", "172.18.", "172.19.",  # 172.16.0.0/12 private
    "172.20.", "172.21.", "172.22.", "172.23.",
    "172.24.", "172.25.", "172.26.", "172.27.",
    "172.28.", "172.29.", "172.30.", "172.31.",
    "192.168.",       # 192.168.0.0/16 private
    "169.254.",       # link-local
    "100.64.",        # Carrier-Grade NAT (RFC 6598)
]

# Allowed file extensions for downloads (empty = allow all)
ALLOWED_DOWNLOAD_EXTENSIONS = set()  # configured per-deployment if needed

# Blocked file extensions for downloads
BLOCKED_DOWNLOAD_EXTENSIONS = {
    ".exe", ".msi", ".bat", ".cmd", ".ps1", ".vbs", ".wsf",  # executables
    ".scr", ".pif", ".com", ".hta",                           # Windows danger
    ".dll", ".sys", ".drv",                                   # system files
    ".sh", ".csh", ".ksh",                                    # shell scripts
    ".jar", ".class",                                          # Java executables
}
