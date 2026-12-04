"""
Artifex Assistant V5 — GPU Resource Pool.

Manages GPU device enumeration, VRAM monitoring, and allocation gating.
Primary purpose: prevent crash-loops when llama-server dies and WDDM hasn't
reclaimed VRAM yet.  The wait_for_vram() gate polls nvidia-smi until the
device actually has enough free memory before allowing a restart.

Also provides VRAM estimation for model configs and device selection for
future multi-GPU rigs.

Design:
  - Singleton pattern (like ModelQueue)
  - Thread-safe via threading.Lock on mutable state
  - Degrades gracefully if nvidia-smi is unavailable
  - All nvidia-smi calls have timeout=5s
  - Logs extensively for diagnostics
"""

import logging
import os
import re
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

_log = logging.getLogger(__name__)

# ── KV Quantization bytes-per-element map ──────────────────────────────

KV_QUANT_BPE = {
    "f16": 2.0,
    "f32": 4.0,
    "q8_0": 1.0625,    # 32 int8 + 1 f16 scale per block of 32
    "q4_0": 0.5625,    # 16 int4-pairs + 1 f16 scale per block of 32
    "q4_1": 0.625,     # 16 int4-pairs + 1 f16 scale + 1 f16 min per block of 32
    "q5_0": 0.6875,    # 20 int5-pairs + 1 f16 scale per block of 32
    "q5_1": 0.75,      # 20 int5-pairs + 1 f16 scale + 1 f16 min per block of 32
}

# ── Constants ──────────────────────────────────────────────────────────

MODEL_OVERHEAD_FACTOR = 1.0     # GGUF file size ≈ GPU weight (embeddings/vocab offloaded to CPU)
COMPUTE_BUFFER_MB = 1000        # Flat estimate for llama.cpp compute buffers
SYSTEM_RESERVE_MB = 2048        # Static fallback reserve when the live baseline can't be measured

# Free VRAM a device must still have AFTER everything is loaded, on a -ts
# split.  Prefill's compute buffers are batch-sized — far larger than the
# batch-1 buffers decode uses — so they are allocated on top of the loaded
# footprint and need room above it.  Measured on the 27B Vulkan split: a
# config leaving 299/250 MB free per card prefilled at 270 tok/s, while one
# leaving 213/74 MB collapsed to 66 tok/s from the very first chunk despite
# being FULLY resident (decode stayed healthy at 30 tok/s — this failure
# mode is prefill-only, and a residency check cannot see it).
SPLIT_PREFILL_HEADROOM_MB = 250
VRAM_BASELINE_FLOOR_MB = 1500   # Lower bound for the live baseline, even on a quiet system
NVIDIA_SMI_TIMEOUT = 5          # seconds

# Reclaim settling (see wait_for_vram_settled): how long to let a freed
# allocation actually drain before launching into the space it left, how
# often to look, and how much movement between polls still counts as "done".
# 30 s is the measured worst case for a ~12 GB Vulkan allocation on this
# class of card; the common case clears in one poll.
VRAM_SETTLE_TIMEOUT = 30.0
VRAM_SETTLE_POLL = 1.5
VRAM_SETTLE_DELTA_MB = 64

DEFAULT_VRAM_WAIT_TIMEOUT = 30  # seconds
DEFAULT_VRAM_POLL_INTERVAL = 1.5  # seconds


# ── GPU Device Data ────────────────────────────────────────────────────

@dataclass
class GPUDevice:
    """Represents one physical GPU."""
    index: int
    name: str
    memory_total_mb: float
    memory_free_mb: float
    memory_used_mb: float
    compute_cap: str
    last_refresh: float = field(default_factory=time.time)
    # "cuda" = enumerated via nvidia-smi (index == CUDA/nvidia-smi index);
    # "dxgi" = enumerated via DXGI+PDH (non-NVIDIA cards on Windows).
    source: str = "cuda"
    vendor_id: int = 0
    luid: str = ""

    @property
    def utilization_pct(self) -> float:
        if self.memory_total_mb <= 0:
            return 0.0
        return (self.memory_used_mb / self.memory_total_mb) * 100.0


# ── GGUF Header Reading ────────────────────────────────────────────────

_GGUF_KV_CACHE: dict = {}


def read_gguf_kv_params(gguf_path: str) -> Optional[dict]:
    """read_gguf_kv_params_uncached(), memoized per (path, size, mtime).

    Every chat request estimates its KV size from this, and walking the
    header means reading the whole tokenizer vocab first (Gemma 4: 262k
    strings, ~0.4 s per request), so the parse is done once per file.
    """
    try:
        st = os.stat(gguf_path)
    except OSError:
        return read_gguf_kv_params_uncached(gguf_path)
    key = (os.path.abspath(gguf_path), st.st_size, st.st_mtime_ns)
    if key not in _GGUF_KV_CACHE:
        _GGUF_KV_CACHE[key] = read_gguf_kv_params_uncached(gguf_path)
    hit = _GGUF_KV_CACHE[key]
    return dict(hit) if hit is not None else None


def read_gguf_kv_params_uncached(gguf_path: str) -> Optional[dict]:
    """Read KV-cache-relevant architecture params from a GGUF file header.

    Returns dict with:
      - head_count: total attention heads
      - head_count_kv: KV heads (GQA)
      - key_dim: key vector dimension per head
      - val_dim: value vector dimension per head
      - block_count: total layers
      - full_attention_interval: hybrid model attention spacing (1 = all layers)
      - attn_layer_count: actual number of layers with KV cache

    Returns None if the file can't be parsed or required keys are missing.
    """
    all_wanted = {
        "attention.head_count", "attention.head_count_kv",
        "embedding_length", "block_count",
        "attention.key_length", "attention.value_length",
        "full_attention_interval",
    }
    found = {}
    try:
        with open(gguf_path, "rb") as f:
            magic = struct.unpack("<I", f.read(4))[0]
            if magic != 0x46554747:  # "GGUF"
                _log.warning("GGUF magic mismatch in %s", gguf_path)
                return None
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2:
                _log.warning("GGUF version %d unsupported in %s", version, gguf_path)
                return None
            struct.unpack("<Q", f.read(8))  # tensor_count (unused)
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def _str():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8")

            def _val(t):
                if t in (0, 7):
                    return struct.unpack("<B", f.read(1))[0]
                if t == 1:
                    return struct.unpack("<b", f.read(1))[0]
                if t == 2:
                    return struct.unpack("<H", f.read(2))[0]
                if t == 3:
                    return struct.unpack("<h", f.read(2))[0]
                if t == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if t == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if t == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if t == 8:
                    return _str()
                if t == 9:
                    at = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0]
                    return [_val(at) for _ in range(n)]
                if t == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if t == 11:
                    return struct.unpack("<q", f.read(8))[0]
                if t == 12:
                    return struct.unpack("<d", f.read(8))[0]
                raise ValueError(f"Unknown GGUF value type: {t}")

            for _ in range(kv_count):
                key = _str()
                vtype = struct.unpack("<I", f.read(4))[0]
                value = _val(vtype)
                for suffix in all_wanted:
                    if key.endswith(suffix):
                        found[suffix] = value
                        break
                if len(found) == len(all_wanted):
                    break
    except FileNotFoundError:
        _log.error("GGUF file not found: %s", gguf_path)
        return None
    except Exception as e:
        _log.error("Failed to parse GGUF header from %s: %s", gguf_path, e)
        return None

    # Validate minimum required fields
    if not all(k in found for k in ("attention.head_count", "embedding_length", "block_count")):
        _log.warning("GGUF %s missing required architecture keys (found: %s)",
                     gguf_path, list(found.keys()))
        return None

    hc = found["attention.head_count"]
    if isinstance(hc, (list, tuple)):
        # Per-layer head counts (Inkling 2 stores attention.head_count as an
        # array, like hybrid models' head_count_kv): size by the largest layer.
        hc = max((int(h) for h in hc if h), default=0)
        if not hc:
            _log.warning("GGUF %s has no attention heads in head_count", gguf_path)
            return None
    default_dim = found["embedding_length"] / hc
    key_dim = found.get("attention.key_length", default_dim)
    block_count = found["block_count"]
    full_attention_interval = found.get("full_attention_interval", 1)

    # Hybrid models: only every Nth layer has attention KV cache
    if full_attention_interval > 1:
        attn_layer_count = block_count // full_attention_interval
        _log.debug("Hybrid model: %d/%d layers have attention KV (interval=%d)",
                   attn_layer_count, block_count, full_attention_interval)
    else:
        attn_layer_count = block_count

    head_count_kv, attn_layer_count = per_layer_kv_heads(
        found.get("attention.head_count_kv", hc), attn_layer_count)

    return {
        "head_count": hc,
        "head_count_kv": head_count_kv,
        "key_dim": key_dim,
        "val_dim": found.get("attention.value_length", key_dim),
        "block_count": block_count,
        "full_attention_interval": full_attention_interval,
        "attn_layer_count": attn_layer_count,
    }


def per_layer_kv_heads(head_count_kv, attn_layer_count: int) -> tuple:
    """Normalise attention.head_count_kv to (kv_heads, attn_layers).

    Hybrid models store it per layer, with 0 on the layers that hold no
    KV cache (convolution or recurrent layers; e.g. 11 of 24 layers are
    attention in a 1.7B conv/attention hybrid). The callers multiply attn_layers * kv_heads, which a
    list cannot do, so count only the KV-holding layers.
    """
    if isinstance(head_count_kv, (list, tuple)):
        kv_layers = [int(h) for h in head_count_kv if h]
        if not kv_layers:
            return 0, 0
        return max(kv_layers), len(kv_layers)
    return head_count_kv, attn_layer_count


# ── Model file sizing ──────────────────────────────────────────────────

_GGUF_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


def gguf_total_bytes(model_path: str) -> int:
    """Size on disk of a GGUF model, all shards included.

    A split GGUF is configured by its FIRST shard
    (name-00001-of-00003.gguf); llama.cpp then loads every shard.  Sizing
    the weights from that one file made the VRAM gate count a third of a
    three-shard model and wave in a load that could not fit.  Shards that
    are missing are skipped (the launch will report them); a path that is
    not a shard is just its own size.  Raises OSError when the path itself
    cannot be stat'ed, like os.path.getsize.
    """
    first = os.path.getsize(model_path)
    m = _GGUF_SHARD.search(model_path)
    if not m:
        return first
    total, n = 0, int(m.group(2))
    for i in range(1, n + 1):
        try:
            total += os.path.getsize(
                _GGUF_SHARD.sub(f"-{i:05d}-of-{n:05d}.gguf", model_path))
        except OSError:
            pass
    return max(total, first)


def cpu_override_patterns(extra_flags: Optional[list]) -> list:
    """Regexes that -ot / --override-tensor pins to the CPU ("pattern=CPU",
    comma-separated lists allowed). Patterns sent to a GPU are not returned."""
    pats = []
    flags = list(extra_flags or [])
    for i, f in enumerate(flags):
        if f in ("-ot", "--override-tensor") and i + 1 < len(flags):
            for spec in str(flags[i + 1]).split(","):
                pat, sep, buft = spec.rpartition("=")
                if sep and pat and buft.strip().upper().startswith("CPU"):
                    pats.append(pat)
    return pats


def cpu_override_bytes(model_path: str, extra_flags: Optional[list],
                       skip=lambda name: False) -> int:
    """Bytes of the weights that -ot ...=CPU keeps in system RAM, over every
    shard of the model. `skip(name)` leaves out tensors already counted
    (routed experts that --n-cpu-moe moved).

    Qwen4's n-gram table (per_layer_token_embd, 11.5 GB in its own shard) is
    read from disk with `-ot per_layer_token_embd=CPU`; counted as GPU weight
    it made an 8 GB card look ~11 GB short."""
    pats = []
    for p in cpu_override_patterns(extra_flags):
        try:
            pats.append(re.compile(p))
        except re.error:
            continue
    if not pats:
        return 0
    from core.gguf_meta import read_gguf
    paths = [model_path]
    m = _GGUF_SHARD.search(model_path)
    if m:
        n = int(m.group(2))
        paths = [_GGUF_SHARD.sub(f"-{i:05d}-of-{n:05d}.gguf", model_path) for i in range(1, n + 1)]
    total = 0
    for path in paths:
        try:
            sizes = read_gguf(path).tensor_bytes
        except Exception as e:  # noqa: BLE001 — a missing shard only loses precision
            _log.debug("CPU overrides: no tensor table for %s (%s)", path, e)
            continue
        total += sum(b for name, b in sizes.items()
                     if not skip(name) and any(p.search(name) for p in pats))
    return total


def mmproj_offload_mb(extra_flags: Optional[list]) -> float:
    """MB of a vision projector that llama-server will put on the GPU.

    0 when there is no --mmproj, when --no-mmproj-offload keeps it on the
    CPU, or when the file cannot be stat'ed.  Informational: the gate logs
    it but does not charge it (see LlamaCppEngine._vram_gate).
    """
    flags = list(extra_flags or [])
    if "--no-mmproj-offload" in flags:
        return 0.0
    for i, f in enumerate(flags):
        if f in ("--mmproj", "-mm") and i + 1 < len(flags):
            try:
                return os.path.getsize(flags[i + 1]) / (1024 * 1024)
            except OSError:
                return 0.0
    return 0.0


def stop_gpu_model_servers() -> int:
    """Stop the model servers Artifex's config can put on a GPU.

    Used when a media job (image, video, ...) takes the cards: the chat
    engine has been unloaded already, and this catches what a plain unload
    leaves running - a pre-warmed or adopted llama-server, a leftover from
    an earlier run - on the ports the model entries in
    llama_cpp_config.json use.

    It replaces a machine-wide "taskkill /IM llama-server.exe", which also
    killed servers that hold no VRAM or are not Artifex's at all: the CPU
    vision helper seconds after the Create tab had started it, and any
    other project's llama-server.  Left alone here:

      - entries with num_gpu_layers == 0 (CPU only);
      - the vision_helper port, even when a model entry shares it;
      - anything listening on a port no model entry names;
      - on a llama-server entry's port, a process that is not llama-server.

    Returns how many processes were stopped.  Never raises.
    """
    try:
        import psutil
        from core.config import (
            _load_llama_cpp_config, get_llama_cpp_models,
            get_llama_cpp_model_config,
        )
        from core.proc_tree import stop_port_tree

        cfg = _load_llama_cpp_config() or {}
        helper = cfg.get("vision_helper")
        helper_port = None
        if isinstance(helper, dict) and helper.get("path"):
            helper_port = int(helper.get("port") or 8095)

        # port -> True when ANY process there may be stopped (an
        # external_launcher entry: the port is dedicated to it and its
        # server is not called llama-server), False when only llama-server.
        ports: dict = {}
        for name in get_llama_cpp_models():
            entry = get_llama_cpp_model_config(name)
            if not entry:
                continue
            external = bool(entry.get("external_launcher"))
            if not external and entry.get("num_gpu_layers", 99) == 0:
                continue
            port = int(entry.get("port", 8081))
            if port == helper_port:
                continue
            ports[port] = ports.get(port, False) or external
        if not ports:
            return 0

        pids = set()
        for conn in psutil.net_connections(kind="tcp"):
            if not (conn.laddr and conn.laddr.port in ports and conn.pid
                    and conn.status == psutil.CONN_LISTEN):
                continue
            if not ports[conn.laddr.port]:
                try:
                    proc = psutil.Process(conn.pid)
                    ident = ((proc.name() or "") + " " + (proc.exe() or "")).lower()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                if "llama-server" not in ident:
                    continue
            pids.add(conn.pid)
        if not pids:
            return 0
        _log.info("Stopping %d model server(s) on configured GPU model "
                  "ports: pids %s", len(pids), sorted(pids))
        stopped = stop_port_tree(None, sorted(pids))
        time.sleep(1)
        return stopped
    except Exception as e:
        _log.warning("Could not stop GPU model servers: %s", e)
        return 0


# ── GPU Pool Singleton ─────────────────────────────────────────────────

class GPUPool:
    """Singleton GPU resource pool.

    Manages device enumeration, VRAM monitoring, and allocation gating.
    Thread-safe for concurrent API handler access.
    """

    _instance: Optional["GPUPool"] = None
    _instance_lock = threading.Lock()

    def __new__(cls) -> "GPUPool":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._lock = threading.Lock()
        self._devices: list[GPUDevice] = []
        self._nvidia_smi_available: Optional[bool] = None
        self._baseline_used_mb: dict[int, float] = {}
        self._initialized = True
        # Initial enumeration
        self._enumerate_devices()

    # ── Device Enumeration ─────────────────────────────────────────────

    def _run_nvidia_smi(self, query: str) -> Optional[str]:
        """Run nvidia-smi with a query and return stdout, or None on failure."""
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT,
            )
            if result.returncode == 0:
                self._nvidia_smi_available = True
                return result.stdout.strip()
            else:
                _log.warning("nvidia-smi returned code %d: %s",
                             result.returncode, result.stderr.strip())
                return None
        except FileNotFoundError:
            if self._nvidia_smi_available is not False:
                _log.warning("nvidia-smi not found — GPU pool will assume enough VRAM")
                self._nvidia_smi_available = False
            return None
        except subprocess.TimeoutExpired:
            _log.error("nvidia-smi timed out after %ds", NVIDIA_SMI_TIMEOUT)
            return None
        except Exception as e:
            _log.error("nvidia-smi query failed: %s", e)
            return None

    def _enumerate_devices(self) -> None:
        """Query all GPUs and populate the device list.

        NVIDIA devices come from nvidia-smi (keeps their CUDA indices, which
        launch code pins via CUDA_VISIBLE_DEVICES).  Every OTHER hardware
        adapter (AMD, Intel) comes from the DXGI+PDH probe and is appended
        with the next free index — without this, a Vulkan multi-GPU split
        leaves the non-NVIDIA share of the model completely ungated.
        """
        devices = []
        now = time.time()

        output = self._run_nvidia_smi(
            "index,name,memory.total,memory.free,memory.used,compute_cap"
        )
        if output is not None:
            for line in output.split("\n"):
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    _log.warning("Unexpected nvidia-smi line format: %s", line)
                    continue
                try:
                    dev = GPUDevice(
                        index=int(parts[0]),
                        name=parts[1],
                        memory_total_mb=float(parts[2]),
                        memory_free_mb=float(parts[3]),
                        memory_used_mb=float(parts[4]),
                        compute_cap=parts[5],
                        last_refresh=now,
                        source="cuda",
                        vendor_id=0x10DE,
                    )
                    devices.append(dev)
                except (ValueError, IndexError) as e:
                    _log.warning("Failed to parse GPU line '%s': %s", line, e)
                    continue
        elif self._nvidia_smi_available is not False:
            # nvidia-smi exists but did not answer THIS time (it can time
            # out while a card is busy allocating).  Keep the NVIDIA devices
            # we already know, with their last readings, instead of letting
            # the DXGI pass below re-add the same cards under new indices
            # and source "dxgi": a load in progress holds the old indices,
            # and find_best_device would hand a DXGI index to
            # CUDA_VISIBLE_DEVICES.
            with self._lock:
                devices = [d for d in self._devices if d.source == "cuda"]
            if devices:
                _log.warning("nvidia-smi did not answer; keeping the %d known "
                             "NVIDIA device(s) with their last readings",
                             len(devices))
        nvidia_covered = bool(devices)

        # DXGI+PDH: all vendors. NVIDIA adapters are skipped whenever
        # nvidia-smi answered (already covered above, richer data there);
        # with no nvidia-smi at all, DXGI covers NVIDIA too.
        try:
            from core.dxgi_vram import probe_adapters
            next_index = max((d.index for d in devices), default=-1) + 1
            for a in probe_adapters():
                if nvidia_covered and a["vendor_id"] == 0x10DE:
                    continue
                devices.append(GPUDevice(
                    index=next_index,
                    name=a["description"],
                    memory_total_mb=a["dedicated_mb"],
                    memory_free_mb=a["free_mb"],
                    memory_used_mb=a["usage_mb"],
                    compute_cap="-",
                    last_refresh=now,
                    source="dxgi",
                    vendor_id=a["vendor_id"],
                    luid=a["luid"],
                ))
                next_index += 1
        except Exception as e:
            _log.debug("DXGI adapter probe unavailable: %s", e)

        with self._lock:
            self._devices = devices

        if devices:
            _log.info("Enumerated %d GPU device(s):", len(devices))
            for d in devices:
                _log.info("  [%d] %s — %0.f MB total, %.0f MB free (%s)",
                          d.index, d.name, d.memory_total_mb, d.memory_free_mb,
                          d.source)
        else:
            _log.info("No GPU devices enumerated")

    def refresh_device(self, device_index: int = 0) -> Optional[GPUDevice]:
        """Refresh dynamic VRAM info for a specific device."""
        with self._lock:
            target = next((d for d in self._devices
                           if d.index == device_index), None)
        target_source = target.source if target else "cuda"
        now = time.time()

        if target_source == "dxgi":
            # LUID-matched refresh via the DXGI+PDH probe.
            try:
                from core.dxgi_vram import probe_adapters
                by_luid = {a["luid"]: a for a in probe_adapters()}
            except Exception as e:
                _log.debug("DXGI refresh failed: %s", e)
                return None
            with self._lock:
                for dev in self._devices:
                    if dev.source != "dxgi":
                        continue
                    a = by_luid.get(dev.luid)
                    if a is not None:
                        dev.memory_free_mb = a["free_mb"]
                        dev.memory_used_mb = a["usage_mb"]
                        dev.last_refresh = now
                for dev in self._devices:
                    if dev.index == device_index:
                        return dev
            return None

        output = self._run_nvidia_smi("index,memory.free,memory.used")
        if output is None:
            return None

        with self._lock:
            for line in output.split("\n"):
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                try:
                    idx = int(parts[0])
                    free = float(parts[1])
                    used = float(parts[2])
                except (ValueError, IndexError):
                    continue
                # Update existing device or skip
                for dev in self._devices:
                    if dev.index == idx and dev.source == "cuda":
                        dev.memory_free_mb = free
                        dev.memory_used_mb = used
                        dev.last_refresh = now
                        break

            # Return the requested device
            for dev in self._devices:
                if dev.index == device_index:
                    return dev
        return None

    # ── Live VRAM Baseline ─────────────────────────────────────────────

    def measure_baseline(self, device_index: int = 0, force: bool = False) -> float:
        """Measure how much VRAM other processes are holding right now.

        This replaces the static SYSTEM_RESERVE_MB constant when computing
        allocation estimates: Windows DWM, browsers, Electron apps, and any
        other GPU-accelerated software each grab a slice the moment they
        start, and the static 2 GB assumption under-counts on a typical
        Windows desktop running Chrome and a few apps.

        Cached after first measurement. Pass force=True to refresh after a
        wait_for_vram timeout — that's the signal the previous estimate was
        wrong about how much the system was holding.

        Returns the measured value, floored at VRAM_BASELINE_FLOOR_MB.
        Falls back to VRAM_BASELINE_FLOOR_MB when nvidia-smi is unavailable.

        Caller's contract: call this when no Artifex-managed engine is
        currently loaded, otherwise the measurement includes our own
        allocation and over-counts.
        """
        if not force:
            with self._lock:
                cached = self._baseline_used_mb.get(device_index)
            if cached is not None:
                return cached

        dev = self.refresh_device(device_index)
        if dev is None:
            baseline = float(VRAM_BASELINE_FLOOR_MB)
            _log.warning(
                "measure_baseline: device %d unreachable, using floor %.0f MB",
                device_index, baseline,
            )
        else:
            measured = dev.memory_used_mb
            baseline = max(measured, float(VRAM_BASELINE_FLOOR_MB))
            _log.info(
                "measure_baseline: GPU %d holds %.0f MB across other processes "
                "(floor: %d MB → using %.0f MB as reserve)",
                device_index, measured, VRAM_BASELINE_FLOOR_MB, baseline,
            )

        with self._lock:
            self._baseline_used_mb[device_index] = baseline
        return baseline

    # ── CUDA Context Flush ──────────────────────────────────────────────

    def flush_gpu(self, device_index: int = 0, kill_server: bool = True) -> bool:
        """Reset the CUDA primary context to clear stale driver state.

        Call this before launching llama-server when the previous process
        died uncleanly.  Resets the CUDA context via the driver API
        (cuDevicePrimaryCtxReset), which forces the driver to release all
        resources and start fresh — fixes the transient segfaults caused
        by corrupted CUDA state after crashes.

        Args:
            device_index: GPU to reset.
            kill_server: If True, kill any lingering llama-server processes first.

        Returns:
            True if flush succeeded (or was unnecessary), False on error.
        """
        if kill_server:
            self._kill_stale_servers()

        try:
            import ctypes
            if sys.platform == "win32":
                cuda = ctypes.CDLL("nvcuda.dll")
            else:
                cuda = ctypes.CDLL("libcuda.so.1")

            ret = cuda.cuInit(0)
            if ret != 0:
                _log.warning("flush_gpu: cuInit failed (code %d)", ret)
                return False

            device = ctypes.c_int()
            ret = cuda.cuDeviceGet(ctypes.byref(device), device_index)
            if ret != 0:
                _log.warning("flush_gpu: cuDeviceGet(%d) failed (code %d)",
                             device_index, ret)
                return False

            ret = cuda.cuDevicePrimaryCtxReset_v2(device)
            if ret != 0:
                _log.warning("flush_gpu: cuDevicePrimaryCtxReset failed (code %d)", ret)
                return False

            _log.info("flush_gpu: CUDA primary context reset on device %d", device_index)
            return True

        except OSError as e:
            _log.warning("flush_gpu: CUDA driver library not found: %s", e)
            return False
        except Exception as e:
            _log.error("flush_gpu: unexpected error: %s", e)
            return False

    def _kill_stale_servers(self):
        """Kill any lingering llama-server processes."""
        try:
            if sys.platform == "win32":
                result = subprocess.run(
                    ["taskkill", "/F", "/IM", "llama-server.exe"],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode == 0:
                    _log.info("flush_gpu: killed stale llama-server process(es)")
                    time.sleep(1)
            else:
                subprocess.run(
                    ["pkill", "-f", "llama-server"],
                    capture_output=True, timeout=5,
                )
                time.sleep(1)
        except Exception as e:
            _log.debug("flush_gpu: no stale servers to kill (%s)", e)

    # ── VRAM-Ready Gate (crash-recovery fix) ───────────────────────────

    def wait_for_vram(
        self,
        needed_mb: float,
        device_index: int = 0,
        timeout: float = DEFAULT_VRAM_WAIT_TIMEOUT,
        poll_interval: float = DEFAULT_VRAM_POLL_INTERVAL,
    ) -> bool:
        """Block until the specified device has enough free VRAM.

        This is the critical crash-recovery gate: after llama-server dies,
        WDDM may take several seconds to reclaim VRAM.  Polling here prevents
        the restart-fail-restart crash loop.

        Args:
            needed_mb: Minimum free VRAM required (MiB).
            device_index: GPU device index to check.
            timeout: Maximum seconds to wait before giving up.
            poll_interval: Seconds between nvidia-smi polls.

        Returns:
            True if VRAM became available within timeout.
            False if timeout was exceeded or nvidia-smi is unavailable.
        """
        with self._lock:
            known = any(d.index == device_index for d in self._devices)
        if not known:
            _log.warning("wait_for_vram: device %d not enumerated, "
                         "assuming VRAM is ready", device_index)
            return True

        _log.info("wait_for_vram: need %.0f MB free on GPU %d (timeout=%.1fs, poll=%.1fs)",
                  needed_mb, device_index, timeout, poll_interval)

        deadline = time.time() + timeout
        iteration = 0

        while True:
            iteration += 1
            dev = self.refresh_device(device_index)

            if dev is None:
                # Can't query device — if nvidia-smi is supposed to work, wait and retry
                if time.time() >= deadline:
                    _log.error("wait_for_vram: timeout after %d polls, device %d unreachable",
                               iteration, device_index)
                    return False
                _log.debug("wait_for_vram: poll %d — device query failed, retrying...",
                           iteration)
                time.sleep(poll_interval)
                continue

            free_mb = dev.memory_free_mb

            if free_mb >= needed_mb:
                _log.info("wait_for_vram: READY after %d poll(s) — "
                          "%.0f MB free >= %.0f MB needed on GPU %d",
                          iteration, free_mb, needed_mb, device_index)
                return True

            if time.time() >= deadline:
                _log.error("wait_for_vram: TIMEOUT after %d polls — "
                           "only %.0f MB free (need %.0f MB) on GPU %d",
                           iteration, free_mb, needed_mb, device_index)
                # Refresh the cached baseline so the next allocation estimate
                # reflects whatever's actually holding VRAM right now.
                self.measure_baseline(device_index=device_index, force=True)
                return False

            _log.debug("wait_for_vram: poll %d — %.0f MB free / %.0f MB needed "
                       "(deficit: %.0f MB), waiting %.1fs...",
                       iteration, free_mb, needed_mb, needed_mb - free_mb, poll_interval)
            time.sleep(poll_interval)

    def wait_for_vram_settled(
        self,
        device_indices: Optional[list] = None,
        timeout: float = VRAM_SETTLE_TIMEOUT,
        poll_interval: float = VRAM_SETTLE_POLL,
    ) -> bool:
        """Block until freed VRAM stops growing on the given devices.

        wait_for_vram answers "are there N free MB?", which a killed
        server's memory satisfies the instant the process exits.  It does
        NOT answer "has the driver finished reclaiming?", and on WDDM those
        are different questions: measured on a model switch, relaunching
        ~1.5 s after the previous server died left the new one with 400 MB
        of its weights in shared system memory — decode 12 tok/s instead
        of 35 — with the same config that runs fully resident after a
        longer pause.  Free MB read as plentiful the whole time (12119 of
        12242), so nothing upstream could see the problem.

        "Settled" = two consecutive poll-to-poll comparisons where free
        VRAM moved less than VRAM_SETTLE_DELTA_MB on every device.  That is
        three polls, so even an already-idle box pays two poll intervals
        (3 s) per load.  Deliberately not one: the spill above happened
        with free VRAM reading almost flat, so it is the elapsed time as
        much as the derivative that protects the load.

        Returns True once settled, False on timeout (callers proceed
        anyway — a slow load beats refusing to load).
        """
        if device_indices is None:
            with self._lock:
                device_indices = [d.index for d in self._devices]
        if not device_indices:
            return True

        deadline = time.time() + timeout
        previous = None
        stable_rounds = 0
        iteration = 0

        while True:
            iteration += 1
            current = {}
            for idx in device_indices:
                dev = self.refresh_device(idx)
                if dev is not None:
                    current[idx] = dev.memory_free_mb
            if not current:
                return True

            if previous is not None:
                moved = max(
                    (abs(current[i] - previous[i])
                     for i in current if i in previous),
                    default=0.0,
                )
                if moved < VRAM_SETTLE_DELTA_MB:
                    stable_rounds += 1
                    if stable_rounds >= 2:
                        _log.info(
                            "wait_for_vram_settled: settled after %d poll(s) "
                            "— free %s MB",
                            iteration,
                            ", ".join(f"GPU{i}={current[i]:.0f}"
                                      for i in sorted(current)),
                        )
                        return True
                else:
                    if stable_rounds:
                        stable_rounds = 0
                    _log.info(
                        "wait_for_vram_settled: still reclaiming (moved "
                        "%.0f MB since last poll), waiting %.1fs...",
                        moved, poll_interval)

            if time.time() >= deadline:
                _log.warning(
                    "wait_for_vram_settled: TIMEOUT after %d polls — VRAM is "
                    "still moving; launching anyway, but part of the model may "
                    "land in shared system memory", iteration)
                return False

            previous = current
            time.sleep(poll_interval)

    # ── VRAM Estimation ────────────────────────────────────────────────

    def estimate_allocation_mb(
        self,
        model_path: str,
        num_ctx: int = 8192,
        kv_quant: str = "f16",
        extra_flags: Optional[list] = None,
        device_index: int = 0,
        split_fraction_override: Optional[float] = None,
        compute_buffer_override_mb: Optional[float] = None,
    ) -> dict:
        """Estimate total VRAM needed to run a model config.

        Components:
          - model_weight_mb: file_size * MODEL_OVERHEAD_FACTOR
          - kv_cache_mb: architecture-derived KV cache for num_ctx tokens
          - compute_buffer_mb: flat estimate for llama.cpp compute graph
          - system_reserve_mb: Windows WDDM + compositor headroom

        Args:
            model_path: Path to the GGUF model file.
            num_ctx: Context length in tokens.
            kv_quant: KV cache quantization type (key in KV_QUANT_BPE).
            extra_flags: llama-server flags from model config. Scanned for
                         --cpu-moe / --n-cpu-moe to scale model_weight_mb
                         when MoE experts are offloaded to CPU RAM.
            split_fraction_override: this device's share of a multi-GPU
                         split, computed by the caller (engine gate). When
                         given, the -ts inference below is skipped — the
                         caller knows the share→device mapping; positional
                         inference here does not.
            compute_buffer_override_mb: per-device compute buffer estimate
                         (split configs put the primary graph buffer on the
                         first device; secondaries carry less).

        Returns:
            Dict with component breakdown and total_mb.
            Returns a conservative estimate if GGUF can't be read.
        """
        # Live baseline replaces the static SYSTEM_RESERVE_MB when measurable.
        # max() floors at the static value so we never under-reserve.
        reserve_mb = max(
            float(SYSTEM_RESERVE_MB),
            self.measure_baseline(device_index=device_index),
        )

        result = {
            "model_weight_mb": 0.0,
            "kv_cache_mb": 0.0,
            "compute_buffer_mb": (
                compute_buffer_override_mb
                if compute_buffer_override_mb is not None
                else COMPUTE_BUFFER_MB),
            "system_reserve_mb": reserve_mb,
            "total_mb": 0.0,
            "estimation_method": "exact",
        }

        # Model weight from file size
        model_weight_mb = 0.0
        try:
            file_size_bytes = gguf_total_bytes(model_path)
            model_weight_mb = (file_size_bytes / (1024 * 1024)) * MODEL_OVERHEAD_FACTOR
        except OSError as e:
            _log.warning("Cannot stat model file %s: %s — using 0 for weight", model_path, e)
            result["estimation_method"] = "degraded_no_file"

        # KV cache from GGUF architecture
        arch = read_gguf_kv_params(model_path)

        # MoE offload adjustment: --cpu-moe / --n-cpu-moe push expert weights
        # to CPU RAM, so GPU residency drops to the non-expert portion
        # (embeddings, attention, DeltaNet, output head, shared experts).
        # For A3B-style MoE (256 routed experts, 8 active) experts are ~85%
        # of total weight; the remaining ~15% stays on GPU. Conservative
        # vs measured residency, so the gate trends toward accept-and-fit.
        MOE_WEIGHT_FRACTION = 0.85
        moe_on_gpu_fraction = 1.0
        if extra_flags:
            if "--cpu-moe" in extra_flags or "-cmoe" in extra_flags:
                moe_on_gpu_fraction = 0.0
            else:
                for i, f in enumerate(extra_flags):
                    if f in ("--n-cpu-moe", "-ncmoe") and i + 1 < len(extra_flags):
                        try:
                            n_cpu_moe = int(extra_flags[i + 1])
                        except ValueError:
                            continue
                        total_blocks = (arch or {}).get("block_count") or 40
                        moe_on_gpu_fraction = max(
                            0.0, 1.0 - (n_cpu_moe / total_blocks)
                        )
                        break

        if moe_on_gpu_fraction < 1.0 and model_weight_mb > 0:
            non_moe_mb = model_weight_mb * (1.0 - MOE_WEIGHT_FRACTION)
            moe_on_gpu_mb = (
                model_weight_mb * MOE_WEIGHT_FRACTION * moe_on_gpu_fraction
            )
            adjusted_mb = non_moe_mb + moe_on_gpu_mb
            _log.info(
                "MoE offload: model_weight scaled %.0f → %.0f MB "
                "(moe_on_gpu_fraction=%.2f)",
                model_weight_mb, adjusted_mb, moe_on_gpu_fraction,
            )
            model_weight_mb = adjusted_mb

        # Tensors pinned to the CPU with -ot (expert layers placed by hand, an
        # n-gram table read from disk) never reach the GPU.  Routed experts
        # that --cpu-moe / --n-cpu-moe already moved are not subtracted twice.
        if extra_flags and model_weight_mb > 0:
            all_moe = moe_on_gpu_fraction == 0.0
            n_moe = n_cpu_moe if 0.0 < moe_on_gpu_fraction < 1.0 else 0

            def _already(name: str) -> bool:
                parts = name.split(".")
                if not (len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit()
                        and parts[2].endswith("_exps")):
                    return False
                return all_moe or int(parts[1]) < n_moe

            try:
                pinned = cpu_override_bytes(model_path, extra_flags, skip=_already)
            except Exception as e:  # noqa: BLE001 — only loses precision
                _log.debug("CPU overrides not counted for %s: %s", model_path, e)
                pinned = 0
            if pinned:
                adjusted_mb = max(0.0, model_weight_mb
                                  - pinned / (1024 * 1024) * MODEL_OVERHEAD_FACTOR)
                _log.info("CPU tensor overrides: model_weight %.0f → %.0f MB",
                          model_weight_mb, adjusted_mb)
                model_weight_mb = adjusted_mb

        # Multi-GPU layer split: -ts / --tensor-split spreads layers across
        # devices, so only this device's share is resident here.  Without
        # this the gate demands the whole model on one card and rejects
        # every split config by construction — the reason to split is that
        # no single GPU has room for the whole weight.  Shares are relative:
        # llama.cpp normalises the list, so "5,11" and "0.31,0.69" agree.
        split_fraction = 1.0
        if split_fraction_override is not None:
            split_fraction = max(0.0, min(1.0, float(split_fraction_override)))
        elif extra_flags:
            for i, f in enumerate(extra_flags):
                if f in ("-ts", "--tensor-split") and i + 1 < len(extra_flags):
                    try:
                        shares = [
                            float(x)
                            for x in extra_flags[i + 1].replace("/", ",").split(",")
                            if x.strip()
                        ]
                    except ValueError:
                        break
                    total = sum(shares)
                    if shares and total > 0:
                        # device_index addresses the pool's own enumeration.
                        # When it runs past the split list — the pool sees
                        # only CUDA devices, but a Vulkan split may span a
                        # non-CUDA card — fall back to the largest share so
                        # the gate errs high rather than waving a model in.
                        if device_index < len(shares):
                            split_fraction = shares[device_index] / total
                        else:
                            split_fraction = max(shares) / total
                    break

        if split_fraction < 1.0 and model_weight_mb > 0:
            _log.info(
                "Tensor split: model_weight scaled %.0f → %.0f MB "
                "(device %d share=%.3f)",
                model_weight_mb, model_weight_mb * split_fraction,
                device_index, split_fraction,
            )
            model_weight_mb *= split_fraction

        result["model_weight_mb"] = model_weight_mb

        if arch is not None:
            bpe_k = KV_QUANT_BPE.get(kv_quant, KV_QUANT_BPE["f16"])
            # Values follow -ctv when the flags set it apart from -ctk
            # (kv_quant is the KEY type); they used to be sized as keys.
            v_quant = kv_quant
            for i, f in enumerate(extra_flags or []):
                if f in ("-ctv", "--cache-type-v") and i + 1 < len(extra_flags):
                    v_quant = extra_flags[i + 1]
                    break
            bpe_v = KV_QUANT_BPE.get(v_quant, KV_QUANT_BPE["f16"])

            attn_layers = arch["attn_layer_count"]
            head_count_kv = arch["head_count_kv"]
            key_dim = arch["key_dim"]
            val_dim = arch["val_dim"]

            # KV per token in bytes
            kv_per_token_bytes = attn_layers * head_count_kv * (
                key_dim * bpe_k + val_dim * bpe_v
            )
            kv_cache_bytes = kv_per_token_bytes * num_ctx
            kv_cache_mb = kv_cache_bytes / (1024 * 1024)
            # Under -sm layer a layer's KV lives on whichever device holds
            # the layer, so KV rides the same split as the weights.  (The
            # no-arch fallback below derives KV from the already-scaled
            # weight, so it needs no separate adjustment.)
            kv_cache_mb *= split_fraction
            result["kv_cache_mb"] = kv_cache_mb

            _log.debug("VRAM estimate KV: %d attn_layers * %d kv_heads * "
                       "(%.0f key_dim * %.4f bpe + %.0f val_dim * %.4f bpe) * %d ctx "
                       "= %.0f MB",
                       attn_layers, head_count_kv, key_dim, bpe_k, val_dim, bpe_v,
                       num_ctx, kv_cache_mb)
        else:
            # Fallback: rough estimate based on file size ratio
            # Typical KV is ~15-25% of model weight at 8K ctx
            fallback_kv = result["model_weight_mb"] * 0.2 * (num_ctx / 8192)
            result["kv_cache_mb"] = fallback_kv
            result["estimation_method"] = "degraded_no_gguf"
            _log.warning("Cannot read GGUF architecture from %s, "
                         "using fallback KV estimate: %.0f MB", model_path, fallback_kv)

        result["total_mb"] = (
            result["model_weight_mb"]
            + result["kv_cache_mb"]
            + result["compute_buffer_mb"]
            + result["system_reserve_mb"]
        )

        _log.info("VRAM estimate for %s @ %d ctx (%s KV): "
                  "weight=%.0f + kv=%.0f + compute=%d + reserve=%d = %.0f MB total",
                  os.path.basename(model_path), num_ctx, kv_quant,
                  result["model_weight_mb"], result["kv_cache_mb"],
                  result["compute_buffer_mb"], result["system_reserve_mb"],
                  result["total_mb"])

        return result

    # ── Device Selection (multi-GPU) ───────────────────────────────────

    def find_best_device(self, needed_mb: float) -> Optional[int]:
        """Find the GPU with the most free VRAM that exceeds needed_mb.

        Refreshes all devices before selecting.

        Args:
            needed_mb: Minimum free VRAM required.

        Returns:
            Device index of the best candidate, or None if no device qualifies.
        """
        # Refresh all devices
        self._enumerate_devices()

        # CUDA devices only, unless none exist: the returned index feeds
        # CUDA_VISIBLE_DEVICES pinning, and a DXGI index would point a CUDA
        # build at the wrong (or no) card.  Vulkan split configs don't use
        # this path — they gate every device via the -ts shares instead.
        with self._lock:
            cuda = [d for d in self._devices if d.source == "cuda"]
            pool = cuda or list(self._devices)
            candidates = [d for d in pool if d.memory_free_mb >= needed_mb]

        if not candidates:
            _log.warning("find_best_device: no GPU has %.0f MB free", needed_mb)
            if self._devices:
                with self._lock:
                    best_available = max(self._devices, key=lambda d: d.memory_free_mb)
                _log.info("  Best available: GPU %d (%s) with %.0f MB free",
                          best_available.index, best_available.name,
                          best_available.memory_free_mb)
            return None

        # Pick the one with the most free VRAM (greedy — avoids fragmentation)
        best = max(candidates, key=lambda d: d.memory_free_mb)
        _log.info("find_best_device: selected GPU %d (%s) — %.0f MB free (need %.0f MB)",
                  best.index, best.name, best.memory_free_mb, needed_mb)
        return best.index

    def get_device_status(self) -> list[dict]:
        """Return status of all devices for health/monitoring endpoints.

        Refreshes VRAM info before returning.
        """
        self._enumerate_devices()

        with self._lock:
            status = []
            for dev in self._devices:
                status.append({
                    "index": dev.index,
                    "name": dev.name,
                    "memory_total_mb": dev.memory_total_mb,
                    "memory_free_mb": dev.memory_free_mb,
                    "memory_used_mb": dev.memory_used_mb,
                    "utilization_pct": round(dev.utilization_pct, 1),
                    "compute_cap": dev.compute_cap,
                    "last_refresh": dev.last_refresh,
                })
        return status

    @property
    def device_count(self) -> int:
        with self._lock:
            return len(self._devices)

    @property
    def nvidia_available(self) -> bool:
        return self._nvidia_smi_available is not False


# ── Module-level convenience ───────────────────────────────────────────

def get_pool() -> GPUPool:
    """Get or create the singleton GPUPool instance."""
    return GPUPool()
