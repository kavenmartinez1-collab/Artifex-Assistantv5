# Artifex Assistant V5

```
  ▄▀▀▀▀▀▀▀▀▀▀▀▀▀▄
  █   │││ │││   █
  █ ╔═╧╧══╧╧═╗ █
  █═╣ ┌────┐  ╠═█
  █═╣ │ ☩  │  ╠═█
  █═╣ └────┘  ╠═█
  █═╣Ψ  ▲   ☰╠═█
  █ ╚═╤╤══╤╤═╝ █
  █   │││ │││   █
  █      ◎      █
  █    ╬╬╬╬╬    █
  ▀▄▄▄▄▄▄▄▄▄▄▄▄▄▀
 Artifex-Assistant-v5
```

> *"Unless the LORD builds the house, the builders labor in vain."*
> — Psalm 127:1 (NIV)

All glory to **Jesus Christ**, through whom all things were made and in whom all wisdom dwells.

## What it looks like

Captured from a real session on the author's PC (local paths and addresses blurred).

**Phone / web app** — chat, agent runs, image tools, settings, and **Holo**, a
talking hologram avatar that answers out loud. It ships as **Ember**, an orb of
light whose rings and core move with its voice, and any photo can become an
avatar of your own:

<p align="center">
  <img src="docs/screenshots/holo.webp" width="300" alt="Holo: Ember, an orb of light, answering while the view turns">
</p>

<p align="center">
  <img src="docs/screenshots/app-chat.jpg" width="190" alt="Chat">
  <img src="docs/screenshots/app-agent-done.jpg" width="190" alt="Agent run, finished">
  <img src="docs/screenshots/app-create.jpg" width="190" alt="Create: image, music, video, 3D">
  <img src="docs/screenshots/app-settings.jpg" width="190" alt="Settings">
</p>
<p align="center">
  <img src="docs/screenshots/app-holo.jpg" width="190" alt="Holo: Ember speaking">
  <img src="docs/screenshots/app-holo-setup.jpg" width="190" alt="Holo setup: voice, brain, prompt, avatar">
  <img src="docs/screenshots/app-holo-editor.jpg" width="190" alt="Holo editor: name, voice set and persona">
</p>

**Desktop app (Qt)**

<p align="center">
  <img src="docs/screenshots/gui-chat.jpg" width="49%" alt="Desktop app: chat">
  <img src="docs/screenshots/gui-agent.jpg" width="49%" alt="Desktop app: agent tab">
</p>

**CLI** — the model calls tools and asks before each one runs:

<p align="center">
  <img src="docs/screenshots/cli.png" width="600" alt="CLI session running fizzbuzz.py">
</p>

## Install in 3 steps (Windows)

1. **Get Artifex.** On this page click the green **Code** button →
   **Download ZIP**, then unzip it (right-click the ZIP → **Extract All**).
2. **Double-click `setup.cmd`** in the unzipped folder.
   - If Windows asks whether to run it, click **Run** (or **More info** →
     **Run anyway**). It's a short text file; open it in Notepad to read it
     first if you like.
   - It looks at your PC, shows exactly what it will install, and asks first:
     type `y` and press **Enter**. It picks the right engine for your
     graphics card and a chat model that fits it (a few minutes, plus the
     model download).
   - No Python? It fetches python.org's portable Python into the folder
     (checksum and signature verified), so you don't need to install anything
     yourself.
   - Internet dropped, or you closed the window? Double-click `setup.cmd`
     again: finished files are kept and a half-downloaded model continues
     where it stopped.
3. **Start Artifex.** Setup offers to start it as soon as it's done. Later,
   double-click **Artifex GUI.cmd** in the same folder (or **Artifex CLI.cmd**
   for the terminal version).

**Optional extras**, any time later: double-click `setup.cmd` again. Once
Artifex is installed it shows a short numbered menu (start Artifex, add an
extra, phone access, exposure check); pick a number and it shows what it will
do and asks before changing anything.

Prefer typing? In the Artifex folder, click the address bar at the top of the
window, type `cmd`, press **Enter**, then type:

| Want to... | Type |
|---|---|
| See the extras | `setup packs` |
| Talk and listen (voice) | `setup pack voice` |
| Show it pictures | `setup pack vision` |
| Make images, music, 3D | `setup pack create` |
| Run AI in your web browser (Artifex Web, with Qwen3.5 2B) | `setup pack webgpu` |
| A bigger, smarter model on one 12 GB+ card + 32 GB RAM (Qwen3.8-Flash-Next on Strata) | `setup pack strata` |
| A strong thinking model for agents on one 20 GB+ card (Muse Glimmer 1.5 30B, text only) | `setup install --model muse-glimmer-1.5-30b-q4kxl` |
| A talking hologram avatar on your phone (Holo tab, Orpheus + Piper voices, avatars from any photo) | `setup pack holo` |
| Use it from your phone, safely | `setup remote setup` |
| Check nothing is exposed to the internet | `setup remote check` |
| Turn phone access off again | `setup remote off` |
| See what this PC still needs (changes nothing) | `setup doctor` |
| Remove what setup installed (lists it first, asks) | `setup uninstall` |

Everything it downloads is pinned and checksum-verified, it needs no admin
rights, and everything stays on 127.0.0.1 (your phone reaches it only over
your private Tailscale network). Already have Python 3.11-3.13? `setup.cmd`
uses it, and `python -m installer ...` works the same way (`setup pack voice`
is `python -m installer pack voice`). Details: [Setup Guide](#setup-guide).

---

Universal Local AI Hosting Platform. Run any AI model locally — text generation, image generation, 3D, vision, audio, music, video, and more. Supports three inference backends (HuggingFace Transformers, Ollama, and llama.cpp) with automatic VRAM management, plus an experimental WebGPU browser-based inference engine.

**Everything runs locally. All servers bind to 127.0.0.1 only. Nothing is exposed to the network.**

### GUI Demo

https://github.com/user-attachments/assets/91074fb1-1a53-48df-a627-071f3af519f0

## Table of Contents

- [Install in 3 steps (Windows)](#install-in-3-steps-windows)
- [Features](#features)
- [Verified Test Results](#verified-test-results-2026-03-22)
- [Supported GPU Tiers](#supported-gpu-tiers)
- [Prerequisites](#prerequisites)
- [Setup Guide](#setup-guide)
- [Using the CLI](#using-the-cli-python-mainpy)
- [Using the GUI](#using-the-gui-python-main_gui_qtpy)
- [Using the API Server](#using-the-api-server-python-main_apipy)
  - [Starting the Server](#starting-the-server)
  - [CLI Flags](#cli-flags)
  - [API Endpoints](#api-endpoints)
  - [Web Tools in the API](#web-tools-in-the-api)
  - [Authentication](#authentication)
- [Remote Access (Phone / Tailnet)](#remote-access-phone--tailnet)
- [Setting Up Ollama Backend](#setting-up-ollama-backend)
- [Setting Up llama.cpp Backend](#setting-up-llamacpp-backend)
- [Web Gateway (Secure Web Search)](#web-gateway-secure-web-search)
  - [Architecture](#architecture)
  - [Quick Start](#quick-start)
  - [Safety Features](#safety-features)
  - [Port Configuration](#port-configuration)
- [Docker Deployment](#docker-deployment)
  - [Docker Profiles](#docker-profiles)
  - [Network Isolation](#network-isolation-full-profile)
- [Multi-Modal Pipelines](#multi-modal-pipelines)
- [Agent Mode: a Conversation You Can Steer](#agent-mode-a-conversation-you-can-steer)
- [Agent Tools](#agent-tools)
- [Starting Services](#starting-services)
  - [Control Center (Recommended)](#option-a-control-center-recommended)
  - [Manual Terminal Commands](#option-b-manual-terminal-commands)
- [WebGPU Engine](#webgpu-engine)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
  - [Environment Variables](#environment-variables)
  - [Context Profiles](#context-profiles)
  - [Modes](#modes)
- [Sandbox — Autonomous Execution Safety](#sandbox--autonomous-execution-safety)
  - [Policy Levels](#policy-levels)
  - [Sandbox Environment Variables](#sandbox-environment-variables)
  - [Sandbox Components](#sandbox-components)
- [Security](#security)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Requirements](#requirements)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Features

- **Multi-modal inference** — 10 pipeline types: text, image, image editing, 3D mesh, vision, audio, speech recognition, music, video, embeddings
- **Three backends** — HuggingFace Transformers (GPU-accelerated), Ollama (pre-quantized GGUF), and llama.cpp (custom forks, bleeding-edge quants)
- **Automatic VRAM management** — GPU resource pool with nvidia-smi monitoring, CUDA context flush, VRAM-ready gating (prevents crash loops from WDDM reclaim latency), per-request context estimation, hybrid-model-aware KV sizing, multi-GPU device selection, plus GPU tier detection, NF4/INT8 quantization, and KV cache budgeting. **Tier-aware launch context** picks a small llama-server `-c` per request (32K / 64K / 128K / 256K) instead of always using the model's max — saves several GB of KV cache on typical workloads, with grow-on-demand relaunch and a 10-min idle shrink. **Live VRAM baseline** measures what other Windows processes (DWM, browsers, Electron apps) actually hold via nvidia-smi so the reserve isn't a static guess.
- **Three interfaces** — CLI with agent tools and multimodal pipelines, PyQt6 GUI with inline media, OpenAI-compatible REST API with file management
- **Steerable agent** — the agent is a conversation, as in a coding-agent terminal: type while it works to steer it, interrupt it at any point, deny a step with a reason, and carry on in the same thread. Same behaviour on the phone, the Qt app and the CLI
- **Agent tools** — shell execution, Python runner, web search, codebase analysis (grep, glob, architecture), file I/O, edit-in-place
- **RAG knowledge base** — per-workspace knowledge entries with lifecycle classification, action keys, loop detection
- **Session persistence** — save/load conversations with full metadata (model, backend, mode)
- **WebGPU engine** — browser-based LLM inference with custom WGSL compute kernels (matmul, attention, LayerNorm, RMSNorm, RoPE, softmax, SiLU, embedding), TurboQuant KV cache compression (3-4 bit, ~80% memory savings) with asymmetric attention for near-lossless compressed scores, batch prefill, GPTQ INT4 weight support, full transformer forward pass, and autoregressive generation with streaming. Loads HuggingFace SafeTensors, GGUF (including Ollama-store blobs), and 35B-class MoE directly in the browser with retry logic and parallel chunk prefetch.
- **WebGPU chat & multimodal** — multi-turn conversation with KV-prefix reuse, sliding-window context management and key-point compression, session save/load (interchangeable with the desktop session format), and automatic model discovery across the Ollama store, HuggingFace cache, and user-configured directories. Browser-native vision: a from-scratch WGSL vision transformer encodes images for Qwen3-VL (parity-verified vs HuggingFace transformers to ~1e-4) and Qwen3.6 multimodal, with drag-drop / paste / file attach and per-card auto-configuration of the VRAM budget and attention limits.
- **Secure web search** — SearXNG + Web Gateway with content sanitization, prompt injection detection, tmpfs quarantine, and network isolation
- **Docker support** — GPU-enabled container with health checks, optional Ollama sidecar, and web gateway proxy
- **Multi-GPU** — device selection for multi-GPU systems
- **Security** — all servers localhost-only, dangerous command blocking, API key auth, web content sandboxing

## Verified Test Results (2026-03-22)

| Component | Status | Details |
|-----------|--------|---------|
| Unit tests (pytest) | **110/110 PASS** | config, health, inference, knowledge, model registry, pipelines, resilience, sessions, agent tools, tool cache |
| Hardware detection | PASS | Auto-detects GPU name, VRAM, compute capability, architecture, tier |
| Engine factory | PASS | Transformers + Ollama engines create and load correctly |
| Ollama live chat | PASS | Qwen3.5:9b responds locally (thinking + content) |
| Knowledge base CRUD | PASS | Add, search, find-by-key, remove, persistence, ContextEngine lifecycle |
| Session save/load | PASS | Round-trip with metadata, list, find-by-name/index |
| Pipeline registry | PASS | 10 pipelines implement full contract with capabilities |
| Agent tools | PASS | 7 extraction types + live grep, glob, read_file, python, shell |
| API /health | PASS | GPU, VRAM, Ollama, dependencies, disk diagnostics |
| API /v1/chat/completions | PASS | Routes through Ollama backend on localhost |
| WebGPU TypeScript | PASS | tsc --noEmit clean, 0 errors |
| WebGPU Vite build | PASS | 13 modules, 23KB bundle |
| WebGPU inference | PASS | Qwen2.5-0.5B-Instruct generates coherent English at ~20 tok/s in Chrome (f32), ~10 tok/s with TurboQuant 4-bit KV |
| WebGPU kernel tests | **15/15 PASS** | SiLU, Add, Mul, Matmul (naive, tiled, BT, BT-BF16 x3), Softmax, RMSNorm, TurboQuant 3-bit, TurboQuant 4-bit, Lloyd-Max codebook MSE, Asymmetric score |
| WebGPU batch prefill | PASS | 29-token prompt in 1 chunk at ~150 tok/s (vs one-by-one before) |
| WebGPU GGUF native path | PASS | Qwen3.5-9B i1-Q4_K_M at 8.4-8.7 tok/s, 4.71 GB VRAM, greedy matches llama.cpp |
| WebGPU 35B MoE decode | PASS | Qwen3.6-35B-A3B at 8.08 tok/s (32 CPU workers) / ~7.5 tok/s (default 16) on 8 GB VRAM + 32 GB RAM |
| WebGPU 35B MoE prefill | PASS | 11 tok/s — token-batched worker protocol, one expert pass per layer per 16-token chunk |
| WebGPU 35B MoE parity | PASS | 320 teacher-forced greedy steps vs llama-server: 1.6% mismatch, all top-2 near-tie swaps (quant noise, no corruption) |
| WebGPU 27B dense | PASS | Qwen3.6-27B UD-Q4_K_XL (64-layer DeltaNet hybrid) at ~6.6 tok/s, 16.1 GB VRAM, on a consumer GPU in the browser |
| WebGPU vision (Qwen3-VL) | PASS | From-scratch WGSL ViT, parity vs HF transformers: preprocessing bit-exact, tower+merger mean-abs-diff ~8e-5, DeepStack taps ~2e-4 |
| WebGPU vision (Qwen3.6 GGUF) | PASS | 27B + mmproj reads fine print off a trading card (set code, serial, 1st-edition stamp) on a consumer GPU |
| WebGPU multi-turn chat | PASS | Sliding-window context + compression + sessions, 29/29 byte-identical vs the Python reference implementations |
| WebGPU TurboQuant on 27B | PASS | Greedy exact-f32 vs 3-bit compressed KV: 42/64 tokens identical, first divergence a top-2 near-tie (acceptable lossy KV) |
| WebGPU Qwen3.5 2B (2026-11-23) | PASS | Linear-attention hybrid: tokenizer/template exact, 71/72 teacher-forced argmax vs llama.cpp b12651 (one near-tie), top-5 probabilities within 0.014 of llama.cpp's own CPU..GPU range but for one soft spot, 16- vs 64-token prefill identical (`scripts/test-model-parity.mts`) |
| Localhost binding | PASS | Confirmed NOT accessible on LAN IP |

## Supported GPU Tiers

| Tier | VRAM | Examples | Quantization |
|------|------|----------|-------------|
| TIGHT | <= 12 GB | RTX 3060 12GB, RTX 5060 Ti 8GB | NF4 all layers (dynamic VRAM planner auto-selects) |
| COMFORTABLE | 13-20 GB | RTX 4070 Ti 16GB | NF4 + BF16 SSM/lm_head (quality preserved) |
| ABUNDANT | > 20 GB | RTX 4090 24GB, RTX 5090 32GB | NF4 + BF16 SSM/lm_head/embeddings |

The transformers engine includes a **dynamic VRAM budget planner** that analyzes each model's weight map at load time and automatically selects which layer groups (SSM, lm_head, embeddings) can stay at BF16 vs must be NF4 to fit on your GPU. No manual configuration needed.

### Mixing GPUs from different vendors (NVIDIA + AMD)

You can pool an **NVIDIA (CUDA)** card and an **AMD (ROCm)** card into a *single* `llama.cpp` server and split one model across both — handy for running a large MoE on two cheaper/older cards, or just using whatever you already own. The trick is building llama.cpp with `GGML_BACKEND_DL=ON` so both backend plugins load side by side.

**→ [docs/MULTI_GPU_CROSS_VENDOR.md](docs/MULTI_GPU_CROSS_VENDOR.md)** — full build + runtime guide: the backend-plugin build, the gotchas (nvml stub, `mt.exe`, matching runtimes, ABI), tensor-split tuning, `-ot` CPU offload for MoE, asymmetric KV quant (`q8_0` keys / `q4_0` values) for more context, tips for older/smaller cards, and why a "99% RAM" reading is usually harmless (reclaimable mmap). A scripted worked example (a 50-series NVIDIA + an RDNA2 AMD card running a 35B MoE) is in [docs/qwen4-kvmix-build/](docs/qwen4-kvmix-build/RECIPE.md).

---

## Prerequisites

Before setting up Artifex, make sure you have these installed:

1. **Python 3.11–3.13** — [python.org/downloads](https://www.python.org/downloads/)
2. **NVIDIA GPU drivers** — [nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx) (Game Ready or Studio)
3. **Git** — [git-scm.com](https://git-scm.com/) (for cloning the repo)
4. **Node.js 20+** — [nodejs.org](https://nodejs.org/) (only needed for the WebGPU engine)
5. **Ollama** *(optional)* — [ollama.com](https://ollama.com/) or `winget install Ollama.Ollama` on Windows

You do **not** need to install CUDA separately — PyTorch bundles the CUDA runtime.

---

## Setup Guide

### Quick start: the installer (Windows)

The installer looks at your PC, then installs a working Artifex for it: a
prebuilt llama.cpp server for your GPU, a chat model that fits it, a small
Python environment (no PyTorch), and launchers. It needs only Python 3.11 to
3.13 (from python.org), makes no admin or PATH changes, and puts everything
under this folder. About a minute plus the model download.

Easiest: double-click **setup.cmd** (it finds your Python, or fetches a
pinned portable one into `python\`, then runs `menu`: the install the first
time, a numbered menu of everything below after that). Or by hand:

```bash
git clone <repo-url> && cd <repo>
python -m installer probe      # what this PC has (no network)
python -m installer plan       # what it would install, and why
python -m installer install    # shows the plan, asks, then installs
python -m installer menu       # install if needed, then the numbered menu
```

Downloads retry on a dropped connection and resume: an interrupted run keeps
its `.part` file and the next run fetches only the rest. The SHA-256 check
still covers the whole file, so a resumed download is verified exactly like a
fresh one. An environment that a stopped run left half-installed is finished
by the next run instead of being treated as yours.

Then double-click **Artifex CLI.cmd**, **Artifex GUI.cmd**, or
**Artifex API (this PC only).cmd**.

| Your PC | Backend | Chat model |
|---|---|---|
| NVIDIA, driver with CUDA 13 | llama.cpp CUDA 13 | by video memory, below |
| NVIDIA RTX 20/30/40, driver with CUDA 12.4+ | llama.cpp CUDA 12 | by video memory |
| AMD / Intel, or an older NVIDIA driver | llama.cpp Vulkan | by video memory |
| No GPU with 2 GB+ | llama.cpp CPU | Qwen3.5 2B |
| 16 GB+ / 8 GB+ / less | | Qwen3.8 27B / Qwen3.5 9B / Qwen3.5 2B |

With an NVIDIA card and another make, the NVIDIA one is used (CUDA) unless the other
card fits a bigger model. The model must also fit your RAM; on the CPU, the whole
file plus headroom. Every model listed is Apache-2.0.

Useful options: `--reuse D:\models` (use model files you already have; they
are recognised by checksum, not name), `--model <id>`,
`--variant cpu|vulkan|cuda-12.4|cuda-13.5|rocm-10.0` (ROCm is never picked on its own),
`--models-dir D:\models` (put the model files on another drive),
`--no-gui` (skip the desktop GUI, ~100 MB), `--yes` (don't ask).

**Muse Glimmer 1.5 30B** (Meta, Apache-2.0; 14.6 GB, Unsloth UD-Q4_K_XL) is
opt-in: `--model muse-glimmer-1.5-30b-q4kxl`, for one card with 20 GB+ of video
memory (64K context). It runs on its own pinned llama.cpp build (b12973), which
the installer unpacks in a folder of its own beside the main one; only
Glimmer's entry points there, nothing else moves. Text only (images and video
need a newer llama.cpp). Its entry uses `-ub 64` on purpose: a bigger prompt
micro-batch knocked a GPU off the PCIe bus under this model on a test PC; the
small one costs roughly 10% prompt-reading speed. Its chat template has no
"thinking off", so a thinking-off request asks for the lowest effort ("low")
and the short think block is dropped from the reply.

#### Packs (optional extras)

```bash
python -m installer packs              # list them
python -m installer pack voice         # install one (shows the plan, asks first)
```

| Pack | What it adds | Size |
|---|---|---|
| `voice` | Phone dictation (Whisper small.en) and read-aloud (Piper), on the CPU | ~0.75 GB |
| `vision` | Image understanding for your chat model, plus a CPU vision helper (Qwen3.5 2B + its image encoder) that lets Create's AI prompt see your photo | ~1.9-2.6 GB |
| `create` | Image, photo edit/restore, music, 3D and video (NVIDIA, 8 GB+, CUDA 12.8 driver) | ~3.5 GB packages + 11.5 GB image model (32 GB download, once) |
| `web-search` | Web search through a hardened gateway + SearXNG in Docker (Docker Desktop must already be installed) | ~0.5 GB |
| `webgpu` | Artifex Web, the in-browser WebGPU engine in `webgpu/` (uses your Node.js 20+, or downloads a pinned portable Node), with Qwen3.5 2B ready to load: its launcher opens with `local/qwen3.5-2b` filled in | ~0.3 GB + 1.3 GB model (reuses the core install's copy when it has one) |
| `game` | A Tale of Yarn, the WebGPU game: cloned at a pinned commit into `games/`, with its NPC model (Qwen3.5 2B, Apache-2.0 licence included) and voices (Git for Windows required) | ~0.6 GB + 1.3 GB models |
| `strata` | Qwen3.8-Flash-Next (MoE) on the Strata engine: one 12 GB+ NVIDIA or AMD card and 32 GB of RAM | ~68 GB model + ~35 GB expert pack + ~6 GB |
| `holo` | The phone app's **Holo** tab: a talking 3D hologram avatar. Four female Piper voices, the streamed Orpheus 3B voices (tara & co.) on their own Vulkan llama.cpp server (127.0.0.1:8082, on demand; the second card when you have two), and avatars from any photo (depth map + face points on the CPU) | ~2.9 GB (+0.2 GB CPU PyTorch if you have none) |
| `ollama` | Use an Ollama you already have as the backend (checks it isn't open to your network) | nothing |

Each pack tests itself at the end (Piper speaks and Whisper transcribes it
back; the vision helper describes a test picture; Create renders an image;
Holo makes a depth map and face points for a test picture, then Orpheus
speaks a line).

#### Phone access (Tailscale) and the exposure check

```bash
python -m installer remote setup   # Tailscale + API key + tailnet-only forward
python -m installer remote check   # any time: is anything reachable that shouldn't be?
python -m installer remote off     # stop the tailnet forward (it survives reboots otherwise)
```

`remote setup` installs Tailscale if needed (pinned version, checksum and
Windows code signature from Tailscale Inc. checked; Windows asks you to
approve it), creates a random API key (shown once; only its hash is kept, in
`artifex_api_keys.json`), and forwards
your tailnet's port 8000 to `127.0.0.1:8000` with `tailscale serve`. Artifex
itself keeps listening on 127.0.0.1 only, so it is reachable from your own
tailnet devices and nothing else. It never uses Tailscale Funnel, which
publishes to the internet.

`remote check` changes nothing. It reports FAIL for any Artifex-related port
(API, llama.cpp, Ollama, web gateway, vision helper, Strata, the web dev
server, and every model port in `llama_cpp_config.json`) listening on your
network, for Funnel being on, and for a tailnet-reachable API without a
strong key; it warns about an outdated Tailscale and a missing Tailnet Lock.

#### How the installer keeps you safe

An installer downloads and runs code, which makes it a supply-chain target,
so it is built to refuse anything it can't verify:

- **Pinned files.** Every file it can fetch is listed in
  `installer/catalog.json` (or `installer/qwen-image-manifest.json`) with a
  fixed release or commit, its size and its SHA-256, stored in this repo, not
  fetched from the server. A file that doesn't match is deleted and the
  install stops.
- **Pinned Python packages.** Every package, dependencies included, is in a
  lock file (`installer/requirements-*.txt`) with its PyPI (or PyTorch) hash.
  pip runs with `--require-hashes --only-binary=:all: --isolated`: a changed
  file is refused, no package's setup code runs, and no pip config can add a
  download source. One tampered hash and nothing at all is installed.
- **npm without install scripts.** The web packs use `npm ci --ignore-scripts`:
  exact lockfile versions, every package checked against its sha512
  integrity hash, the lockfile audited first (registry packages only, plus
  git dependencies pinned to a full commit), and no package's install code
  runs. npm is started through `node`, never `npm.cmd`, so no `cmd.exe`
  argument parsing is involved. Git runs over https only, without repo hooks.
- **Allow-listed hosts only.** HTTPS to GitHub, Hugging Face, PyPI, the
  PyTorch index, nodejs.org, pkgs.tailscale.com and (for the holo pack's
  face landmarker) storage.googleapis.com, checked again on every redirect.
- **Safe unpacking.** Archives are checked before unpacking (no `..`,
  absolute paths, drive letters or links), so nothing lands outside the
  install folder.
- **Nothing improvised.** No `shell=True`, no `eval`, no admin rights, no
  PATH changes, services or autostart. Things that need admin or carry their
  own licence (Docker Desktop, Ollama) are never installed for you.
- **Your setup is left alone.** An existing `llama_cpp_config.json` is backed
  up and only added to; an existing `venv` that the installer didn't create
  is never modified.
- **Local by default.** Every launcher and every Docker port binds to
  127.0.0.1. Remote access goes through Tailscale on purpose, never through
  `0.0.0.0` or a router port-forward.

Models a Create tool downloads on first use (music, 3D, video) are loaded at
a pinned commit (`_HUB_REVISIONS` in `core/services/media_tools.py`), and the
photo-restore weights are checked against pinned hashes before loading.

To change a pin (a new llama.cpp, model or package version), edit the pin and
regenerate: `python -m installer.make_locks <name> <pins file>` for packages;
release digests and Hugging Face commits for files. Never take a hash from the
downloaded file itself.

The manual setup below still works if you'd rather do it by hand, or need the
full install with every backend.

### Step 1: Clone and Create Virtual Environment

```bash
git clone <repo-url>
cd Artifex-Assistant-V5

# Create a Python virtual environment
python -m venv venv

# Activate it
source venv/bin/activate      # Linux / Mac
venv\Scripts\activate          # Windows (cmd)
venv/Scripts/activate          # Windows (Git Bash)
```

### Step 2: Install Dependencies

**Option A — Automatic (recommended):**

```bash
python setup_wizard.py
```

The setup wizard will:
1. Detect your GPU (name, VRAM, architecture, compute capability)
2. Classify your GPU tier (TIGHT / COMFORTABLE / ABUNDANT)
3. Install PyTorch with the correct CUDA version for your GPU
4. Install the pinned requirements for your specific card
5. Recommend starter models to download

**Option B — Manual:**

```bash
# 1. Install PyTorch with CUDA (pick your GPU generation)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124   # RTX 30xx / 40xx
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx (Blackwell)

# 2. Install project dependencies (pick your GPU or use the base file)
pip install -r requirements.txt              # Any NVIDIA GPU
pip install -r requirements-rtx4090.txt      # RTX 4090 24GB (pinned versions)
pip install -r requirements-3060.txt         # RTX 3060 12GB (pinned versions)
pip install -r requirements-rtx5060ti.txt    # RTX 5060 Ti 8GB (pinned versions)

# 3. Optional extras
pip install pytest             # For running the test suite
```

### Step 3: Download a Model

You need at least one model to use Artifex. There are two paths:

**Path A — HuggingFace models (Transformers backend):**

```bash
# Download the default model (Qwen3.5-9B — best quality for the size)
python download_model.py

# Or pick a specific model
python download_model.py --repo Qwen/Qwen3.5-4B                              # Smaller, for 8GB GPUs
python download_model.py --repo stabilityai/stable-diffusion-xl-base-1.0      # Image generation
python download_model.py --repo openai/shap-e                                 # 3D mesh generation

# Qwen-Image 2.1 Turbo (text-to-image + editing, excellent text in images):
# downloads the official weights (~32 GB) and saves a 4-bit copy (~11 GB)
# that runs on an 8 GB GPU (1024px in ~25 s on an RTX 5060 Ti)
python scripts/quantize_qwen_image.py --cleanup

# See what you have installed
python download_model.py --list
```

The downloader auto-detects the model type and estimates VRAM requirements.

**Path B — Ollama models (pre-quantized, easier setup):**

```bash
# Set up Ollama (installs, starts server, pulls a model)
python setup_ollama.py qwen3.5:9b      # Pull a model (the model name is required)
python setup_ollama.py qwen3.5:4b      # Smaller model for tight VRAM
python setup_ollama.py --list           # List installed Ollama models
python setup_ollama.py --status         # Check Ollama server status

# Or use the general downloader
python download_model.py --ollama qwen3.5:9b
```

### Step 4: Launch

```bash
python main.py          # CLI — interactive assistant with agent tools
python main_gui_qt.py   # GUI — cyberpunk desktop interface
python main_api.py      # API — OpenAI-compatible REST server on :8000
launch.bat              # Windows — double-click to start the CLI (run setup.cmd first)

# API server with full options
python main_api.py --backend ollama --gateway http://localhost:8080 --port 8000
python main_api.py --backend transformers --model qwen3.6-27b --gateway http://localhost:8080
```

### Step 5: Verify Everything Works

```bash
# Quick GPU check
python setup_wizard.py --detect

# Full health report (from inside the CLI)
# Type /health after launching python main.py

# Run the test suite
python -m pytest tests/ -v
```

---

## Using the CLI (`python main.py`)

Interactive terminal assistant with streaming responses, thinking blocks, and agent tool execution.

https://github.com/user-attachments/assets/911f3f29-d70f-402c-960c-1c68f7d2de22

### Slash Commands

| Command | Description |
|---------|-------------|
| `/backend transformers` | Switch to HuggingFace Transformers backend |
| `/backend ollama` | Switch to Ollama backend |
| `/backend llama_cpp` | Switch to the llama.cpp server backend (GGUF models) |
| `/backend` | Show current backend and model |
| `/models` | Model inventory: ready / not configured / broken. `/models add <#> [name] [ctx]` adds an unconfigured GGUF after confirmation |
| `/context STANDARD` | Switch to standard context profile (lower VRAM) |
| `/context HIGH` | Switch to high context profile (more tokens, needs 24GB+) |
| `/workspace <path>` | Set working directory for knowledge base |
| `/workspace scan` | Re-scan current workspace |
| `/health` | Full system diagnostics (GPU, VRAM, models, Ollama, disk) |
| `/compile on\|off` | Toggle torch.compile JIT (20-40% faster, slow first gen) |
| `/turboquant on\|off` | Toggle TurboQuant+ KV cache compression (longer context) |
| `/save <name>` | Save current conversation |
| `/load <name\|#index>` | Load a saved conversation |
| `/sessions` | List all saved sessions |
| `/export <path>` | Export conversation to a file |
| `/kb add <text>` | Add a knowledge entry |
| `/kb search <query>` | Search knowledge base |
| `/kb list` | List knowledge entries |
| `/index` | Show/rebuild the knowledge index |
| `/mode <name>` | Switch pipeline mode (chat, image_gen, vision, tts, stt, music, video, 3d) |
| `/attach <path>` | Attach a file for the next pipeline operation |
| `/output <dir>` | Set output directory for generated files |
| `/open <path>` | Open a file with the system default viewer |
| `/refresh` | Compress history and free VRAM |
| `/clear` | Reset conversation (keeps knowledge) |
| `/cleanup` | Deep clean — reset conversation + remove stale workspace data |
| `/help` | List every command |
| `exit` or `quit` | Exit the assistant |

### How Agent Tools Work

When you ask the model a question, it can respond with tool markers. The assistant automatically extracts and executes them:

1. You ask: *"What Python files are in this project?"*
2. The model responds with: `@glob("**/*.py")`
3. The assistant executes the glob and feeds the results back to the model
4. The model gives you a human-readable answer based on the results

All tool execution requires your confirmation before running.

---

## Using the GUI (`python main_gui_qt.py`)

https://github.com/user-attachments/assets/91074fb1-1a53-48df-a627-071f3af519f0

The PyQt6 GUI provides a production-grade desktop interface with full multimodal support:

- **Model selector** — dropdown of all auto-discovered models
- **Backend toggle** — switch between Transformers, Ollama, and llama.cpp
- **Parameter controls** — temperature slider, max tokens, torch.compile, TurboQuant KV toggles
- **10 pipeline modes** — Chat, Code, Image Gen, Image Edit, Vision, 3D, Audio TTS, Audio STT, Music Gen, Video Gen
- **Drag-and-drop file input** — drop images, audio, video, documents onto the drop zone
- **Microphone recording** — record audio directly for STT
- **Rich chat view** — inline images, audio players, video players in chat bubbles
- **Token batching** — 50ms batch interval prevents GUI freezing during fast streaming
- **Cancel support** — interrupt generation mid-stream
- **Progress bars** — visual progress for pipeline operations
- **Knowledge base** — workspace-aware context with automatic knowledge extraction
- **Session management** — save/load conversations with model/backend metadata
- **5 themes** — Cyberpunk, Dark Blue, Blood Dragon, Forest, Light (instant hot-swap)
- **Resource monitor** — real-time VRAM/RAM/CPU in status bar
- **Keyboard shortcut** — Ctrl+Enter to execute

> **Note:** The old FreeSimpleGUI GUI was removed. `python main_gui.py` still works: it starts this same PyQt6 GUI.

---

## Using the API Server (`python main_api.py`)

OpenAI-compatible REST API. **Binds to 127.0.0.1 by default — localhost only.**

### Starting the Server

```bash
python main_api.py                              # Default: 127.0.0.1:8000, auto-detect backend
python main_api.py --port 8080                  # Custom port
python main_api.py --backend ollama             # Force Ollama backend
python main_api.py --backend transformers       # Force Transformers backend
python main_api.py --backend llama_cpp          # Force llama.cpp backend (custom GGUF forks)
python main_api.py --model qwen3.6-27b  # Select specific model (Transformers)
python main_api.py --model qwen3.6:27b          # Select specific model (Ollama)
python main_api.py --gateway http://localhost:8080  # Enable web search tools via gateway
python main_api.py --reload                     # Auto-reload on code changes
```

**Full example with all options:**

```bash
# Ollama backend with web search
python main_api.py --backend ollama --gateway http://localhost:8080 --port 8000

# Transformers backend with web search and specific model
python main_api.py --backend transformers --model qwen3.6-27b --gateway http://localhost:8080 --port 8000
```

### CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `127.0.0.1` | Bind address. Keep `127.0.0.1`; for access from other devices use Tailscale (see below), not `0.0.0.0` |
| `--port` | `8000` | Server port |
| `--backend` | auto-detect | `ollama`, `transformers`, or `llama_cpp` |
| `--model` | auto-detect | Model name (folder name for transformers, Ollama name for ollama, config key for llama_cpp) |
| `--gateway` | *(none)* | Web gateway URL for `@search`/`@web_read` tool execution |
| `--reload` | off | Auto-reload on code changes (development) |

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System diagnostics (GPU, VRAM, models, backend, web gateway status) |
| GET | `/v1/models` | List available models |
| GET | `/v1/inventory` | Every reachable model with its status (ready / unconfigured / broken) and GGUF metadata |
| POST | `/v1/chat/completions` | Chat completion (streaming or non-streaming, with optional web tools) |
| POST | `/v1/images/generations` | Image generation (returns file_id for download) |
| POST | `/v1/images/edits` | Image editing — img2img, inpaint, upscale |
| POST | `/v1/vision/analyze` | Image understanding (accepts file_id or base64) |
| POST | `/v1/audio/speech` | Text-to-speech (TTS) |
| POST | `/v1/audio/transcriptions` | Speech-to-text (STT) |
| POST | `/v1/audio/music` | Music generation from text prompt |
| POST | `/v1/video/generations` | Video generation from text prompt |
| POST | `/v1/3d/generations` | 3D mesh generation (ShapE) |
| POST | `/v1/embeddings` | Generate embeddings |
| GET | `/v1/media/tools` | Media tools (image, edit, restore, music, video, 3D), the models each can use, TTS voices, STT models |
| POST | `/v1/media/jobs` | Run a media tool as a background job (takes the GPU from the chat LLM; it reloads on the next chat) |
| GET | `/v1/media/jobs/{id}` | Job status and result `file_id` |
| PUT | `/v1/media/upload?name=` | Upload a source image (raw body) |
| GET | `/v1/media/file/{file_id}` | Download a stored input or output |
| POST | `/v1/voice/tts` | Read text aloud with Piper (CPU), returns WAV |
| POST | `/v1/voice/stt` | Transcribe recorded audio with faster-whisper (CPU) |
| GET/POST | `/v1/admin/purge` | Preview / run a purge (full tools only; see Remote Access) |
| POST | `/v1/files` | Upload file (image, audio, video, document) |
| GET | `/v1/files` | List uploaded and generated files |
| GET | `/v1/files/{file_id}` | Download a file by ID |
| DELETE | `/v1/files/{file_id}` | Delete a file |
| GET | `/docs` | Interactive Swagger API documentation |

**Access from other devices:** keep `--host 127.0.0.1` and use Tailscale (`python -m installer remote setup`, or [Remote Access](#remote-access-phone--tailnet)). Binding to `0.0.0.0` puts the API on every network interface: your whole LAN can reach it, and so can the internet if a router forwards the port. If you must use it on a trusted LAN, set an API key first and run `python -m installer remote check` afterwards. CORS accepts `192.168.x.x` origins; set `ARTIFEX_CORS_ORIGINS` for others.

### Example Requests

```bash
# Health check (includes backend and web gateway status)
curl http://localhost:8000/health

# List models
curl http://localhost:8000/v1/models

# Chat completion (non-streaming)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6:27b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 200,
    "temperature": 0.7,
    "stream": false
  }'

# Streaming chat (both Ollama and Transformers backends supported)
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6:27b",
    "messages": [{"role": "user", "content": "Tell me a story"}],
    "stream": true
  }'

# Streaming with web search tools enabled
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6:27b",
    "messages": [
      {"role": "system", "content": "You have @search and @web_read tools. Use them for current info."},
      {"role": "user", "content": "What are the latest Python release notes?"}
    ],
    "stream": true,
    "web_tools": true
  }'
```

### Web Tools in the API

When `web_tools: true` is set in a streaming request and the `--gateway` is configured, the API:

1. Streams the model's response (including thinking blocks) in real-time
2. Detects `@search("query")` and `@web_read(N)` markers in the response
3. Executes them through the web gateway (SearXNG search, content extraction)
4. Feeds results back to the model for a follow-up response
5. Streams the final answer with real web data

The SSE stream uses an extended OpenAI format with these additional fields:

| SSE Field | Description |
|-----------|-------------|
| `delta.x_thinking` | Model's reasoning/thinking tokens (separate from content) |
| `delta.content` | Standard response content tokens |
| `x_tool_status` | Array of tool execution labels (e.g., `["Searching: query"]`) |
| `x_tool_done` | Signals tool execution complete, follow-up response starting |
| `x_usage` | Token usage stats on the final chunk |

Standard OpenAI clients will ignore the `x_` fields and receive normal content. Clients that understand the extensions can render thinking blocks, tool indicators, and usage stats.

### Authentication

Keep API keys in a key file. It stores only a SHA-256 hash of each key, one
key per device, so reading the file does not give anyone a key. Point the
server at it with `ARTIFEX_API_KEYS_FILE`:

```bash
# Make a key (printed once, copied to the clipboard on Windows)
python -m core.api_keys --file artifex_api_keys.json new phone
set ARTIFEX_API_KEYS_FILE=C:\path\to\artifex_api_keys.json   # Windows
export ARTIFEX_API_KEYS_FILE=/path/to/artifex_api_keys.json      # Linux/Mac

# Lost or leaked a key? Replace it, or cut a device off:
python -m core.api_keys rotate phone
python -m core.api_keys revoke laptop
python -m core.api_keys list

# An old plaintext key file moves in unchanged (devices keep working):
python -m core.api_keys migrate artifex_api_key.txt

# Requests must include a key
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer <key>"

# Or via X-API-Key header
curl http://localhost:8000/v1/models \
  -H "X-API-Key: <key>"
```

Changes to the key file take effect without a restart. The phone app's
settings can also list keys, make one for another device, regenerate its own
and revoke others. A plain `ARTIFEX_API_KEY` environment variable still works
(handy for Docker), but it keeps the key in plain text.

If neither is set, no authentication is required.

---

## Remote Access (Phone / Tailnet)

> **Quickest safe setup:** `python -m installer remote setup` (Tailscale, an
> API key, and a tailnet-only forward to 127.0.0.1), then
> `python -m installer remote check` any time to confirm nothing is reachable
> from your network or the internet. Details in the
> [installer section](#quick-start-the-installer-windows).

The API ships a self-contained phone client at **`/app`** — chat with web
search, server-synced sessions, a file browser, and the agent as a
conversation (start it, steer it while it works, approve or deny risky
steps with a reason, stop it, carry on) — everything the desktop drives, from a phone. It's a single
HTML file with no CDN dependencies, so it works on networks with no
internet path to the browser.

The phone service is **off by default** and layered:

1. **Off** (default) — `main_api.py` serves only the OpenAI-compatible
   API; `/app`, sessions, chat jobs, and all remote-ops endpoints are
   not registered.
2. **Web-only** — start with `--phone-app` (or `ARTIFEX_PHONE_APP=1`).
   Requires an API key (`ARTIFEX_API_KEYS_FILE` or `ARTIFEX_API_KEY`); the server refuses to start the
   phone service without it. The client gets chat with web search and
   web read only — no agent, no file access, no engine reload; the
   Agent/Files tabs hide themselves.
3. **Full tools** — additionally set `ARTIFEX_PHONE_FULL_TOOLS=1` in the
   environment. This is a deliberate, manual opt-in: it enables agent
   runs, the workspace file browser, and engine reload from the phone.

In the control center, the API server card has a **Phone app** checkbox
(unchecked by default) for step 2; step 3 stays an environment variable
on purpose.

The server itself is deliberately network-agnostic: it binds
`127.0.0.1` and knows nothing about how packets reach it. To use it away
from the machine, put any private transport in front of the loopback
port. With [Tailscale](https://tailscale.com) that is one command:

```bash
tailscale serve --bg --tcp=8000 tcp://127.0.0.1:8000
```

Then from any device on your tailnet:

```
http://<your-machine's-tailnet-ip>:8000/app
```

Paste the device's API key into the client's settings drawer once; it
persists in that browser. The same drawer regenerates it if it is lost.

Beyond chat and agent runs, the phone client has:

- **Create tab** — image generation and editing, photo restore, music,
  video and 3D. Each tool lists only the models that can do it; the
  server applies each model's own settings. Jobs run on the PC, so a
  locked screen doesn't lose them. A job takes the GPU from the chat
  LLM, which reloads on your next chat message.
- **Voice** — a speaker button on every reply (Piper), optional auto-read,
  and a mic button that types what you say (faster-whisper). Both run on
  the CPU. Over plain HTTP the browser blocks live recording, so the mic
  opens the phone's own recorder instead.
- **Purge** (full tools, bottom of Settings) — shuts Artifex down and
  deletes chats, agent runs, uploads, generated content, `logs/`, the
  web cache and the knowledge base; models and configs stay. Logs kept
  outside the repo that hold chat text can be added to a gitignored
  `purge_extra.txt` (one path or glob per line). The Qt GUI and the CLI
  (`/purge`) run the same purge.

Hard-won notes for this setup:

- **Use a raw `--tcp` forward, not `serve --http`.** The HTTPS mode
  routes by Host header (the bare tailnet IP 404s while the MagicDNS
  name works — baffling from a phone) and provisions a public
  certificate, which places your hostname in Certificate Transparency
  logs. The TCP forward has neither problem.
- **Keep the API bound to `127.0.0.1`** — don't bind the tailnet IP
  directly. The llama.cpp engine's adopt-don't-relaunch logic
  health-checks `localhost`, and other components assume loopback.
  Terminating tailnet traffic in the forwarder and dialing loopback is
  the supported shape.
- **Set an API key before exposing anything.** A tailnet is
  private, but every device on it can reach the port; the key is what
  scopes access to you.
- Agent runs started from the phone honor the same sandbox, risk
  policy, and approval flow as the desktop — in `guided` autonomy,
  out-of-sandbox file access becomes an approval prompt on your phone
  instead of a hard denial.
- Read-only shell commands (`ls`, `git status`, and PowerShell reads like
  `Get-*`, `Test-Path`, `Select-String`) run without a prompt in `guided`;
  every piece of a chained command must be read-only for that to apply.
  **Always** on an approval prompt approves the action and stops asking
  for the same kind of action for the rest of that run: commands with the
  same prefix (`git commit`, `Set-Volume`), or edits to the same file.
  Wrappers and destructive commands (`powershell`, `python`,
  `Start-Process`, `Remove-*`, `rm`) and multi-line scripts are only
  remembered exactly. CRITICAL actions always ask. The rules live in
  memory with the run and are never written to disk.
- A shell block runs as one script in a fresh, hidden, non-interactive
  process (stdin closed). Actions run in the order the model wrote them.
- The first authenticated `/health` after a cold start runs a full
  system scan (seconds); later calls are fast. A 401 from the API means
  it's healthy and wants the key.

Nothing about this is Tailscale-specific — WireGuard, an SSH tunnel
(`ssh -L 8000:127.0.0.1:8000 …`), or any VPN that can reach the
machine's loopback works identically.

---

## Setting Up Ollama Backend

Ollama provides pre-quantized models that are easy to set up and use less VRAM.

### Install Ollama

```bash
# Windows
winget install Ollama.Ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Mac
brew install ollama
```

### Configure for Artifex

```bash
# Setup helper: finds Ollama, starts the server, pulls a model
python setup_ollama.py qwen3.5:9b      # Pull a model (the model name is required)
python setup_ollama.py qwen3.5:4b      # Smaller model
python setup_ollama.py --status         # Check what's installed
python setup_ollama.py --list           # List all models
```

### Switch to Ollama in the CLI

```
/backend ollama
```

### Pull More Models

```bash
ollama pull qwen3:8b             # Qwen3 8B
ollama pull llama3.3:8b          # Llama 3.3 8B
ollama pull mistral:7b           # Mistral 7B
ollama pull codellama:7b         # Code Llama 7B
```

All communication with Ollama stays on `localhost:11434` — nothing leaves your machine.

---

## Setting Up llama.cpp Backend

The llama.cpp backend runs a `llama-server` process directly, giving you access to custom forks (e.g. TurboQuant) and bleeding-edge quantization formats that Ollama doesn't support yet. The engine manages the server lifecycle automatically — `load()` starts it, `unload()` kills it.

### When to Use llama.cpp vs Ollama

| | Ollama | llama.cpp |
|---|---|---|
| **Setup** | One binary, no build step | Build from source (CMake + CUDA) |
| **Model format** | GGUF (standard quants) | GGUF (any quant, including custom forks) |
| **Custom forks** | Not supported | Full support (TurboQuant, DFlash, etc.) |
| **Context sizing** | Auto-managed | Configurable per-model in `llama_cpp_config.json` |
| **Use case** | Daily driver, stable | Extended context, experimental quants |

### Build prerequisites

| Requirement | Tested version | Notes |
|---|---|---|
| **CUDA toolkit** | 12.2 (V12.2.140) | Any 12.x should work. `nvcc` must be on `PATH` so CMake can find it. |
| **C++ compiler** | MSVC 2022 (Build Tools) on Windows; `build-essential` / `gcc 11+` on Linux | Required by `cmake --build`. |
| **CMake** | 3.14+ | Bundled with VS 2022 Build Tools, or install standalone. |
| **Git** | any recent | For cloning the source. |
| **Python + huggingface_hub CLI** | only for downloading GGUFs | `pip install -U "huggingface_hub[cli]"` |

GPU compute capability matters when you build with a hand-tuned `CMAKE_CUDA_ARCHITECTURES`. The defaults work fine, but for reference:

| GPU family | Cards | `CMAKE_CUDA_ARCHITECTURES` |
|---|---|---|
| Ampere | RTX 3060 / 3060 Ti / 3070 / 3080 / 3090 | `86` |
| Ada Lovelace | RTX 4060 / 4070 / 4080 / 4090 | `89` |
| Blackwell | RTX 5060 / 5070 / 5080 / 5090 | `120` |

### Path A — Stock upstream llama.cpp (standard quants)

Use this for `Q4_K_M`, `IQ4_XS`, `Q8_0`, and any other quant format upstream supports. Will **not** load TQ3 weights — see Path B for those.

```bash
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

The binary lands at `./build/bin/llama-server` (or `.exe` on Windows). Note the absolute path — you'll wire it into `llama_cpp_config.json` as `server_path` below.

Then download any GGUF compatible with stock llama.cpp, e.g.:

```bash
huggingface-cli download bartowski/Qwen3-32B-GGUF Qwen3-32B-Q4_K_M.gguf \
  --local-dir ./models
```

### Path B — TurboQuant TQ3 fork (TQ3_1S / TQ3_4S quants)

> **Deprecation warning (2026-05):** TQ3_4S (`<4 BPW`) degrades significantly at extended context lengths (32K+). Output becomes garbled/repetitive as context fills. **Q4_K_M is the quality floor for production workloads.** This path is preserved for reference only — use Path A with Q4_K_M or higher for anything that matters.

Use this when you want the `TQ3_4S` / `TQ3_1S` weight formats — extremely compact (3.4 BPW for TQ3_4S) with quality competitive against Q3_K_S at 11–13 GiB for a 27B model. **Not loadable by stock llama.cpp or Ollama.** The fork is runtime-only; quantization tooling is intentionally not public, so you download pre-quantized weights rather than generate them.

```bash
git clone https://github.com/turbo-tan/llama.cpp-tq3.git
cd llama.cpp-tq3
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

The binary lands at `./build/bin/llama-server` (or `.exe` on Windows). The fork ships an `x64-linux-cuda-ampere-release` CMake preset for sm_86; Ada/Blackwell users can copy it and swap `CMAKE_CUDA_ARCHITECTURES` to their card's value (table above), or just use the simple build command, which works on every supported arch.

Then download a TQ3 model **and** its vision projector — the same HuggingFace repo ships both:

```bash
huggingface-cli download YTan2000/Qwen3.6-27B-TQ3_4S \
  --local-dir ./models/qwen3.6-27b-tq3_4s
```

That pulls `Qwen3.6-27B-TQ3_4S.gguf` (the weights, ~13 GB) plus `mmproj.gguf` (the multimodal projector — wire it via `--mmproj` to give the llama.cpp tier image-input support).

> **Why a fork?** Upstream llama.cpp doesn't recognize `TQ3_*S` weight formats. The turbo-tan/llama.cpp-tq3 runtime fork adds the dequant/inference path for them; without the fork the GGUF won't load. See [LEARNING.md §5b](LEARNING.md) for the TurboQuant story.

### Configure and launch

Whichever build path you took, point Artifex at the binary and model:

```bash
cp llama_cpp_config.example.json llama_cpp_config.json
# Edit llama_cpp_config.json — fill in server_path and model paths.
```

Then start Artifex with `llama_cpp` selected:

```bash
python main_api.py --backend llama_cpp
# Or in the CLI:
/backend llama_cpp
```

The engine starts `llama-server` on the configured port, waits for it to become healthy, and streams via the server's native OpenAI-compatible API at `/v1/chat/completions`.

### Configuration

`llama_cpp_config.json` defines the server binary and per-model settings. Below is an annotated example showing a 256K extended-context entry and a 32K speculative-decoding entry with vision:

```jsonc
{
  "server_path": "/absolute/path/to/llama.cpp/build/bin/llama-server",
  "default_port": 8081,
  "models": {
    // 256K context — max context, no spec-dec. ~22 GB VRAM on RTX 4090.
    // Use for RAG, agent pipelines, and coding tasks.
    "qwen3.6-27b-256k": {
      "path": "/path/to/Qwen3.6-27B-Q4_K_M.gguf",
      "num_gpu_layers": 99,
      "num_ctx": 262144,
      "extra_flags": [
        "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--jinja",
        "--reasoning-format", "deepseek",
        "--cache-reuse", "1024",
        "--metrics"
      ]
    },
    // 32K context + speculative decoding + vision. ~22 GB VRAM.
    // q4_0 KV keeps the same envelope an 8K@q8_0 config used; 32K
    // is the safer floor for survey/parse stages where image tokens
    // and thinking budget routinely exceed 8K.
    "qwen3.6-27b-32k-specd": {
      "path": "/path/to/Qwen3.6-27B-Q4_K_M.gguf",
      "num_gpu_layers": 99,
      "num_ctx": 32000,
      "extra_flags": [
        "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "-md", "/path/to/Qwen3.5-4B-Q4_K_M.gguf",
        "-ngld", "99", "-cd", "8192",
        "--spec-draft-n-max", "16", "--spec-draft-n-min", "4", "--spec-draft-p-min", "0.5",
        "--jinja",
        "--reasoning-format", "deepseek",
        "--cache-reuse", "256",
        "--metrics",
        "--mmproj", "/path/to/mmproj-F16.gguf"
      ]
    }
  }
}
```

| Field | Description |
|-------|-------------|
| `server_path` | Path to `llama-server` binary (global default; per-model overrides allowed) |
| `path` | Path to the GGUF model file |
| `port` | Port for this model's server instance — use distinct ports per model so they don't collide |
| `num_gpu_layers` | GPU layers to offload (99 = all) |
| `num_ctx` | Context window size (auto-sized from VRAM if omitted) |
| `health_timeout` | Seconds to wait for `/health` to return OK after spawn (default 120; raise for large quants on slow disks) |
| `reasoning_effort` | Default thinking budget for requests that don't set one: `low` / `medium` / `high` / `xhigh`, or `none` to leave the chat template's own default (Qwen3.8's is `xhigh`). Overrides `ARTIFEX_REASONING_EFFORT`. |
| `extra_flags` | Additional CLI flags passed to llama-server (see table below) |

#### Extra flags reference

| Flag | Purpose |
|------|---------|
| `-fa on` | Flash Attention — required for KV-cache quantization and large contexts |
| `-ctk <type>` / `-ctv <type>` | KV-cache key/value quantization (`q4_0` for extended context, `q8_0` for quality) |
| `--jinja` | Enable Jinja chat templates (required for Qwen models) |
| `--reasoning-format deepseek` | Splits thinking tokens into a separate `reasoning_content` SSE field |
| `--cache-reuse <n>` | Reuse prompt cache prefix up to `n` tokens between requests |
| `--metrics` | Expose Prometheus-compatible metrics at `/metrics` |
| `-md <path>` | Speculative decoding draft model GGUF (must share the same vocabulary) |
| `-ngld <n>` | GPU layers for draft model (99 = all) |
| `-cd <n>` | Draft model context size |
| `--spec-draft-n-max <n>` | Max draft tokens per speculative batch |
| `--spec-draft-n-min <n>` / `--spec-draft-p-min <f>` | Min draft tokens / min acceptance probability |
| `--mmproj <path>` | Vision projector GGUF for multimodal (VL) models |
| `--swa-full` | Use full-size SWA cache — required for hybrid models (Qwen3.6) to avoid recurrent state desync |

> **Do NOT use `--cache-reuse` with hybrid DeltaNet/Attention models** (Qwen3.5, Qwen3.6). The DeltaNet recurrent state is a compressed summary of all prior tokens and cannot be split at an arbitrary boundary. `--cache-reuse` causes the recurrent layers to use stale state while the attention layers have current KV data, producing garbled interleaved output. See [llama.cpp #18497](https://github.com/ggml-org/llama.cpp/issues/18497), [#20225](https://github.com/ggml-org/llama.cpp/issues/20225).

#### VRAM budget notes (RTX 4090 24 GB)

| Config | Model quant | KV quant | Context | Spec-dec | VRAM usage |
|--------|-------------|----------|---------|----------|------------|
| 256K | Q4_K_M (16.8 GB) | q4_0 | 262144 | No | ~22 GB |
| 8K + spec-dec | Q4_K_M (16.8 GB) | q8_0 | 8192 | Qwen3.5-4B | ~22 GB |

> **Warning:** Unsloth Dynamic quants (UD-Q4_K_XL, 17.6 GB) are 0.8 GB larger than plain Q4_K_M. Combined with Windows WDDM overhead (~0.4 GB), this causes VRAM spill on 24 GB cards at 256K context. Use plain Q4_K_M for VRAM-tight configs.

#### Model inventory (`/models`, Models... button, phone MODELS panel)

Artifex can list every model it can reach, not just the configured ones. The scan reads each GGUF's header (architecture, native context, MTP layers, sliding window, quant mix) and sorts every model into one of three groups:

| Status | Meaning |
|--------|---------|
| ready | Configured, and its model file, `llama-server` and vision projector all exist |
| not configured | A GGUF found in a model folder with no `llama_cpp_config.json` entry |
| broken | Configured, but something it needs is missing (the problems are listed) |

The scan looks in the repo's `models/` folder, in the folders of configured entries, and in any extra folders listed under a top-level `"model_dirs": [...]` key. Transformers and Ollama models from discovery are listed too.

**Add with defaults** proposes a config entry for an unconfigured GGUF:
- Machine flags (`-sm`, `-ts`, `--device`, KV types, `-ub`, `-lm`, ...) are copied from a working entry. Set `"template_entry": "<name>"` to choose which one; otherwise the first entry whose files exist is used.
- Chat and reasoning flags come from the model family: Qwen hybrid models get MTP drafting when the GGUF has a draft layer, and sliding-window models get `--swa-full`.
- A projector (`mmproj*.gguf`) in the same folder is wired with `--mmproj`.
- The context is estimated from the GPUs' total VRAM, the weights and the KV bytes per token.

The proposal, with its reasons and warnings, is always shown first, and the name and context can be edited. Nothing is written until you confirm. A confirmed add backs up the file to `llama_cpp_config.json.bak-<timestamp>` before writing.

- CLI: `/models` lists the inventory, numbered. `/models add <#> [name] [ctx]` proposes an entry and asks y/N.
- GUI: the **Models...** button.
- Phone: the **MODELS** panel on the Engine tab. Adding is available only with full phone tools.
- API: `GET /v1/inventory`, `GET /v1/inventory/proposal?path=...`, and `POST /v1/inventory/add {path, name?, num_ctx?}`. The add route is registered only with full phone tools.

#### Connection resilience

The engine retries once on transient connection drops (`ConnectionResetError`, socket timeouts). If the server has crashed (fails `/health` check), it reports a clear OOM message instead of a raw socket error. This is important for production pipelines where llama-server may be under heavy load.

---

## Web Gateway (Secure Web Search)

The Web Gateway adds safe, sandboxed web search and content retrieval to Artifex. It uses a three-container Docker architecture that keeps your local AI isolated from the internet while still giving it access to web content through a sanitized proxy.

### Architecture

```
┌──────────────────────────────────────────────────────────┐
│  docker compose up (default — lightweight, ~500 MB)      │
│                                                          │
│  ┌──────────────────┐         ┌──────────────────────┐  │
│  │     searxng       │◄───────│    web-gateway        │  │
│  │  (search engine)  │        │  (content proxy)      │  │
│  │  Google, Bing,    │        │  trafilatura extract   │  │
│  │  DuckDuckGo, etc. │        │  injection detection  │  │
│  └──────────────────┘         │  tmpfs quarantine     │  │
│          │                    │  rate limiting         │  │
│          ▼                    └──────────┬────────────┘  │
│       Internet                     port 8080             │
│                                          │               │
└──────────────────────────────────────────┼───────────────┘
                                           │
                              ┌────────────▼────────────┐
                              │  Artifex (local venv)    │
                              │  Your GPU, your models   │
                              │  WEB_GATEWAY_URL=        │
                              │   http://localhost:8080   │
                              └─────────────────────────┘
```

### Quick Start

```bash
# 1. Start the web gateway + search engine (~500 MB, no GPU needed)
docker compose up

# 2a. Run the CLI with gateway
$env:WEB_GATEWAY_URL = "http://localhost:8080"    # PowerShell
export WEB_GATEWAY_URL=http://localhost:8080       # Linux/Mac/bash
python main.py

# 2b. Or run the API server with --gateway flag (no env var needed)
python main_api.py --backend ollama --gateway http://localhost:8080
```

Now when the model uses `@search("query")` or `@web_read(url)`, requests are routed through the gateway. If Docker isn't running, the CLI falls back to direct DuckDuckGo search automatically. The API server requires the gateway for web tools (`web_tools: true` in requests).

### Important: Docker vs Local Gateway (Port 8080 Conflict)

There are **two** web gateways — a Docker container and a local Python script. **Do not run both.** They compete for port 8080 and the local one can't reach Docker's SearXNG.

| Mode | How to start | SearXNG access | Notes |
|------|-------------|----------------|-------|
| **Docker (recommended)** | `docker compose up` | Works (Docker internal network) | Gateway + SearXNG both in containers |
| **Local (no Docker)** | Control Center → start "Web Gateway" | Needs `SEARXNG_URL` configured | Only for setups without Docker |

**Order of operations:**

```
Docker mode:
  1. docker compose up          ← starts SearXNG + web gateway on port 8080
  2. Start API server           ← with --gateway http://localhost:8080
  3. Do NOT start "Web Gateway (local)" from the Control Center

Local mode (no Docker):
  1. Start SearXNG separately   ← or skip (no web search)
  2. Start "Web Gateway (local)" from Control Center
  3. Start API server           ← with --gateway http://localhost:8080
```

**Diagnosis if search tools fail:**
```bash
curl http://localhost:8080/health
# If "searxng": "unreachable" → the local gateway is running instead of Docker's
# Fix: stop the local gateway, ensure docker compose is running
```

### Safety Features

| Feature | Description |
|---------|-------------|
| **Content sanitization** | trafilatura extracts article text, strips scripts, iframes, ads, and tracking |
| **Prompt injection detection** | 20+ patterns detected (instruction override, role manipulation, delimiter attacks, tool injection, data exfiltration). Suspicious content wrapped in `[UNTRUSTED]` delimiters |
| **URL filtering** | Blocked schemes (file://, data://), blocked TLDs (.tk, .ml, etc.), blocked private/metadata IPs (169.254.169.254, 10.x, 172.x, 192.168.x) |
| **tmpfs quarantine** | Downloads stored in RAM-backed /quarantine/ — never touches disk, auto-deleted on container stop |
| **Rate limiting** | 20 searches/min, 30 fetches/min, 10 downloads/min per session |
| **Size limits** | 5 MB per page fetch, 50 MB per download, 500 KB extracted text |
| **Blocked extensions** | .exe, .bat, .ps1, .dll, .sh, .jar, and other executable formats blocked from download |
| **Session cleanup** | `/clear` and `/cleanup` commands wipe all quarantined files |
| **Optional auth token** | Set `GATEWAY_AUTH_TOKEN` to require a shared secret on all gateway requests (except `/health`). Disabled by default — enable if exposing port 8080 to the network. |
| **Auto-fallback** | If the gateway is unreachable, search/fetch falls back to direct DuckDuckGo (existing behavior) |

### Web Gateway API Endpoints

The gateway runs on port 8080 inside Docker (exposed to localhost).

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/search` | Search via SearXNG, return sanitized results |
| POST | `/fetch` | Fetch URL, extract clean text via trafilatura |
| POST | `/download` | Download file to tmpfs quarantine |
| GET | `/quarantine/{id}` | Retrieve a quarantined file |
| GET | `/quarantine` | List all quarantined files |
| DELETE | `/session` | Wipe all quarantined files (session cleanup) |
| GET | `/health` | Health check (SearXNG connectivity, quarantine status) |

### SearXNG Search Engines

The self-hosted SearXNG instance aggregates results from multiple engines:

- Google, Bing, DuckDuckGo (general web)
- Wikipedia, Wikidata (knowledge)
- GitHub (code and repositories)
- arXiv (research papers)

### Port Configuration

All ports are configurable. Default values and where to change them:

| Service | Default Port | Config Location | Environment Variable |
|---------|-------------|-----------------|---------------------|
| Artifex API | `8000` | `main_api.py --port` | — |
| Web Gateway | `8080` | `web-gateway/config.py` (`PORT`) | `GATEWAY_PORT` |
| SearXNG | `8080` (internal) | `web-gateway/searxng/settings.yml` (`server.port`) | — |
| Ollama | `11434` | Ollama default | `OLLAMA_HOST` |

**Connecting the API server to the web gateway:**

```bash
# Via CLI flag (recommended)
python main_api.py --gateway http://localhost:8080

# Via environment variable (CLI/GUI only)
$env:WEB_GATEWAY_URL = "http://localhost:8080"    # PowerShell
export WEB_GATEWAY_URL=http://localhost:8080       # Linux/Mac/bash
```

**Changing the web gateway port:**

1. Update `docker-compose.yml` — change the `ports` mapping under `web-gateway` (e.g., `"9090:8080"` to expose on host port 9090)
2. Set `WEB_GATEWAY_URL` to match (e.g., `http://localhost:9090`)

**Changing the Artifex API port:**

```bash
python main_api.py --port 9000
```

**Integrating with external applications:**

The Artifex API server is designed as a standalone backend that any frontend can connect to. To integrate:

1. Start the API: `python main_api.py --backend ollama --gateway http://localhost:8080`
2. POST to `/v1/chat/completions` with `stream: true` and `web_tools: true`
3. Parse the SSE stream — standard OpenAI format with optional `x_thinking`, `x_tool_status`, `x_tool_done`, and `x_usage` extensions
4. The API handles all backend selection, model management, and tool execution internally

Your application only needs to:
- Send messages to the Artifex API
- Parse the SSE response stream
- Render thinking blocks, tool indicators, and content tokens as desired

The API server includes a CORS allowlist in `api/server.py`. Add your application's origin to the `allow_origins` list if you need cross-origin browser access (not needed for server-to-server proxying).

### Stopping the Gateway

```bash
docker compose down          # Stop containers
docker compose down -v       # Stop and remove volumes
docker system prune          # Clean up unused images
```

---

## Docker Deployment

### Default: Web Gateway Only (Recommended)

```bash
# Start just the web gateway + SearXNG (~500 MB total)
docker compose up

# Option A: Run the CLI with env var
$env:WEB_GATEWAY_URL = "http://localhost:8080"    # PowerShell
export WEB_GATEWAY_URL=http://localhost:8080       # Linux/Mac/bash
python main.py

# Option B: Run the API server with --gateway flag (recommended for external apps)
python main_api.py --backend ollama --gateway http://localhost:8080
```

### Full Containerized Deployment

```bash
# Everything in Docker (requires NVIDIA Container Toolkit + GPU)
docker compose --profile full up

# With Ollama sidecar
docker compose --profile full --profile ollama up

# Custom environment
ARTIFEX_API_KEY=your-key CUDA_VISIBLE_DEVICES=0 docker compose --profile full up
```

### Docker security

Every port in `docker-compose.yml` is published on `127.0.0.1` only, including
the `full` (Artifex API) and `ollama` profiles, which earlier versions
published on every interface. Ollama has no password and the gateway runs
without auth, so neither should ever be reachable from the network; reach the
API from other devices through Tailscale. Images are pinned by digest
(SearXNG, Ollama, and the base images in both Dockerfiles), and the web
gateway installs hash-locked packages (`web-gateway/requirements.lock.txt`).
To update a pinned image, look up the new digest
(`docker buildx imagetools inspect <image>:<tag>`) and change it deliberately.

### Docker Profiles

| Profile | Containers | Disk Usage | Use Case |
|---------|-----------|------------|----------|
| *(default)* | web-gateway + searxng | ~500 MB | Local dev with safe web search |
| `full` | + artifex (GPU) | ~8+ GB | Full isolated deployment |
| `ollama` | + ollama | ~2+ GB | Ollama backend in Docker |

### Network Isolation (Full Profile)

When using the `full` profile, network isolation is enforced:

- **ai_internal** network (`internal: true`): Artifex and Ollama — **no internet access**
- **ai_external** network: Web gateway and SearXNG — internet access
- The web gateway bridges both networks, proxying sanitized content to Artifex

### What Docker Provides

- **SearXNG** — self-hosted meta-search engine (API-only mode, no tracking)
- **Web Gateway** — content proxy with sanitization, rate limiting, and quarantine
- **CUDA 12.4 runtime** base image for full profile (no manual CUDA install needed)
- **GPU passthrough** via NVIDIA Container Toolkit (full profile)
- **Health checks** on all containers
- **tmpfs quarantine** — downloads in RAM, auto-deleted on stop
- **Persistent volumes** for models, sessions, output, and knowledge (full profile)

### Prerequisites for Docker

1. **Docker Desktop** — [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) (WSL 2 backend on Windows)
2. **NVIDIA Container Toolkit** *(only for full profile)* — [docs.nvidia.com/datacenter/cloud-native/container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

---

## Multi-Modal Pipelines

All 10 pipeline types are auto-discovered and implement a standard contract (load, run, unload, get_capabilities):

| Pipeline | Type Key | Description | Min VRAM |
|----------|----------|-------------|----------|
| Text Generation | `text-generation` | Chat/instruct models (Qwen, Llama, Mistral, etc.) | 6 GB |
| Image Generation | `text-to-image` | Stable Diffusion, SDXL, FLUX | 6 GB |
| Image Editing | `image-to-image` | Inpainting, upscaling, img2img | 6 GB |
| Vision | `image-text-to-text` | Image understanding (LLaVA, Qwen-VL) | 8 GB |
| 3D Generation | `shap-e` | Text-to-3D mesh (OpenAI ShapE) | 8 GB |
| Audio / TTS | `text-to-audio` | Text-to-speech (Bark) | 4 GB |
| Speech Recognition | `automatic-speech-recognition` | Speech-to-text (Whisper) | 4 GB |
| Music | `text-to-music` | Music generation (MusicGen) | 8 GB |
| Video | `text-to-video` | Video generation | 12 GB |
| Embeddings | `feature-extraction` | Embedding models for RAG (runs on CPU) | 2 GB |

### Adding Models

Models are auto-discovered from the `models/` directory. To add a new model:

1. Download it: `python download_model.py --repo <huggingface-repo-id>`
2. It saves to `models/<model-name>/`
3. It appears in the GUI dropdown and CLI automatically on next launch

You can also manually place any HuggingFace model folder in `models/` — the registry detects its type from `config.json`.

### Gemma 4 Support

Google's Gemma 4 models are supported with automatic detection and multimodal capabilities:

| Model | Params | Active | VRAM | Context | Multimodal |
|-------|--------|--------|------|---------|------------|
| gemma-4-E2B-it | 5.1B | 2.3B | ~7 GB | 128K | Text, Image, Video, Audio |
| gemma-4-E4B-it | 8B | 4.5B | ~10 GB | 128K | Text, Image, Video, Audio |
| gemma-4-26B-A4B-it | 25.2B | 3.8B (MoE) | ~18 GB | 256K | Text, Image, Video |
| gemma-4-31B-it | 30.7B | 30.7B | ~20 GB | 256K | Text, Image, Video |

**Setup:**
1. Requires `transformers >= 5.5.0` (for `AutoModelForMultimodalLM`)
2. Download: `huggingface-cli download google/gemma-4-E4B-it --local-dir models/gemma-4-e4b-it`
3. Select the model in the GUI or CLI — multimodal loading is automatic

The engine detects `model_type: gemma3n` in `config.json` and automatically uses `AutoModelForMultimodalLM` + `AutoProcessor`. Existing models (Qwen, Llama, Mistral) are unaffected — they continue using `AutoModelForCausalLM`.

Gemma 4 also works via Ollama: `ollama pull gemma4:e4b`

### Vision Pipeline — Images vs Video

The Vision pipeline (`core/pipelines/vision.py`) auto-detects the input type by file extension and takes two distinct code paths. **Know which one you need before picking a model** — the two paths support different model families.

**Image mode** (any `.jpg`, `.png`, `.webp`, `.bmp`):

- Works with **any standard HuggingFace VLM** that ships an `AutoProcessor`: LLaVA, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Llama-3.2-Vision, Phi-3.5-Vision, InternVL, MiniCPM-V, Pixtral, SmolVLM, and more.
- `_resolve_vlm_class()` reads `config.json` and picks the right Auto class (`AutoModelForImageTextToText`, `AutoModelForMultimodalLM` for Gemma-4, falling back to `AutoModelForVision2Seq` / `AutoModelForCausalLM`).
- Single forward pass on the image + prompt. Returns a text description.
- **Pixel cap** for the transformers backend: PIL-decoded inputs (data URLs, drag-and-drop) are downscaled to ≤ ~1.0 MP (`1280*28*28`) with LANCZOS before reaching the processor. A multi-MP screenshot otherwise produces tens of thousands of vision tokens and blows SDPA's attention scratch (~22 GiB on a 24 GB card). Override with `ARTIFEX_VL_MAX_PIXELS=<int>` if you need finer detail and have headroom. HTTP/HTTPS URLs bypass the cap (the processor fetches them itself).

**Video mode** (`.mp4`, `.avi`, `.webm`, `.mov`, `.mkv`, `.m4v`, `.flv`, `.wmv`):

- **Qwen-VL family only** (Qwen2-VL, Qwen2.5-VL, Qwen3-VL). The video path uses `qwen_vl_utils.process_vision_info` and Qwen's message schema with native temporal reasoning. Other VLMs are not supported for video here — drop an image instead or extract frames manually.
- Requires `qwen-vl-utils[decord]`: `pip install 'qwen-vl-utils[decord]'`
- **Auto-sampling**: if the GUI/API doesn't specify `nframes` or `fps`, `_plan_video_sampling()` probes the video's duration + resolution and free host RAM, then picks a frame count that fits a memory budget (25% of free RAM, clamped 512 MB–2 GB). Targets roughly 1 frame per 20 s, floor 8 frames, ceiling 128. Prints the decision to console: `[vision] auto-sample: 36 frames from 722s 1920x1080 video (~1/20.1s, budget 2048 MB)`.
- **Manual overrides**: the GUI Vision mode exposes three inputs — **Frames** (fixed count), **FPS** (uniform sampling rate, wins over Frames if both set), **Max px** (per-frame pixel cap after resize, default 360×420). Leave blank for auto.
- Long videos on RAM-constrained machines should favor higher **Frames** counts over higher **FPS** — decord decodes raw frames at native resolution into host RAM before resizing, so per-frame cost is `width × height × 3` bytes.

**Why not Ollama for video?** Ollama supports image VLMs (Qwen2-VL, LLaVA, Llama-3.2-Vision) but doesn't stream video natively — you'd have to pre-extract frames and send each as an image, losing the model's temporal reasoning. This is why the transformers backend exists as an escape hatch: images can go either backend, video must go through transformers.

**Loader note for Qwen3-VL on Windows**: transformers 5.2.0's meta-tensor `_materialize_copy` path segfaults on Qwen3-VL-8B+ on Windows (`device_map="auto"` and `device_map={"": "cuda:0"}` both crash at `torch.storage.__getitem__`). The pipeline uses the classic load path (no `device_map`, no `low_cpu_mem_usage`) for GPUs ≥20 GB, which stages weights to host RAM before moving to GPU. Budget ~2× the model's disk size in free host commit for Qwen3-VL-8B (~19 GB), or use **Qwen3-VL-4B-Instruct** which stages comfortably in ~9 GB. Qwen2.5-VL loads via the standard meta-tensor path without issue.

### Shared Service Layer

All pipelines are accessed through a shared `MultimodalService` layer (`core/services/`) used by the GUI, CLI, and API. This provides:

- **Pipeline caching** — loaded pipelines are reused across calls
- **VRAM management** — auto-evicts least-recently-used pipelines when VRAM is tight
- **File management** — uploads and generated files stored with persistent index (`output/file_index.json`)
- **Cancellation** — operations can be interrupted mid-stream
- **Progress reporting** — uniform callback interface for all pipeline types

---

## Agent Mode: a Conversation You Can Steer

The agent works like a coding-agent terminal: one conversation where the
model runs tools, and you can talk to it while it works. The phone app's
**Agent** tab, the Qt app's **AGENT** tab and the CLI behave the same way.

- **One message box.** Your first message starts the conversation. A
  message sent while the agent is working is queued (shown dimmed) and read
  at its next step, so you can correct it mid-task ("use the other
  folder", "skip the tests"). A message after it answers continues the
  same conversation with everything it has done so far.
- **A prose reply ends the turn.** When the agent answers in words
  instead of calling a tool, it waits for you rather than being nudged to
  keep going.
- **Stop at any time.** Stop (Esc in the Qt app, Esc or Ctrl+C in the CLI)
  interrupts at once, including a shell command that is still running
  (its whole process tree ends). The conversation is kept; your next
  message picks it up. In the CLI, Ctrl+C twice at the prompt quits.
- **Approvals take a reason.** Approve, Always and Deny work as before.
  Typing a reply instead denies the step and passes your words to the
  model ("The user declined it and said: ..."). At a review pause, a typed
  message continues the run as your next instruction; a bare `stop`
  ends it.
- **Readable transcript.** Each tool call is one collapsed row (tool,
  request, result, risk colour) that opens to the full request and
  output; a failed call shows its last lines without opening. Thinking
  stays viewable per reply ("Thought for Ns"), and finished replies render
  as markdown.
- **Plan-first and best-of-N** runs can be steered too: what you say
  reaches every later planned step. A best-of-N message reaches only the
  attempt in progress, and the app says so.
- **One engine user at a time.** While an agent turn is working, chat
  requests to the same engine get HTTP 409 (and an agent turn is refused
  while a chat reply is being generated), so the two never interleave on
  one model.

CLI specifics: a turn runs on a worker thread and the keyboard stays live.
Type a line and press Enter to queue it for the agent's next step. Long
tool output is folded (`+N lines (/expand)`): `/expand` prints the last
tool output in full, and `/think` prints the last turn's thinking. If the optional `prompt_toolkit` package is installed, the
input line stays at the bottom with a status toolbar; without it, typing
while it works still works.

The sandbox, risk policy and approval rules are unchanged: the same
actions still ask, HIGH and CRITICAL included.

---

## Agent Tools

The CLI assistant can execute these tool types, extracted from model responses:

| Tool | Syntax | Description |
|------|--------|-------------|
| Shell | `` ```bash ... ``` `` | Execute shell commands (with safety checks) |
| Python | `` ```python ... ``` `` | Run Python snippets in a sandboxed subprocess |
| Read File | `@read_file("path")` | Read file contents (chunked for large files) |
| Edit File | `` ```edit ... ``` `` | Find-and-replace edits with syntax validation |
| Grep | `@grep("pattern", "path")` | Regex search across files |
| Glob | `@glob("pattern")` | Find files by pattern |
| Architecture | `@architecture()` | Map project structure and symbols |
| Web Search | `@search("query")` | Search the web (SearXNG via gateway, DuckDuckGo fallback) |
| Web Read | `@web_read("url")` | Fetch and parse a webpage (sanitized via gateway with injection detection) |
| Download | `@download("url", "path")` | Download a file (quarantined in tmpfs via gateway) |
| Find Symbol | `@find_symbol("name")` | Locate function/class definitions |
| Read Function | `@read_function("name")` | Read a specific function's source code |

Dangerous commands (rm -rf /, format c:, etc.) are blocked by configurable safety patterns.

---

## WebGPU Engine

Experimental browser-based GPU inference using WebGPU compute shaders. Runs directly on your GPU through Chrome/Edge without Python or CUDA. **All servers bind to 127.0.0.1 only.**

https://github.com/user-attachments/assets/3e60ed18-4351-42c6-a846-effe862f3f84

### Prerequisites

- **Node.js 18+** — [nodejs.org](https://nodejs.org/)
- **Chrome 113+** or **Edge 113+** with WebGPU enabled
  - Navigate to `chrome://flags/#enable-unsafe-webgpu` and enable it
  - Or use Chrome Canary / Edge Canary where it's on by default

### Setup

```bash
cd webgpu
npm install
```

### Run

```bash
npm run dev       # Vite dev server (:5173) + metrics server (:3001)
npm run build     # Production build (13 modules, 23KB bundle)
npm run preview   # Preview production build
npm run server    # Metrics server only
```

### Running (Two Terminals)

```bash
cd webgpu
npx vite                      # Terminal 1: Vite dev server (:5173)
npx tsx server/dev-server.ts  # Terminal 2: metrics + local cache server (:3001)
```

### Testing the Kernels

1. Open `http://localhost:5173` in Chrome/Edge
2. The page auto-detects your GPU (vendor, architecture, limits)
3. Click **"Run GPU Tests"** in the sidebar
4. All 15 WGSL kernels run against CPU reference values
5. Results appear in the browser and log to the metrics server at `:3001`

### Architecture

- **GPU initialization** — WebGPU device/adapter detection, buffer negotiation up to 2GB
- **WGSL compute kernels**:
  - `matmul.wgsl` — tiled 16x16 matrix multiplication with shared memory + `matmul_bt` (B-transposed) + `matmul_bt_bf16` (BF16 native weights)
  - `attention.wgsl` — fused multi-head attention with GQA, causal masking, inline softmax
  - `attention_tq.wgsl` — asymmetric attention with QJL correction for TurboQuant-compressed KV cache (near-lossless scores despite 3-4 bit compression)
  - `rmsnorm.wgsl` — RMS layer normalization
  - `rope.wgsl` — rotary positional embeddings
  - `softmax.wgsl` — attention softmax
  - `elementwise.wgsl` — add, multiply, SiLU activation
  - `embed.wgsl` — parallel embedding table lookup (f32, BF16/F16 packed, and GPTQ INT4 with per-group dequant)
  - `turboquant_encode.wgsl` / `turboquant_decode.wgsl` — TurboQuant KV cache compression with residual norm output (Google, ICLR 2026)
  - `matmul_q4.wgsl` — fused INT4 GPTQ dequantization matmul (unpacks 4-bit nibbles, applies group scales/zeros on the fly)
- **Buffer management** — typed GPU buffer creation, read/write operations
- **Kernel test suite** — 15 correctness tests against CPU reference values (elementwise, matmul, BF16 matmul, softmax, RMSNorm, TurboQuant round-trip, Lloyd-Max codebook MSE validation, asymmetric inner product estimation)
- **Metrics collection** — browser-to-server event reporting with JSON logging
- **Dev server** — Express metrics endpoint, local HF cache file serving with Range support
- **Local model loading** — serves SafeTensors from `~/.cache/huggingface/hub/` and project `models/` directory via dev server (50-100x faster than CDN). Local-first with automatic CDN fallback for missing files.

### Status

Phases 0-6 complete plus Gated DeltaNet/Mamba-2 hybrid support, TurboQuant KV cache, mixed-precision quantization, and local model loading:

- **Standard transformer inference** — full forward pass with GQA, RoPE, KV cache, autoregressive generation
- **Gated DeltaNet (Mamba-2) hybrid** — Qwen3.5's 24 linear attention layers + 8 full attention layers. New WGSL kernels: conv1d, SSM delta rule recurrence, L2 norm, per-head RMSNormGated. Fixed-size SSM state (~50 MB) instead of growing KV cache. Token-by-token prefill for correct SSM recurrence.
- **TurboQuant+ KV cache with asymmetric attention** — Asymmetric K3/V2 compressed KV cache (keys 3-bit, values 2-bit) with boundary layer protection (first/last 2 layers at full precision). Walsh-Hadamard rotation replaces random orthogonal matrix. Uses the QJL unbiased inner product estimator for keys to correct attention scores directly from compressed data. Current token K/V is always exact; only cached tokens get compressed. Also available as a PyTorch cache wrapper for the transformers engine (`core/turboquant_cache.py`).
- **Batch prefill** — 512-token chunks for standard transformers, token-by-token for hybrid models (SSM recurrence requires sequential processing)
- **Mixed-precision quantization** — custom quantization pipeline (`scripts/quantize_mixed_precision.py`) that keeps SSM-critical linear_attn layers in original BF16 precision while quantizing FFN and attention to INT4. `dispatchProjection` auto-selects f32/BF16/INT4 kernel per weight buffer.
- **GPTQ INT4** — weight loader and fused `matmul_bt_q4` kernel for quantized models. INT4 embedding lookup (`embed_q4`) and INT4 LM head matmul.
- **BF16 native weights** — `keepBF16` auto-detection keeps large BF16 tensors in native format on GPU, halving VRAM usage. Works for both unquantized models and mixed-precision GPTQ. BF16 embedding lookup and BF16 LM head matmul (including tied-embedding models).
- **Local model loading** — dev server serves SafeTensors from local HF cache and project `models/` directory. Local-first with automatic CDN fallback. 50-100x faster than CDN downloads.
- **Thinking mode** — Qwen3.5 `<think>` reasoning with visible thinking display and `</think>` answer extraction
- **Resilient downloads** — exponential backoff retry, parallel chunk prefetch, per-chunk browser caching for 7GB+ models
- **Auto-detect weight names** — discovers tensor name prefixes (handles `model.language_model.*` for multimodal architectures)
- **Model-specific RMSNorm** — auto-detects `(1 + weight)` vs `weight` convention per model family

### Supported Models

Any HuggingFace model with a standard transformer decoder architecture works. Hybrid Mamba-2 models (Qwen3.5) have full support with calibrated GPTQ quantization. Weight name prefixes are auto-detected. Tested:

- **Qwen3.6-35B-A3B UD-Q5_K_S GGUF** (`local/...`, 35B MoE: 256 experts, 8 active + 1 shared) — 40 layers, all MoE. GPU non-experts + CPU WASM expert fleet. **8.08 tok/s** (`?moeWorkers=32`) / ~7.5 tok/s (default) on RTX 5060 Ti 8GB + 32GB DDR5. Greedy parity with llama.cpp.
- **Qwen3.5-9B abliterated i1-Q4_K_M GGUF** — 8.4-8.7 tok/s, 4.71 GB VRAM, native k-quant matmul, greedy matches llama.cpp through 1200+ tokens.
- **Qwen3.5-9B HailMary** (`local/qwen3.5-9b-HailMary`) — 32 layers (24 Gated DeltaNet + 8 full attention), 4096 hidden, 16Q/4KV GQA. **5.74 GB — fits 8 GB VRAM with ~2 GB headroom.** Coherent, accurate responses at 2.5 tok/s on RTX 5060 Ti 8GB. BF16 embed + INT4 GPTQ SSM/attention/FFN + INT4 RTN lm_head. Thinking mode with visible reasoning chain.
- **Qwen3.5-9B noact** (`local/qwen3.5-9b-GPTQv2-noact`) — Same architecture, 9.37 GB. BF16 embed/lm_head/SSM + INT4 attention/FFN. 1.9 tok/s. Higher quality (BF16 lm_head) but larger VRAM footprint.
- **Qwen3.5-2B** (`Qwen/Qwen3.5-2B`) — 24 layers (18 Gated DeltaNet + 6 full attention), 2048 hidden, GQA 8Q/2KV. Coherent English at 5.2 tok/s with native BF16 weights (4.18 GB VRAM).
- **Qwen2.5-0.5B-Instruct** — 24 layers, 896 hidden, GQA 14Q/2KV. Generates coherent English at ~20 tok/s (f32).
- **SmolLM2-135M-Instruct** — 30 layers, 576 hidden, GQA 9Q/3KV.
- **SmolLM2-360M-Instruct** — 32 layers, 960 hidden, GQA 15Q/5KV.

### MoE Microbenchmarks (Phase 0 — Qwen3.6-35B-A3B groundwork)

A standalone bench page (`http://127.0.0.1:5173/bench.html`) measures the numbers the planned CPU-WASM-expert MoE design lives or dies by, before any of it is built:

- **(a) 8 KB blocking GPU readback latency** — the structural per-layer sync cost (40/token). Chrome's `mapAsync` has a ~3 ms scheduling floor when the queue idles; pumping a 4-byte `writeBuffer` with sub-ms MessageChannel yields while the map is pending drops it to **0.19 ms mean** (16x).
- **(b) `writeBuffer` host→GPU upload bandwidth** — ~2 GB/s large writes, ~6 GB/s at 0.7 MB expert granularity.
- **(c) WASM SIMD Q5_K GEMV throughput** — hand-written freestanding wasm32 kernel (`src/wasm/q5k_gemv.c`, built with clang, no emscripten), validated against a JS reference to 1e-6. **17.2 GB/s aggregate across 8 workers** — llama.cpp-class dequant-dot throughput.
- **(e) SharedArrayBuffer/Atomics worker wake latency** — ~6 µs round-trip (needs COOP/COEP, served for the bench page only).

**Go/no-go result (RTX 5060 Ti 8GB + 32GB DDR5): 15.8 tok/s projected decode — PASS (gate: 8 tok/s).** The MoE build is a go. Node-side kernel validation: `npx tsx src/bench/validate-q5k.ts`; wasm rebuild: `src/wasm/build-wasm.sh` (requires LLVM clang with wasm32 target).

### GGUF Native Path (Phase B)

GGUF models load directly from the local HF cache or `models/` directory — no conversion. K-quant blocks (Q8_0/Q4_K/Q5_K/Q6_K) stay in native format on GPU and are dequantized on the fly inside `matmul_gguf.wgsl`; `token_embd` stays in CPU RAM (per-token row gather + dequant). Validated: **Qwen3.5-9B abliterated i1-Q4_K_M runs at 8.4-8.7 tok/s in 4.71 GB VRAM**, greedy output matching llama.cpp token-for-token. Three llama.cpp conversion quirks are compensated at load (`ssm_a = -exp(A_log)`, tiled v-head DeltaNet layout, norms stored as `w+1`).

### Qwen3.6-35B-A3B MoE in the Browser (Phase C)

The full 35B MoE model decodes at **8.08 tok/s on an 8 GB GPU + 32 GB RAM box** — the design the Phase 0 bench green-lit, built:

- **Split residency** — non-expert weights (~2.7 GB) on GPU via the GGUF path; all 22.25 GB of Q5_K expert weights in CPU RAM, sharded across WASM workers (SharedArrayBuffer + Atomics, requires COOP/COEP).
- **Row-split expert layout** — every worker owns a 1/N row-strip of *all* 256 experts, so each routed expert is computed by all workers in parallel. Perfect load balance: the earlier expert-ownership layout was pinned at ~5.6 tok/s by whichever worker drew the most experts onto the slowest core (E-core straggler).
- **Two-phase GPU/CPU overlap** — per MoE layer, the GPU's shared-expert FFN and its readback execute *while* the CPU workers compute the routed experts, hiding ~0.6 ms/layer.
- **Per-layer pipeline** — attention/DeltaNet + router on GPU → one pumped 9 KB readback → top-8 routing in JS → worker fleet computes expert GEMVs (the validated Q5_K WASM kernel) → combine with sigmoid-gated shared expert → 8 KB write back. Zero new WGSL kernels.
- **Adaptive worker count** — picks a power of two from `hardwareConcurrency` (default cap 16, ~7.5 tok/s); `?moeWorkers=32` opt-in reaches 8.08 tok/s on a 16-thread i5-14400F.
- **Wave warm-up** — Windows trims/compresses the 22 GB of expert pages during the long load (first touch runs 10-100x slow). Workers re-fault their shards in waves of 8, two rounds, so the box never sits pinned at max RAM commit.

- **Chunked prefill (C4)** — the worker protocol batches up to 16 tokens per SAB generation (matching the hybrid prefill chunk size); workers walk the chunk's (token, expert) pairs expert-major so each weight strip is read once per chunk. Prefill runs at **11 tok/s**, faster than decode.

Correctness is held to llama.cpp: final validation ran 5 prompts × 64 teacher-forced greedy steps against llama-server `--cpu-moe` — 5/320 mismatches (1.6%), every one a top-2 swap on a near-tie logit gap (quantization noise; 2/5 prompts exact). Tooling: `scripts/parity-diff.mjs`, router math validated against a literal port of `build_moe_ffn` (`scripts/test-router-math.mjs`), expert slab indexing validated against the real GGUF on disk in Node (`scripts/test-expert-ffn.mjs`). RAM note: the browser tab needs ~24 GB while running — close it before starting a native llama-server, and close it fully (not refresh) before reloading.

### Calibrated GPTQ Quantization

For hybrid models like Qwen3.5 that combine Gated DeltaNet (linear attention / SSM) with standard softmax attention, INT4 quantization of SSM layers causes recurrence noise to compound — each token's error accumulates in the hidden state via geometric amplification (`h_t = A*h_{t-1} + B*x_t`, error grows as `A^N * epsilon`). Two approaches: **HailMary** quantizes everything (including SSM) to INT4 for maximum compression — this works in practice despite the theoretical risk. **Conservative (noact)** keeps SSM weights in BF16 for higher quality at the cost of larger VRAM.

```bash
# HailMary model: 5.74 GB, fits 8 GB VRAM (recommended)
# INT4 everything except embed + norms — aggressive but proven to work
python scripts/quantize_gptq.py \
  --model ./models/qwen3.5-9b \
  --output models/qwen3.5-9b-HailMary \
  --keep-bf16 norm embed_tokens

# noact model: 9.37 GB, higher quality but larger
# BF16 SSM + embed + lm_head for maximum quality, INT4 FFN + attention
python scripts/quantize_gptq.py \
  --model ./models/qwen3.5-9b \
  --output models/qwen3.5-9b-GPTQv2-noact \
  --no-actorder \
  --keep-bf16 linear_attn norm embed_tokens lm_head
```

**How it works:**
1. Loads the unquantized BF16 model (18 GB for 9B)
2. Runs 128 wikitext calibration samples through the model to compute Hessian matrices
3. Layer-by-layer GPTQ: quantize each weight using Hessian-guided error propagation, then re-run calibration through quantized layer before proceeding to the next
4. BF16 weights for norms, embedding, and any `--keep-bf16` patterns are copied unchanged
5. lm_head is quantized with RTN (round-to-nearest) — GPTQ segfaults on [248K, 4096] due to ~12 GB intermediates
6. Produces GPTQ v2 SafeTensors with g_idx for actorder support

**SSM quantization tradeoffs:**
- DeltaNet recurrence `h_t = A*h_{t-1} + B*x_t` amplifies quantization error geometrically in theory
- INT8 SSM projections: 0.009% weight error, but 1-7% output error per projection, compounding through 24 layers
- Early testing with INT8 SSM and INT8+KLT SSM produced gibberish, but calibrated INT4 GPTQ with actorder (HailMary) produces coherent output — GPTQ's Hessian-guided error minimization compensates for the recurrence sensitivity
- BF16 SSM (noact) provides higher quality at the cost of ~3.6 GB additional VRAM
- The HailMary model proves aggressive INT4 SSM is viable when paired with proper calibration

**Why BF16 embed is required (not INT4):**
- INT4 embedding has 0.993 cosine similarity to BF16 — close but the 0.7% error is amplified through 24 recurrent SSM layers, causing gibberish by position 2

**INT4 lm_head: works without KLT rotation:**
- Earlier testing showed INT4 lm_head produced gibberish, but that was with KLT rotation applied
- Without KLT, RTN INT4 lm_head achieves 1.04% relative error and produces valid token rankings in the 248K-way softmax
- Saves 1.4 GB vs BF16 lm_head (1.89 GB -> ~0.5 GB)

**VRAM budget for Qwen3.5-9B HailMary on 8 GB:**

| Component | Format | Size |
|-----------|--------|------|
| Embedding (248K x 4096) | BF16 | 1.9 GB |
| 24 linear_attn layers (5 proj each) | INT4 GPTQ | 0.8 GB |
| 32 FFN layers (3 x 12288x4096 each) | INT4 GPTQ | 2.4 GB |
| 8 full attention layers (4 proj each) | INT4 GPTQ | 0.2 GB |
| LM head (248K x 4096) | INT4 RTN | 0.5 GB |
| Norms, biases, small weights | f32/BF16 | 0.1 GB |
| SSM state + KV cache + intermediates | f32 | 0.2 GB |
| **Total** | | **~5.7 GB (~2 GB headroom)** |

### Numerical Verification

All 15 WGSL compute kernels have been verified against PyTorch reference implementations (`scripts/audit_kernels.py`):

| Kernel | Max Error vs PyTorch |
|--------|---------------------|
| F16 decode | 0 (bit-exact, all 65536 values) |
| RMSNorm (1+w) | 4.77e-07 |
| RoPE (interleaved, partial rotary) | 1.73e-06 |
| Attention (GQA, causal, fused softmax) | 1.19e-07 |
| SiLU | 2.38e-07 |
| INT4 GPTQ dequant | 1.05e-03 (f16 scale precision) |
| INT4 matmul (Kahan summation) | 2.67e-03 |

---

## Starting Services

There are two ways to run Artifex — the **Control Center** (desktop app, manages everything) or **manual terminal commands** (run each service individually).

### Option A: Control Center (Recommended)

Desktop dashboard that manages all services from one place. No terminal commands needed.

https://github.com/user-attachments/assets/5b8aa53a-042e-4a1f-83b9-d030cb7964a7

```bash
cd control-center
npm install       # first time only
npm run dev       # or: npm start
```

The Services panel shows each service with start/stop/restart buttons and **configurable options**:

| Service | Configurable Options |
|---------|---------------------|
| **Python API Server** | Port, Backend (transformers/ollama/llama_cpp), Model name, Gateway URL |
| **Web Gateway** | Port |
| **Vite / Dev Server** | Start/stop only |
| **Ollama** | Start/stop only |
| **Artifex CLI / GUI** | Start/stop only |

When a service is stopped, its config row shows input fields. Set your backend to `ollama`, pick a model name, then click Start — the options are passed as CLI arguments automatically.

**Process cleanup**: When you stop a service or close the Control Center, it:
1. Tree-kills the process and all child workers (`taskkill /T /F`)
2. Kills anything still on the service's port (safety net)
3. For Ollama: hunts and kills orphaned runner subprocesses that hold VRAM

### Option B: Manual Terminal Commands

Run each service in its own terminal:

```bash
# Activate the venv first
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS

# ── Core services ──
python main.py                           # CLI assistant
python main_gui_qt.py                    # GUI (PyQt6 desktop — recommended)
python main_gui.py                       # Same PyQt6 GUI (old entry point name)
python main_api.py                       # API server (port 8000)
python main_api.py --backend ollama      # API with Ollama backend
python main_api.py --backend ollama --model qwen3.6-27b-q2kxl --port 8000

# ── Web gateway (separate terminal) ──
python web-gateway/main.py               # Web search proxy (port 8080)

# ── Ollama (if not already running) ──
ollama serve                             # Starts on port 11434

# ── WebGPU frontend (separate terminal) ──
cd webgpu
npx vite --host 127.0.0.1               # Vite dev server (port 5173)
npx tsx server/dev-server.ts             # Dev server (port 3001)
```

**Environment variables** (alternative to CLI flags):
```bash
set ARTIFEX_BACKEND=ollama              # Windows
set ARTIFEX_MODEL=qwen3.6-27b-q2kxl
python main_api.py
```

### 6 Control Center Panels

| Panel | What it does |
|-------|-------------|
| **Services** | Start/stop/restart all 7 services with configurable options. Auto-detects already-running services by scanning ports. |
| **Logs** | Unified chronological log stream from all services. Color-coded by source, filterable by service/severity, text search, export to file. |
| **Quantize** | 6-step wizard: select model, profile SSM, edit recipe, review config, run with progress bar, done. HailMary (5.7 GB) and Conservative (9.4 GB) presets. |
| **Models** | Browse models/ directory. Cards show name, size, quantization config, shard count. Delete with confirmation. |
| **Docker** | Manage Docker containers from docker-compose.yml. Compose Up/Down, per-container Start/Stop, view logs. Graceful "Docker not installed" fallback. |
| **Cluster** | GPU cluster monitor. Connects to WebSocket hub, shows worker cards with GPU/VRAM/status, task queue, tok/s sparklines. |

### Control Center Architecture

- **Electron** — vanilla TypeScript, no React/Vue/axios
- **Dependencies**: electron 34.2.0, ws 8.20.0, typescript 5.6.3 (pinned, no auto-updates)
- **Security**: `nodeIntegration: false`, `contextIsolation: true`, all IPC through `contextBridge`
- **Service management**: `child_process.spawn()` with `shell: false` (handles paths with spaces), tree-kill + port-kill cleanup
- **Auto-detect**: scans service ports on startup, adopts externally-running processes
- **Interactive apps**: CLI launches in its own cmd.exe terminal window via PowerShell `Start-Process`

### Diagnostic & Research Tools

| Script | Purpose |
|--------|---------|
| `scripts/diagnose_quant_quality.py` | Progressive layer-by-layer quantization diagnostic. Compares Original vs KLT GPTQ quality side-by-side. |
| `scripts/validate_klt.py` | Side-by-side KLT rotation fidelity check through all 32 layers. |
| `scripts/test_ppl.py` | Quick perplexity + generation quality test for quantized models. |
| `scripts/quantize_gptq.py --profile-ssm` | SSM activation profiler with per-channel variance analysis. |
| `scripts/e8_codebook.py` | E8 lattice 2-bit codebook generator for future compression. |

---

## Project Structure

```
Artifex-Assistant-V5/
  main.py                  # CLI entry point
  main_gui_qt.py           # PyQt6 GUI entry point (recommended)
  main_gui.py              # Old entry point name; starts the PyQt6 GUI
  main_api.py              # API server entry point
  setup_wizard.py          # GPU detection and setup wizard
  setup_ollama.py          # Ollama setup helper (install, start, pull)
  download_model.py        # Model downloader (HuggingFace + Ollama)
  launch.bat               # Windows launcher for the CLI (uses the installer's venv)
  Modelfile.example        # Ollama Modelfile template (copy to Modelfile, set your GGUF path)
  llama_cpp_config.example.json  # llama.cpp backend config template (copy to llama_cpp_config.json)
  ollama_config.json       # Per-model Ollama settings (KV quant, context overrides)
  Dockerfile               # CUDA Docker image (full profile)
  docker-compose.yml       # Docker Compose: web gateway (default) + full profile
  pyproject.toml           # Pytest configuration
  requirements.txt         # Base dependencies (GPU-agnostic)
  requirements-rtx4090.txt # RTX 4090 24GB (pinned versions)
  requirements-3060.txt    # RTX 3060 12GB (pinned versions)
  requirements-rtx5060ti.txt # RTX 5060 Ti 8GB (pinned versions)
  core/
    config.py              # GPU tier detection, model registry, modes, safety
    engine_base.py         # Abstract engine interface
    engine_factory.py      # Backend factory (Transformers / Ollama / llama.cpp)
    engine_transformers.py # HuggingFace Transformers backend
    engine_ollama.py       # Ollama backend (localhost only)
    engine_llama_cpp.py    # llama.cpp server backend (custom forks, TurboQuant)
    gpu_pool.py            # GPU resource pool — device enumeration, VRAM monitoring, CUDA flush, allocation gating, multi-GPU selection
    request_estimator.py   # Per-request context estimation — token counting, web tools budget, context bucket selection, KV VRAM forecasting
    hardware.py            # GPU detection and VRAM management
    model_loader.py        # Model weight loading with quantization
    model_registry.py      # Model type detection and VRAM estimation
    inference.py           # Token counting, thinking blocks, response cleaning
    knowledge.py           # RAG knowledge base with ContextEngine
    rag.py                 # Retrieval-augmented generation pipeline
    health.py              # System health checks and diagnostics
    resilience.py          # OOM recovery and crash resilience
    session.py             # Session save/load with metadata
    prompts.py             # System prompt builders
    code_mode.py           # Code execution mode
    progress.py            # Progress tracking
    tool_protocol.py       # Agent tool execution protocol
    logging_config.py      # Structured logging
    services/              # Shared multimodal service layer
      __init__.py          # Singleton get_service() accessor
      multimodal_service.py # Pipeline caching, VRAM eviction, cancellation
      file_manager.py      # File upload/download/generated content management
    pipelines/             # Multi-modal model pipelines (10 types)
      base.py              # Abstract pipeline interface
      registry.py          # Pipeline discovery and factory
      text_gen.py          # Text generation / LLM chat
      image_gen.py         # Text-to-image (SD, SDXL, FLUX)
      image_edit.py        # Image editing (inpaint, upscale)
      vision.py            # Vision models (LLaVA, Qwen-VL)
      shape_3d.py          # 3D generation (ShapE)
      embedding.py         # Embedding models for RAG
      audio.py             # Audio (TTS + STT)
      music.py             # Music generation (MusicGen)
      video_gen.py         # Video generation
  ui/
    cli_assistant.py       # CLI assistant loop with tool execution + multimodal pipelines
    qt_gui.py              # PyQt6 main window (recommended GUI)
    qt_theme.py            # PyQt6 theme system (5 themes, QSS stylesheets)
    qt_workers.py          # QThread workers + TokenBatcher for smooth streaming
    qt_widgets.py          # DropZone, ImageViewer, AudioPlayer, VideoPlayer, MicRecorder, ChatView
    qt_launcher.py         # PyQt6 QApplication setup
    terminal.py            # Terminal utilities
  api/
    server.py              # FastAPI OpenAI-compatible REST API (streaming for both backends, tool execution)
    web_tools.py           # Web search tool extraction and execution (@search, @web_read only)
  tools/
    agent_tools.py         # Shell, Python, web search, file ops, edit (gateway-aware)
    codebase_tools.py      # Code analysis, symbol search, architecture mapping
    tool_cache.py          # LRU cache for tool outputs + SessionMap
  web-gateway/
    Dockerfile             # Python 3.12-slim container (~150 MB)
    main.py                # FastAPI proxy: search, fetch, download, quarantine
    sanitizer.py           # Content extraction + prompt injection detection
    config.py              # URL filtering, rate limits, size limits, optional auth
    requirements.txt       # fastapi, trafilatura, httpx, slowapi
    searxng/
      settings.yml         # SearXNG API-only config (8 search engines)
      limiter.toml         # SearXNG rate limiting
  webgpu/
    src/
      main.ts              # WebGPU initialization, model loading, and chat UI
      engine/
        gpu-device.ts      # WebGPU adapter/device initialization
        buffers.ts         # GPU buffer create, read, write utilities
        compute.ts         # Shader compilation, pipeline caching, dispatch
        kernel-tests.ts    # GPU kernel correctness tests (15 tests)
        forward-pass.ts    # Full transformer forward pass orchestrator
        generate.ts        # Autoregressive generation loop with sampling
        inference.ts       # Top-level session orchestrator (load → chat)
        turboquant-pipeline.ts  # TurboQuant encode/decode pipeline manager
      model/
        model-config.ts    # HF config.json parser (Qwen/Llama/Mistral/Phi)
        tokenizer.ts       # BPE tokenizer via @huggingface/transformers
        weight-loader.ts   # SafeTensors download → parse → GPU upload
        safetensors.ts     # SafeTensors binary format parser (F32/F16/BF16)
        hf-hub.ts          # HuggingFace Hub API client
        cache.ts           # Browser IndexedDB cache for model weights
        turboquant.ts      # TurboQuant math (rotation matrix, codebook, CPU reference)
      shaders/             # WGSL compute kernels (15 kernels)
        matmul.wgsl        # f32/BF16 tiled matmul with Kahan summation
        matmul_q4.wgsl     # INT4 GPTQ dequant matmul (per-weight g_idx actorder)
        matmul_q8.wgsl     # INT8 dequant matmul (verified correct)
        matmul_e8.wgsl     # E8 2-bit codebook matmul (untested)
        hadamard.wgsl      # Fast Walsh-Hadamard transform
        rmsnorm.wgsl       # RMSNorm with (1+w) support, f32 accumulators
        attention.wgsl     # Fused QKV attention with stable softmax
        ssm_step.wgsl      # Gated DeltaNet recurrence kernel
        # + rope, embed, elementwise, conv1d, group_norm, l2norm, turboquant
      utils/               # Metrics reporting
    server/
      dev-server.ts        # Express metrics + WebSocket hub
  control-center/            # Electron desktop dashboard (6 panels)
    src/
      main/
        main.ts            # Electron window, tray, IPC registration
        preload.ts         # contextBridge typed API for renderer
        ipc-handlers.ts    # Central IPC router for all panels
        services/          # Service manager (spawn, kill, port-based adopt)
        logs/              # Log aggregator + ring buffer (10K lines)
        quantization/      # Quantize runner (drives quantize_gptq.py)
        models/            # Model scanner (reads models/ directory)
        docker/            # Docker CLI wrapper (no npm deps)
        cluster/           # WebSocket client + time-series state
        state/             # JSON persistence in userData
      renderer/
        panels/            # 6 panel UIs (services, logs, quantize, models, docker, cluster)
        components/        # Shared UI (modal, toast, progress bar, mini graph, wizard steps)
        styles/            # Dark theme (--bg: #0f111a, --accent: #00f0ff)
  scripts/                   # Quantization & diagnostic tools
    quantize_gptq.py       # GPTQ v2 quantizer (INT4/INT8/E8, KLT, recipes)
    diagnose_quant_quality.py  # Layer-by-layer quantization diagnostic
    validate_klt.py        # KLT rotation fidelity validator
    test_ppl.py            # Perplexity tester
    e8_codebook.py         # E8 lattice codebook generator
  recipes/                   # Quantization recipes (per-layer precision)
  tests/                     # Pytest test suite (12 modules, 110 tests)
  knowledge/                 # RAG knowledge bases (reference + workspaces)
  models/                    # Local model cache (auto-discovered)
  sessions/                  # Saved conversations
  output/                    # Generated outputs (images, audio, 3D, video)
  logs/                      # Application logs
```

See [LEARNING.md](LEARNING.md) for a deep-dive walkthrough of the architecture, GPU compute pipelines, and custom WGSL kernel design.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ARTIFEX_API_KEYS_FILE` | *(none)* | Hashed API key file, one key per device (`python -m core.api_keys`). |
| `ARTIFEX_API_KEY` | *(none)* | A single plaintext API key (older setup; the key file is preferred) |
| `ARTIFEX_TRUST_REMOTE_CODE` | *(off)* | `1` lets transformers run Python files from a model's own Hugging Face repo when it loads. Off by default: every model Artifex uses has a built-in class. Only turn it on for a model whose repo code you have read, pinned to a commit. |
| `ARTIFEX_BACKEND` | *(auto)* | Backend for the CLI/GUI: `llama_cpp`, `ollama`, `transformers`… Default: `llama_cpp` when PyTorch isn't installed and llama.cpp models are configured, else `transformers`. |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device index (for multi-GPU systems) |
| `CUDA_MODULE_LOADING` | `LAZY` | Deferred CUDA kernel compilation (saves ~300-400 MB VRAM) |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True,garbage_collection_threshold:0.8` | CUDA memory allocation tuning |
| `WEB_GATEWAY_URL` | *(none)* | Web gateway URL for CLI/GUI (e.g., `http://localhost:8080`). For the API server, use `--gateway` flag instead. Auto-set in Docker full profile. |
| `GATEWAY_AUTH_TOKEN` | *(none)* | Optional shared secret for web gateway authentication. When set, all gateway requests must include a matching `X-Gateway-Token` header. The `/health` endpoint is always open (for Docker healthchecks). Leave unset to disable (default). |
| `HF_TOKEN` | *(none)* | HuggingFace auth token for gated models (Qwen3.5, etc.). Enter in the WebGPU UI sidebar or set via browser localStorage. |
| `ARTIFEX_OLLAMA_URL` | `http://localhost:11434` | Ollama server URL. Set to a remote IP for cross-machine inference (e.g., Tailscale). |
| `ARTIFEX_POLICY` | `strict` | Agent sandbox policy level: `strict`, `moderate`, `permissive`, or `auto`. See [Sandbox](#sandbox--autonomous-execution-safety). |
| `ARTIFEX_AGENT_KEY` | *(none)* | Required to use `ARTIFEX_POLICY=auto`. Without it, auto falls back to strict. |
| `ARTIFEX_MAX_AGENT_ROUNDS` | `80` | Max consecutive agent loop iterations before forced stop. |
| `ARTIFEX_DRY_RUN` | *(off)* | Set to `1` to evaluate actions without executing (log-only mode). |
| `ARTIFEX_CAPABILITIES` | *(all)* | Comma-separated action types to allow (e.g., `read_file,glob,grep` for read-only). Empty = all. |
| `ARTIFEX_EGRESS_MODE` | `open` | Network egress control: `open`, `allowlist`, or `denylist`. |
| `ARTIFEX_EGRESS_ALLOW` | *(none)* | Comma-separated allowed domains (for `allowlist` mode). |
| `ARTIFEX_EGRESS_DENY` | *(none)* | Comma-separated blocked domains (for `denylist` mode). |
| `ARTIFEX_HEALTH_TIMEOUT` | `120` | Seconds to wait for llama-server health check. |
| `ARTIFEX_REASONING_EFFORT` | `medium` | Reasoning effort for llama.cpp thinking requests that don't choose one (Qwen3.8's template would otherwise use `xhigh`). `none` sends nothing. A model entry's `reasoning_effort` key and a per-request `options.reasoning_effort` take precedence. |
| `ARTIFEX_MAX_CMD_TIMEOUT` | `300` | Max seconds for agent shell command execution. |
| `ARTIFEX_GATE_INTERVAL` | `5` | Pause for human review every N agent rounds (0 = disabled). |
| `ARTIFEX_GATE_MAX_ACTIONS` | `25` | Max total actions per session before mandatory pause. |
| `ARTIFEX_GATE_RISK_BUDGET` | `15` | Cumulative risk points before pause (SAFE=0, LOW=1, MED=2, HIGH=4, CRIT=8). |
| `ARTIFEX_SANDBOX_ROOTS` | *(project + temp)* | Additional allowed directories for the filesystem sandbox (path-separated). |
| `ARTIFEX_SANDBOX_DENY` | *(none)* | Additional denied path patterns for the filesystem sandbox (path-separated). |
| `ARTIFEX_RATCHET_EXTRA` | *(none)* | Additional protected paths the agent cannot modify (path-separated). |
| `ARTIFEX_VL_MAX_PIXELS` | `1003520` (`1280*28*28`) | Per-image pixel cap for the transformers VL path. PIL/data-URL inputs above the cap are LANCZOS-downscaled before the processor sees them, keeping vision-token counts (and SDPA attention scratch) bounded. HTTP URLs bypass. Set higher only if you have VRAM headroom. |

> **Note on environment variables in PowerShell:** Use `$env:VAR = "value"` syntax (not `set VAR=value` which is CMD-only). For the API server, the `--gateway` flag avoids env var hassles entirely.

### Context Profiles

| Profile | Max Input | Max Output | History | Knowledge Budget | Use Case |
|---------|-----------|------------|---------|-----------------|----------|
| STANDARD | 10,000 tokens | 1,536 tokens | 6,000 tokens | 550 tokens | TIGHT/COMFORTABLE GPUs |
| HIGH | 14,000 tokens | 2,048 tokens | 10,000 tokens | 750 tokens | ABUNDANT GPUs (24+ GB) |

Switch profiles in the CLI with `/context STANDARD` or `/context HIGH`.

### Modes

| Mode | Temperature | Max Tokens | Thinking | Use Case |
|------|-------------|------------|----------|----------|
| ASSISTANT | 0.7 | 2048-4096 (by tier) | Enabled | General conversation and tool use |
| CODE | 0.2 | 4096-8192 (by tier) | Enabled | Code generation and analysis |

---

## Sandbox — Autonomous Execution Safety

The sandbox subsystem (`core/sandbox/`) is a 12-module defense-in-depth stack that controls what the agent can do when it auto-executes actions. It sits between the model's proposed actions and the actual execution, enforcing policy, auditing, and safety checks.

### Policy Levels

| Level | Behavior | When to use |
|-------|----------|-------------|
| **strict** (default) | Every action requires human confirmation | Normal interactive use — existing behavior |
| **moderate** | Read-only actions (glob, grep, read_file) auto-execute; writes and shell need confirmation | Recommended for daily use — saves clicks on safe reads |
| **permissive** | Up to MEDIUM risk auto-executes (including edits and Python); only shell and downloads need confirmation | Trusted tasks where you want speed |
| **auto** | Everything auto-executes (requires `ARTIFEX_AGENT_KEY`) | Fully autonomous agent runs — use with gates and audit |

Set via `ARTIFEX_POLICY` in your `.env` file.

### Sandbox Environment Variables

For a typical development setup, add these to your `.env`:

```env
ARTIFEX_POLICY=moderate
ARTIFEX_MAX_AGENT_ROUNDS=80
```

Everything else has safe defaults. See the full [Environment Variables](#environment-variables) table for all options.

### Sandbox Components

| Module | What it does |
|--------|-------------|
| **Policy engine** | Central gatekeeper. Classifies actions by risk (SAFE/LOW/MEDIUM/HIGH/CRITICAL) and evaluates against policy level. |
| **Filesystem sandbox** | Restricts file access to the project directory and temp. Blocks `.ssh`, `.env`, credentials, etc. |
| **Subprocess sandbox** | Blocks dangerous commands (netcat, sudo, base64 decode, crontab, etc.). Scrubs secrets from child process environment. |
| **Capabilities** | Per-session action type permissions. Restrict to `read_file,glob,grep` for read-only agent runs. |
| **Audit log** | Append-only JSONL log of every action with timestamps, risk levels, and outcomes. Stored in `sessions/audit/`. |
| **Dry-run mode** | Set `ARTIFEX_DRY_RUN=1` to log what the agent *would* do without executing anything. |
| **Human gates** | Configurable pause checkpoints: every N rounds, after N total actions, or when cumulative risk exceeds a budget. |
| **Output validator** | Detects prompt injection and obfuscation in model output before execution (ChatML tokens, role manipulation, hex payloads, etc.). |
| **Egress policy** | Controls which URLs/domains the agent can access. Open by default; switch to allowlist or denylist mode. |
| **Self-modification ratchet** | Prevents the agent from editing sandbox code, config, CI workflows, or `.env` files. |
| **Circuit breakers** | Trips on high error rates, repeated identical actions, or rate-limit violations. Auto-resets after cooldown. |

All hooks install automatically at startup. In strict mode (default), behavior is identical to pre-sandbox — the hooks classify and log but all actions still prompt for confirmation.

---

## Security

- All servers bind to `127.0.0.1` — not accessible from LAN or internet
- Dangerous command patterns blocked (rm -rf, format, registry edits, shutdown, etc.)
- API key authentication via `ARTIFEX_API_KEY` environment variable
- Ollama communication stays on localhost:11434
- WebGPU Vite and metrics servers locked to localhost
- Docker network isolation — main AI container has no internet access (full profile)
- Optional gateway authentication via `GATEWAY_AUTH_TOKEN` — shared secret between Artifex and the web gateway. Disabled by default; enable if you expose port 8080 to the network.
- Edit operations validate syntax before applying changes
- **Web content sandboxing:**
  - Content sanitized via trafilatura before reaching the model
  - Prompt injection detection with 20+ patterns (instruction override, role manipulation, delimiter attacks, encoded content, data exfiltration)
  - Downloads quarantined in tmpfs (RAM-backed, never on disk, auto-deleted)
  - URL filtering blocks private IPs, metadata endpoints, dangerous schemes, and high-abuse TLDs
  - Executable file extensions (.exe, .bat, .ps1, .dll, etc.) blocked from download
  - Rate limiting on all web operations (search, fetch, download)
  - Session cleanup wipes quarantine on `/clear` and `/cleanup`

---

## Testing

```bash
# Run the full test suite (440 tests)
python -m pytest

# Verbose with short tracebacks
python -m pytest tests/ -v --tb=short

# Run specific modules
python -m pytest tests/test_config.py -v         # Config, GPU tiers, modes
python -m pytest tests/test_pipelines.py -v       # Pipeline registry and contracts
python -m pytest tests/test_knowledge.py -v       # Knowledge base CRUD + ContextEngine
python -m pytest tests/test_agent_tools.py -v     # Agent tool extraction
python -m pytest tests/test_inference.py -v       # Think filtering, history compression
python -m pytest tests/test_session.py -v         # Session save/load
python -m pytest tests/test_resilience.py -v      # OOM recovery
python -m pytest tests/test_health.py -v          # Health checks
python -m pytest tests/test_model_registry.py -v  # Model type detection
python -m pytest tests/test_tool_cache.py -v      # Cache and SessionMap

# Sandbox tests (184 tests)
python -m pytest tests/test_sandbox_policy.py -v          # Policy engine
python -m pytest tests/test_sandbox_fs.py -v              # Filesystem sandbox
python -m pytest tests/test_sandbox_proc.py -v            # Subprocess sandbox
python -m pytest tests/test_sandbox_capabilities.py -v    # Capability permissions
python -m pytest tests/test_sandbox_audit.py -v           # Audit log + replay
python -m pytest tests/test_sandbox_dry_run.py -v         # Dry-run mode
python -m pytest tests/test_sandbox_human_gate.py -v      # Human gates
python -m pytest tests/test_sandbox_output_validator.py -v # Output validation
python -m pytest tests/test_sandbox_egress.py -v          # Network egress policy
python -m pytest tests/test_sandbox_ratchet.py -v         # Self-modification ratchet
python -m pytest tests/test_sandbox_circuit_breaker.py -v # Circuit breakers
python -m pytest tests/test_sandbox_integration.py -v     # Full stack integration

# WebGPU type-check
cd webgpu && npx tsc --noEmit

# WebGPU production build
cd webgpu && npx vite build

# WebGPU kernel tests — run in browser via "Run GPU Tests" button
cd webgpu && npm run dev
```

---

## Troubleshooting

### "No CUDA GPU detected"
- Make sure NVIDIA drivers are installed: `nvidia-smi` should show your GPU
- Reinstall PyTorch with the correct CUDA version for your card

### "Out of memory" (OOM)
- Try `/refresh` in the CLI to compress history and free VRAM
- Switch to a smaller model or use Ollama with a pre-quantized model
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (done automatically)

### "Ollama not reachable"
- Run `python setup_ollama.py --status` to check the server
- Start Ollama manually: `ollama serve`
- Make sure a model is pulled: `ollama pull qwen3.5:9b`

### Models not showing in GUI/CLI
- Models must be in the `models/` directory (or shared model paths)
- Each model needs a `config.json` for type detection
- Run `python download_model.py --list` to see what's installed

### WebGPU not working in browser
- Use Chrome 113+ or Edge 113+
- Enable `chrome://flags/#enable-unsafe-webgpu`
- Check that your GPU supports WebGPU (most discrete GPUs from 2018+ do)

### Web gateway not working
- Make sure Docker Desktop is running: the whale icon should be in your system tray
- Start the gateway: `docker compose up`
- Check health: `curl http://localhost:8080/health`
- If SearXNG shows "unreachable", wait 15-20 seconds for it to initialize
- Without the gateway, Artifex falls back to direct DuckDuckGo search automatically

### llama-server crashes or "Connection forcibly closed"
- `ConnectionResetError [WinError 10054]` means llama-server dropped the connection — usually an OOM crash
- Check VRAM: 256K context with UD-Q4_K_XL (17.6 GB) overflows 24 GB cards. Switch to Q4_K_M (16.8 GB)
- For heavy tool-call pipelines, use the 8K-specd config — 256K has only 1 KV slot and no headroom for concurrent requests
- The engine retries once automatically; if the server is truly down, you'll get a clear "llama-server is not responding" error
- **Crash-loop protection**: The GPU resource pool (`core/gpu_pool.py`) automatically flushes stale CUDA contexts (`cuDevicePrimaryCtxReset`), kills orphaned llama-server processes, and polls nvidia-smi for free VRAM before allowing a relaunch. After an unclean server death, Windows WDDM takes 2-5 seconds to reclaim VRAM — the VRAM gate waits for this automatically instead of crash-looping
- **Startup retry**: If the server segfaults during model loading (exit code `0xC0000005` — common after unclean CUDA shutdowns), the engine retries once with a 3-second backoff and VRAM re-check
- If your computer freezes: VRAM overallocation causes Windows WDDM to virtual-swap GPU memory, locking the desktop compositor. Kill the llama-server process (`taskkill /f /im llama-server.exe`) from Task Manager

### Windows Firewall popup
- All servers default to `127.0.0.1` — you should NOT see a firewall prompt
- If you do, deny the request — nothing needs network access

---

## Requirements

### Python (core)

- Python 3.11+
- PyTorch with CUDA (12.4 for RTX 30xx/40xx, 12.8 for RTX 50xx)
- transformers >= 5.2.0
- bitsandbytes >= 0.49.0
- accelerate >= 1.6.0
- numpy >= 1.24.0
- diffusers >= 0.30.0 (for image/3D/video pipelines)
- PyQt6 >= 6.11 (for GUI mode)
- FastAPI + uvicorn (for API server mode)
- pytest >= 8.0.0 (for testing)

### Node.js (WebGPU engine)

- Node.js 18+
- TypeScript 5.7+
- Vite 6+
- Chrome/Edge with WebGPU support

### Optional

- Ollama — for pre-quantized model support (qwen3.5:9b, qwen3:8b, etc.)
- librosa + soundfile — for audio processing
- scipy — for audio file output (WAV writing)
- sentence-transformers — for embedding models
- Docker + NVIDIA Container Toolkit — for container deployment

---

## Acknowledgments

> *"For from him and through him and for him are all things. To him be the glory forever! Amen."*
> — Romans 11:36 (NIV)

First and foremost, all praise and glory to **God** through **Jesus Christ**. Every good gift comes from above, and this work is no exception.

### Frameworks & Libraries

- **[PyTorch](https://pytorch.org/)** — Meta AI — deep learning framework powering all GPU inference
- **[HuggingFace Transformers](https://huggingface.co/docs/transformers)** — HuggingFace — model loading, tokenization, and inference
- **[HuggingFace Diffusers](https://huggingface.co/docs/diffusers)** — HuggingFace — image, video, and 3D generation pipelines
- **[HuggingFace Accelerate](https://huggingface.co/docs/accelerate)** — HuggingFace — multi-GPU support and memory-efficient loading
- **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)** — bitsandbytes-foundation — NF4 and INT8 quantization
- **[safetensors](https://github.com/huggingface/safetensors)** — HuggingFace — safe model weight serialization
- **[Ollama](https://ollama.com/)** — Ollama — local model serving with pre-quantized GGUF models
- **[FastAPI](https://fastapi.tiangolo.com/)** — Sebastian Ramirez — REST API framework
- **[Uvicorn](https://www.uvicorn.org/)** — Encode — ASGI server
- **[FreeSimpleGUI](https://github.com/spyoungtech/FreeSimpleGUI)** — desktop GUI framework
- **[Vite](https://vite.dev/)** — Evan You / Vite team — frontend build tool for WebGPU engine
- **[TypeScript](https://www.typescriptlang.org/)** — Microsoft — typed JavaScript for WebGPU engine
- **[Express](https://expressjs.com/)** — OpenJS Foundation — metrics dev server
- **[NumPy](https://numpy.org/)** — NumPy team — numerical computing for embeddings and RAG
- **[Pillow](https://python-pillow.org/)** — Pillow contributors — image processing
- **[DuckDuckGo Search](https://github.com/deedy5/duckduckgo_search)** — deedy5 — web search integration (fallback)
- **[SearXNG](https://github.com/searxng/searxng)** — SearXNG team — self-hosted meta-search engine (primary search via gateway)
- **[trafilatura](https://github.com/adbar/trafilatura)** — Adrien Barbaresi — web content extraction and sanitization
- **[HTTPX](https://github.com/encode/httpx)** — Encode — async HTTP client for the web gateway
- **[SlowAPI](https://github.com/laurentS/slowapi)** — Laurent Savaete — rate limiting for FastAPI
- **[Transformers.js](https://github.com/huggingface/transformers.js)** — HuggingFace — JavaScript tokenizer and model inference (used for BPE tokenization in WebGPU engine)

### AI Models & Research

- **[Qwen](https://github.com/QwenLM/Qwen)** — Alibaba Cloud / Qwen Team — Qwen3.5, Qwen3, Qwen2.5-Coder, Qwen-VL models
- **[Stable Diffusion / SDXL](https://stability.ai/)** — Stability AI — text-to-image generation
- **[FLUX](https://blackforestlabs.ai/)** — Black Forest Labs — text-to-image generation
- **[ShapE](https://github.com/openai/shap-e)** — OpenAI — text-to-3D mesh generation
- **[MusicGen](https://github.com/facebookresearch/audiocraft)** — Meta AI / FAIR — music generation
- **[Bark](https://github.com/suno-ai/bark)** — Suno AI — text-to-speech
- **[Whisper](https://github.com/openai/whisper)** — OpenAI — speech recognition
- **[LLaVA](https://llava-vl.github.io/)** — University of Wisconsin-Madison / Microsoft — vision-language models
- **[Llama](https://ai.meta.com/llama/)** — Meta AI — large language models
- **[Mistral](https://mistral.ai/)** — Mistral AI — language models
- **[Gemma](https://ai.google.dev/gemma)** — Google DeepMind — language models
- **[Phi](https://huggingface.co/microsoft/phi-3-mini-4k-instruct)** — Microsoft Research — small language models
- **[DeepSeek](https://www.deepseek.com/)** — DeepSeek AI — language models
- **[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)** — HuggingFace — small language models (used for WebGPU testing)
- **[CogVideoX](https://github.com/THUDM/CogVideo)** — Tsinghua University / THUDM — video generation
- **[BERT](https://github.com/google-research/bert)** — Google Research — embedding models
- **[Sentence Transformers](https://www.sbert.net/)** — UKP Lab, TU Darmstadt — embedding models for RAG

### Algorithms & Research

- **[TurboQuant](https://arxiv.org/abs/2504.19874)** — Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni et al. (Google Research) — Online vector quantization for KV cache compression with near-optimal distortion rate (ICLR 2026). Our implementation includes the full two-stage pipeline (PolarQuant + QJL) with an asymmetric attention kernel that applies the QJL inner product correction directly during score computation, avoiding the quality loss of naive decode-then-attend.
- **[PolarQuant](https://arxiv.org/abs/2502.00527)** — Google Research — MSE-optimal scalar quantization via random orthogonal rotation (AISTATS 2026). Stage 1 of TurboQuant.
- **[QJL](https://github.com/amirzandieh/QJL)** — Amir Zandieh et al. — 1-bit quantized Johnson-Lindenstrauss transform for unbiased inner product estimation (AAAI 2025). Stage 2 of TurboQuant. The asymmetric estimator `<q, k̂> + ||k||·||r||·√(π/2)/√d · <S·Π·q, sign(S·r)>` is implemented as a dedicated WGSL attention kernel.
- **[Lloyd-Max quantizer](https://en.wikipedia.org/wiki/Lloyd%27s_algorithm)** — Stuart Lloyd (Bell Labs, 1957/1982) — Optimal scalar quantization for known distributions. Our hardcoded codebook centroids and thresholds for N(0,1) match the Lloyd-Max optimal values.

### Validation & Reference Implementations

- **[tonbistudio/TurboQuant](https://github.com/tonbistudio/TurboQuant)** — tonbistudio — PyTorch reference implementation with Lloyd-Max codebook computation and real-model KV validation on Qwen2.5-3B. Their MSE measurements (3-bit: 0.034, 4-bit: 0.009) and the critical insight that naive decode-then-attend produces garbage (23-44% per-vector error) motivated our asymmetric attention kernel. Their `asymmetric_attention_scores()` in `compressors.py` served as algorithmic reference for the QJL inner product correction.

### Standards & Specifications

- **[WebGPU](https://www.w3.org/TR/webgpu/)** — W3C GPU for the Web Working Group — browser GPU compute API
- **[WGSL](https://www.w3.org/TR/WGSL/)** — W3C — WebGPU Shading Language
- **[@webgpu/types](https://github.com/gpuweb/types)** — W3C GPU for the Web CG — TypeScript type definitions

### Tools & Infrastructure

- **[NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit)** — NVIDIA — GPU computing platform
- **[Docker](https://www.docker.com/)** — Docker Inc. — containerization
- **[NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit)** — NVIDIA — GPU support in Docker
- **[pytest](https://docs.pytest.org/)** — Holger Krekel and pytest contributors — testing framework

---

## Acknowledgements

- **TurboQuant** (Google, ICLR 2026, arXiv:2504.19874) — PolarQuant + QJL KV cache compression algorithm. Our WebGPU and PyTorch implementations are based on the original paper.
- **TurboQuant+** ([TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus)) — Key findings that improved our implementation: asymmetric K/V compression ("V compression is free"), boundary layer protection (first/last 2 layers at full precision), and Walsh-Hadamard rotation replacing random orthogonal matrices. These improvements are integrated into both the WebGPU WGSL shaders and the PyTorch `TurboQuantCache`.

---

## License

Artifex Assistant V5 — Universal Local AI Hosting Platform.
