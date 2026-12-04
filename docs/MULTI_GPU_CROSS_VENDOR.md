# Running one llama.cpp server across an NVIDIA **and** an AMD GPU

Most setups make you pick one vendor. But llama.cpp's backends are **loadable plugins**, so you can
pool an NVIDIA (CUDA) card and an AMD (ROCm/HIP) card into a **single** `llama-server` and split one
model across both — great for squeezing a big MoE onto two cheaper/older cards, or just using whatever
you already own. This doc generalizes a working setup (a 5060 Ti + a 6700 XT running a 35B MoE); swap in
your own GPU architectures.

> A concrete, scripted worked example lives in [`docs/qwen4-kvmix-build/`](qwen4-kvmix-build/RECIPE.md).

## The one idea that makes it work: `GGML_BACKEND_DL=ON`
Build llama.cpp with **`-DGGML_BACKEND_DL=ON`**. That turns each GGML backend into a separate DLL/`.so`
(`ggml-cuda`, `ggml-hip`, `ggml-cpu`, …) that `ggml-base` loads at runtime. Drop a CUDA-built
`ggml-cuda.dll` **and** a HIP-built `ggml-hip.dll` next to one `llama-server` and it registers **both**
devices. Without this flag a build links exactly one backend and you only ever see one vendor
(`invalid device: CUDA0` is the classic symptom of a missing/forgotten plugin).

## Build it (two backend builds, one set of DLLs)
You compile each backend **separately** (they need different toolchains), then combine. Build **both from
the exact same llama.cpp commit** — the plugin ABI must match `ggml-base`.

1. **CUDA backend** (needs the CUDA toolkit + a host compiler, e.g. MSVC on Windows):
   ```
   cmake -S <llama.cpp> -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON \
     -DCMAKE_CUDA_ARCHITECTURES=<your sm, e.g. 86 for a 3060, 120 for a 50-series>
   ninja -C build-cuda ggml-cuda
   ```
2. **HIP/ROCm backend** (needs ROCm + its clang):
   ```
   cmake -S <llama.cpp> -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DGGML_HIP=ON -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON \
     -DGPU_TARGETS=<your gfx, e.g. gfx1030 for RX 6800, gfx1031 for RX 6700 XT> \
     -DCMAKE_C_COMPILER=<rocm clang> -DCMAKE_CXX_COMPILER=<rocm clang++>
   ninja -C build-hip llama-server     # builds ggml-base/cpu/hip + the server
   ```
3. **Assemble one folder**: the HIP build's `llama-server` + `ggml-base`/`ggml-cpu`/`ggml-hip`, plus the
   CUDA build's `ggml-cuda`, plus each vendor's **runtime** libraries (CUDA `cudart`/`cublas`/`cublasLt`
   of the version you built against; ROCm `amdhip64`/`amd_comgr`). Keep the CUDA runtime DLL **version**
   matching your toolkit (e.g. build with CUDA 12.x → ship `cudart64_12.dll`).

### Gotchas we hit (so you don't)
- **`nvml.h` missing** on newer llama.cpp + a trimmed CUDA install: it's only used for GPU brand detection,
  resolved at runtime via `dlopen`. A ~40-line stub header (see `docs/qwen4-kvmix-build/nvml-stub-nvml.h`)
  on the include path is enough; the real `nvml.dll` from the driver does the work.
- **`mt.exe` not found** at link time (Windows): put the Windows SDK bin
  (`...\Windows Kits\10\bin\<ver>\x64`) on `PATH`.
- **Mismatched commits** between the two backend DLLs and `ggml-base` → load failures. Build all three
  from one checkout.
- **`f8_e4m3` rejected** in `GGML_CUDA_FA_QUANTS` on some trees — drop it; it's optional.

## Run it
```
llama-server -m model.gguf --device CUDA0,ROCm0 -ngl 99 -ts <cuda_frac>,<rocm_frac> \
  -ot "<regex>=CPU" -fa on ...
```
- `--device CUDA0,ROCm0` selects both. `--list-devices` should show both before you load a model.
- **`-ts A,B`** splits the model by those weights (e.g. `-ts 13,27` ≈ put ~⅓ on the smaller card, ⅔ on the
  bigger). Tune so neither card OOMs; watch each card's VRAM and nudge the ratio.
- **`-ot "<pattern>=CPU"`** keeps chosen tensors on the CPU — for MoE, pushing the big routed-expert
  tensors or a large embedding table to RAM is how you fit a model bigger than your combined VRAM. Pass
  **one** `-ot` with comma-separated patterns (repeated `-ot` flags: only the last is honored on recent builds).
  We got bitten by this: with two `-ot` flags the experts rule was silently dropped, so the 12 GB card held
  1.6 GB more than it had and Windows quietly spilled it into **shared system memory**. Nothing crashed;
  decode just ran at 27 tok/s instead of 43, and it varied from load to load.

### Check for silent VRAM spill (Windows)
Windows doesn't fail when a GPU runs out of VRAM. It pages the excess into system RAM over PCIe, which is
much slower. After loading, check each card's **shared** usage. More than ~0.3 GB means you're spilling:
```
(Get-Counter '\GPU Adapter Memory(*)\Shared Usage').CounterSamples | ? CookedValue -gt 200MB
```
Fix it by moving more tensors to RAM (`-ot`), rebalancing `-ts`, or lowering `-c`. Measured on 8 GB + 12 GB
cards at 98K ctx:

| Placement | 12 GB card shared | Decode |
|---|---|---|
| all experts on GPU | 1.64 GB | 27.6 tok/s |
| experts of last 3 layers in RAM | 0.51 GB | 42.8 tok/s |
| **experts of last 5 layers in RAM** | **0.08 GB** | **43.2 tok/s** |

Moving a few experts to RAM costs little on a MoE (only 8 of 256 experts run per token), while spilling
GPU buffers costs a lot.

## Bigger context for free-ish: asymmetric KV quant
KV cache dominates memory at long context. **Keys are more sensitive to quantization than values**, so
quantize values harder and keep keys at 8-bit: `-ctk q8_0 -ctv q4_0` (requires flash attention `-fa on`).
It needs the kernel compiled in — add the pair to the build:
`-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16"`. Rough effect: ~25% smaller KV,
i.e. noticeably more context at the same RAM, with full-precision keys.

**Is it worth it? Measured** (35B-A3B MoE, 98K ctx, greedy; scripts in
[`docs/qwen4-kvmix-build/kv-quality-check/`](qwen4-kvmix-build/kv-quality-check/)):

| | q8 keys / q8 values | q8 keys / q4 values |
|---|---|---|
| Two separate loads, same config | token-identical on every prompt | — |
| Output vs q8/q8 | (reference) | reworded within 0-16 tokens |
| Answers (math, code, facts, needle in 40K of code, 40K summary) | 5/5 correct | 5/5 correct |
| Decode, short / at 40K ctx | 36.5 / 32 tok/s | 38.4 / 31 tok/s |
| Prompt processing at 40K | 689-762 tok/s | 799-801 tok/s |

Always run the **noise baseline** (the same config loaded twice): if it isn't token-identical, a divergence
between configs proves nothing. Here it was, so the q4-values shift is real but didn't change any answer.
Our pick: **q8/q8 at 98K by default**, and q8/q4 at 128K for very long jobs. Check it actually fits,
though (see the spill check below). On our 8 GB + 12 GB pair, 128K at first spilled 0.36 GB on the 8 GB card
(26.6 tok/s). Sending one more layer's experts (layer 0, which sits on that card) to RAM fixed it:

| q8 keys / q4 values, 128K ctx | 8 GB card | 12 GB card | Decode |
|---|---|---|---|
| experts of last 5 layers in RAM | spills 0.36 GB | ok | 26.6 tok/s |
| **+ layer 0's experts in RAM** | **ok** | **ok** | **40.4 tok/s** |
| same, filled to 120K tokens | ok | ok (ends near 11.85 GB) | 23.6 tok/s, 519 tok/s prompt, needle correct |
[`start-qwen4.ps1`](qwen4-kvmix-build/start-qwen4.ps1) switches between them with `-KvValues q8|q4`.

## "My RAM shows 99% used!" — usually fine
With a model loaded, Task Manager / `free` can look maxed. On Windows we confirmed that a large chunk is
**memory-mapped, reclaimable** weight pages, not pinned: trimming the working set moved ~18 GB straight to
the reclaimable standby list (commit charge stayed low), and the model kept running. The number that
actually predicts thrashing is **commit charge**, not "in use". So the OS will hand that RAM to another app
(a game, a 3D tool) on demand — the model just re-reads a few pages from disk. Don't panic at the percentage.

## Images (vision projector) on a split setup
For a model that reads images, llama.cpp loads a separate **vision projector** (`--mmproj mmproj-F16.gguf`).
Two things to know on a mixed pair:
- A GPU projector always goes on the **first** device in `--device`, not wherever there's room. Our first card
  is the 8 GB one, which was already full, so the projector (0.84 GB) spilled 1.2 GB into shared RAM. Shrinking
  the KV cache (q4 values) didn't help, because the space it freed was on the *other* card.
- **`--no-mmproj-offload`** keeps the projector on the CPU. On a 35B-A3B MoE that cost nothing noticeable:

| Projector | Spill | Text decode | New screenshot (771 tokens) |
|---|---|---|---|
| on first GPU | 1.2 GB | 38.4 tok/s | 12.2 s |
| **on CPU** | **none** | **40-44 tok/s** | **11.3 s** |

Repeat images are cached (1-2 s). Both read a test screenshot exactly. `start-qwen4.ps1 -Mmproj <file>` does
this (CPU by default).

## Faster agentic coding: `ngram-mod` speculation
Coding agents re-emit text that's already in the context all the time (rewriting a file, quoting code back).
`--spec-type ngram-mod --spec-ngram-mod-n-max 128` drafts tokens by matching n-grams from the context, and the
model verifies each draft in one batch. You don't need a draft model. Measured on a 35B-A3B MoE split across both
GPUs (98K ctx, temperature 1.0):

| Spec mode | Fresh prose | Rewriting a code file |
|---|---|---|
| none | 41.3 tok/s | 42.1 tok/s |
| **`ngram-mod`** | **41.5 tok/s** | **133 tok/s** (83% of drafts accepted) |
| `draft-mtp,ngram-mod` | 42.5 tok/s | 81 tok/s |

`ngram-mod` costs nothing on new text and gives about 3× on repeated text. Adding the model's MTP head made rewrites
*slower* here, so `ngram-mod` alone is the pick.

## Older / smaller cards
- Set `CMAKE_CUDA_ARCHITECTURES` / `GPU_TARGETS` to **your** arch (older cards need their specific `sm_`/`gfx`).
- If combined VRAM is still short, use a **smaller quant** (IQ3/Q2_K) and lean harder on `-ot …=CPU`.
- Single-vendor works too — the same `GGML_BACKEND_DL` build runs fine on just one card; the cross-vendor
  part is purely additive.

*Not legal/warranty advice; cross-vendor single-process is unofficial. It works, but you own the build.*
