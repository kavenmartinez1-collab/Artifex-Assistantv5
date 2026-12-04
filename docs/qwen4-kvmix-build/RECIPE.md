# Qwen4-35B-A3B: dual-GPU llama.cpp build with asymmetric KV (q8_0 K / q4_0 V)

Built 2026-12-04. Lets the cross-vendor (CUDA0 5060 Ti + ROCm0 6700 XT) qwen4 server run
flash-attention with **8-bit keys + 4-bit values** — ~33 KB/token KV vs ~44 KB at q8/q8, i.e.
~98K → ~130K context at the same memory, keys full precision. **Proven**: model loads + generates
(17+26→43) with `-ctk q8_0 -ctv q4_0` across both GPUs.

## Why a rebuild was needed
The stock FA kernels are compiled only for *symmetric* KV pairs (`q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16`).
Mixed `q8_0-q4_0` has no kernel unless added to `GGML_CUDA_FA_QUANTS` and recompiled — for BOTH the
CUDA and HIP backends (the server loads both as plugins).

## Source
Upstream `ggml-org/llama.cpp` **master** (commit 7a7142b20 or later). This commit range has:
- the `qwen4exp` arch + sparse FA, AND
- the **`qwen4` pre-tokenizer** (added upstream ~2026-12-03 with the real Qwen4 release;
  maps to `LLAMA_VOCAB_PRE_TYPE_QWEN35`). Earlier commits (e.g. 3cf03257f) build but then fail with
  `unknown pre-tokenizer type: 'qwen4'`.
Worktree used: `git worktree add --detach C:\AI\llama-src-qwen4-latest origin/master`

## The four gotchas (each cost a build cycle)
1. **`GGML_CUDA_FA_QUANTS` += `q8_0-q4_0`** — the actual feature (one CMake list entry; codegen auto-
   generates the kernel). Drop `f8_e4m3` from the list — this source rejects it.
2. **`GGML_BACKEND_DL=ON`** — REQUIRED so one server loads both a CUDA and a HIP backend plugin.
   Without it only ROCm0 registered ("invalid device: CUDA0").
3. **`nvml.h`** — latest master `#include <nvml.h>` (CUDA-only, brand detection, runtime-dlopen'd).
   This CUDA 12.8 install ships no `nvml.h`; use the minimal stub (`nvml-stub-nvml.h` here → put on
   INCLUDE as `nvml.h`). Enum values match NVIDIA's ABI; even if off, non-fatal (brand→fp32-acc choice).
4. **`mt.exe` on PATH** — the server link needs the Windows SDK manifest tool
   (`C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64`).

## Toolchains
- HIP: self-contained ROCm clang in `C:\AI\flash-next-test\Strata\.rocm-win\...\_rocm_sdk_devel`, GPU `gfx1031`.
- CUDA: VS2022 BuildTools MSVC host + CUDA **12.8** nvcc, arch `120` (sm_120a). Original linked CUDA 13.5
  (not installed) → ship `cudart64_12`/`cublas64_12`/`cublasLt64_12` in the runtime dir.
- Generator: Ninja (`C:\AI\flash-next-test\Strata\.venv\Scripts\ninja.exe`), `BUILD_SHARED_LIBS=ON`,
  `GGML_NATIVE=OFF`, `LLAMA_CURL=OFF`, Release.

## Steps (scripts in this dir)
1. HIP: `cmake -S <src> -B C:\AI\llama-kvmix-hip2 ...` then `build-hip2.ps1` (ninja llama-server).
   NOTE build-hip2.ps1 PATH already includes the Windows Kits bin (for mt.exe).
2. CUDA: `cuda-configure2.bat` then `cuda-build2.bat` (sets INCLUDE=C:\AI\nvml-stub; ninja ggml-cuda).
3. Assemble runtime `C:\AI\llama-kvmix-run`: all of `llama-kvmix-hip2\bin\*` + `llama-kvmix-cuda2\bin\ggml-cuda.dll`
   + ROCm runtime (`amdhip64_7.dll`,`amd_comgr.dll`,`rocm_kpack.dll`) + CUDA 12.8 runtime dlls.
4. Launch: `test-kvmix.ps1` (`--device CUDA0,ROCm0 -ts 13,27 -ctk q8_0 -ctv q4_0 ...`), or
   `start-qwen4.ps1 -KvValues q4 -AsymBuild <this runtime> ...` (it switches between q8/q8 and q8/q4).

## Quality check (done 2026-12-04)
`kv-quality-check/`: `kv_probe.py` runs 5 greedy prompts (math, code, facts, a needle in 40K tokens of
source, a 40K summary) and saves top-10 probs; `kv_compare.py A.json B.json` reports where outputs diverge,
mean KL, needle answers and speed. Run the same config twice first (noise baseline). Results are in
`../MULTI_GPU_CROSS_VENDOR.md`: q8/q8 loads are token-identical; q8/q4 rewords but kept 5/5 answers correct,
at the same speed. Default stays q8/q8; q8/q4 when you need more context.

## Status
- WORKING runtime: `C:\AI\llama-kvmix-run`. Original b12973 DLLs backed up at
  `C:\AI\llama-b12973-bench\dll-backup-2026-12-04`.
- The "~10 GB host-RAM mirror" turned out to be memory-mapped, reclaimable weight pages (an EmptyWorkingSet
  trim moved them to standby with commit charge unchanged), not a duplicate. Nothing to fix.
- Pass ONE `-ot` (comma-separated rules): recent builds keep only the last `-ot` and warn about it. With two,
  the experts-to-RAM rule was dropped and the 12 GB card spilled 1.6 GB into shared RAM (27 vs 43 t/s).
