# Launch Qwen4-35B-A3B across an NVIDIA (CUDA0) + AMD (ROCm0) pair, with a choice of KV-cache value precision.
#
#   -KvValues q8  (default)  keys q8_0 + values q8_0. Any llama.cpp build with flash attention.
#   -KvValues q4             keys q8_0 + values q4_0. Needs a build with the q8_0-q4_0 FA kernel
#                            (GGML_CUDA_FA_QUANTS includes q8_0-q4_0; see RECIPE.md) -> pass it as -AsymBuild.
#
# Measured on a 5060 Ti 8 GB + 6700 XT 12 GB, IQ4_XS, 98K ctx (kv-quality-check/, greedy decoding):
#   * Two separate q8/q8 loads were token-identical on every prompt, so differences are real, not noise.
#   * q8/q4 reworded every answer (diverged within 0-16 tokens) but all 5 answers stayed correct,
#     including a needle planted in 40K tokens of source code.
#   * Speed: about the same (+5% short decode, -2% decode at 40K, +5-16% prompt processing).
#   * KV is ~25% smaller: 128K fits with q4 values once layer 0's experts also go to RAM (done automatically
#     below for -Context above 98304). Filled to 120K: no spill, 519 t/s prompt, 23.6 t/s decode, needle correct.
#   Recommendation: q8 at 98K as the default; q4 at 128K for very long jobs (the 12 GB card ends near
#   11.85 GB, so headroom is thin). Check for spill on your cards, see the doc.
#
# Also on: ngram-mod speculation (~3x decode when the model re-emits text already in context).
#
# Images: Qwen4-35B-A3B reads images (and video). Download the vision projector (mmproj-F16.gguf, 0.84 GB, from
# the same GGUF repo) and pass -Mmproj <file>. -MmprojOn cpu (default) keeps it in RAM: llama.cpp puts a GPU
# projector on the FIRST GPU, and on our 8 GB card that spilled 1.2 GB into shared RAM. On the CPU: no spill,
# ~11 s for a new 1024-wide screenshot (771 tokens), 1-2 s for a repeat, text speed unchanged. Use -MmprojOn gpu
# only if your first GPU has ~1 GB free.
param(
    [int]$Context = 98304,
    [int]$Port = 8095,
    [ValidateSet('q8', 'q4')][string]$KvValues = 'q8',
    [Parameter(Mandatory)][string]$Model,         # ...\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    [Parameter(Mandatory)][string]$StockBuild,    # folder with llama-server.exe + ggml-cuda/ggml-hip DLLs
    [string]$AsymBuild = '',                      # same, built with the q8_0-q4_0 kernel (needed for -KvValues q4)
    [Parameter(Mandatory)][string]$RocmBin,       # folder(s) with amdhip64 / amd_comgr DLLs, ';'-separated
    [string]$CudaBin = '',                        # CUDA runtime bin, if not already on PATH
    [string]$Mmproj = '',                         # vision projector (mmproj-F16.gguf); empty = text only
    [ValidateSet('cpu', 'gpu')][string]$MmprojOn = 'cpu'
)
$mm = @('--no-mmproj')
if ($Mmproj) {
    $mm = @('--mmproj', $Mmproj)
    if ($MmprojOn -eq 'cpu') { $mm += '--no-mmproj-offload' }
}
$build = if ($KvValues -eq 'q4') { $AsymBuild } else { $StockBuild }
if (-not $build) { throw "-KvValues q4 needs -AsymBuild (a build with the q8_0-q4_0 flash-attention kernel)" }
$env:PATH = ((@($RocmBin, $CudaBin, $build) | Where-Object { $_ }) -join ';') + ";$env:PATH"
$ctv = if ($KvValues -eq 'q4') { 'q4_0' } else { 'q8_0' }
# Above 98K the bigger KV + compute buffers overflow the 8 GB card, so layer 0's experts (an 8 GB-card layer
# with -ts 13,27) also go to RAM.
$experts = if ($Context -gt 98304) { 'blk\.(0|3[5-9])\.ffn_.*_exps.*=CPU' } else { 'blk\.(3[5-9])\.ffn_.*_exps.*=CPU' }
$srvArgs = @('-m', $Model, '--host', '127.0.0.1', '--port', "$Port", '--device', 'CUDA0,ROCm0', '-ngl', '99', '-fit', 'off',
          # Split tuned for 8 GB + 12 GB cards (re-tune -ts and the layer range for yours). RAM gets the n-gram
          # table (read from disk on demand) and the routed experts of the last 5 layers. ONE comma-joined -ot:
          # llama-server keeps only the LAST -ot. With two -ot flags the experts rule was silently dropped and
          # the 12 GB card spilled 1.6 GB into shared system RAM (27 t/s); with it: no spill, 43 t/s at 98K.
          '-ts', '13,27', '-ot', "per_layer_token_embd=CPU,$experts",
          '--load-mode', 'mmap', '--lazy-mode', 'on', '--no-repack') + $mm + @(
          '-fa', 'on', '-c', "$Context", '-ctk', 'q8_0', '-ctv', $ctv, '-np', '1', '-ub', '512',
          '--jinja', '--reasoning-format', 'deepseek', '--metrics',
          '--spec-type', 'ngram-mod', '--spec-ngram-mod-n-max', '128')
& "$build\llama-server.exe" @srvArgs
exit $LASTEXITCODE
