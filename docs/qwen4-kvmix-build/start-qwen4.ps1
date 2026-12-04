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
#   * KV is ~25% smaller -> roughly 125-130K context in the memory q8/q8 needs for 98K.
#   Recommendation: keep q8 as the default; switch to q4 only when you need the extra context.
#
# Also on: ngram-mod speculation (~3x decode when the model re-emits text already in context).
param(
    [int]$Context = 98304,
    [int]$Port = 8095,
    [ValidateSet('q8', 'q4')][string]$KvValues = 'q8',
    [Parameter(Mandatory)][string]$Model,         # ...\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    [Parameter(Mandatory)][string]$StockBuild,    # folder with llama-server.exe + ggml-cuda/ggml-hip DLLs
    [string]$AsymBuild = '',                      # same, built with the q8_0-q4_0 kernel (needed for -KvValues q4)
    [Parameter(Mandatory)][string]$RocmBin,       # folder(s) with amdhip64 / amd_comgr DLLs, ';'-separated
    [string]$CudaBin = ''                         # CUDA runtime bin, if not already on PATH
)
$build = if ($KvValues -eq 'q4') { $AsymBuild } else { $StockBuild }
if (-not $build) { throw "-KvValues q4 needs -AsymBuild (a build with the q8_0-q4_0 flash-attention kernel)" }
$env:PATH = ((@($RocmBin, $CudaBin, $build) | Where-Object { $_ }) -join ';') + ";$env:PATH"
$ctv = if ($KvValues -eq 'q4') { 'q4_0' } else { 'q8_0' }
$srvArgs = @('-m', $Model, '--host', '127.0.0.1', '--port', "$Port", '--device', 'CUDA0,ROCm0', '-ngl', '99', '-fit', 'off',
          # Split tuned for 8 GB + 12 GB cards (re-tune -ts for yours). The n-gram table goes to RAM (read from
          # disk on demand). Recent builds honour only the LAST -ot, so put every rule in ONE comma-separated -ot,
          # e.g. -ot 'per_layer_token_embd=CPU,blk\.(3[5-9])\.ffn_.*_exps.*=CPU' to also move some experts to RAM.
          '-ts', '13,27', '-ot', 'per_layer_token_embd=CPU',
          '--load-mode', 'mmap', '--lazy-mode', 'on', '--no-repack', '--no-mmproj',
          '-fa', 'on', '-c', "$Context", '-ctk', 'q8_0', '-ctv', $ctv, '-np', '1', '-ub', '512',
          '--jinja', '--reasoning-format', 'deepseek', '--metrics',
          '--spec-type', 'ngram-mod', '--spec-ngram-mod-n-max', '128')
& "$build\llama-server.exe" @srvArgs
exit $LASTEXITCODE
