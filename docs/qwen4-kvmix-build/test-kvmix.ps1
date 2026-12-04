$run='C:\AI\llama-kvmix-run'
$rocmsdk='C:\AI\flash-next-test\Strata\.rocm-win\Lib\site-packages'
$env:PATH="$rocmsdk\_rocm_sdk_core\bin;$rocmsdk\_rocm_sdk_libraries\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;$run;$env:PATH"
$model='C:\AI\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$a=@('-m',$model,'--host','127.0.0.1','--port','8099','--device','CUDA0,ROCm0','-ngl','99','-fit','off',
  # ONE comma-joined -ot (only the last -ot counts): n-gram table + experts of blk 35-39 to RAM, else the 12 GB card spills
  '-ts','13,27','-ot','per_layer_token_embd=CPU,blk\.(3[5-9])\.ffn_.*_exps.*=CPU',
  '--load-mode','mmap','--lazy-mode','on','--no-repack','--no-mmproj',
  '-fa','on','-c','8192','-ctk','q8_0','-ctv','q4_0','-np','1','-ub','512',
  '--jinja','--reasoning-format','deepseek','--metrics','-lv','3',
  # ngram-mod speculation: ~3x decode when the model re-emits text already in context (code rewrites)
  '--spec-type','ngram-mod','--spec-ngram-mod-n-max','128')
& "$run\llama-server.exe" @a
