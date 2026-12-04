$rocmdev='C:\AI\flash-next-test\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
$env:PATH="C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64;C:\AI\flash-next-test\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin;C:\AI\flash-next-test\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_libraries\bin;$rocmdev\bin;$rocmdev\lib\llvm\bin;$env:PATH"
$ninja='C:\AI\flash-next-test\Strata\.venv\Scripts\ninja.exe'
Write-Output "=== HIP2 build start $(Get-Date -Format s) ==="
& $ninja -C 'C:\AI\llama-kvmix-hip2' llama-server
Write-Output "=== HIP2 build exit $LASTEXITCODE at $(Get-Date -Format s) ==="
Get-ChildItem 'C:\AI\llama-kvmix-hip2\bin\llama-server.exe','C:\AI\llama-kvmix-hip2\bin\ggml-hip.dll' -ErrorAction SilentlyContinue | Select-Object Name,@{n='MB';e={[math]::Round($_.Length/1MB,1)}}
