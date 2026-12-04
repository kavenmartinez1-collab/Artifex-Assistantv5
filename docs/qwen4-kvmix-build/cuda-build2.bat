@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "INCLUDE=C:\AI\nvml-stub;%INCLUDE%"
echo === CUDA2 build start %TIME% ===
"C:\AI\flash-next-test\Strata\.venv\Scripts\ninja.exe" -C "C:/AI/llama-kvmix-cuda2" ggml-cuda
echo === CUDA2 build exit %ERRORLEVEL% %TIME% ===
dir "C:\AI\llama-kvmix-cuda2\bin\ggml-cuda.dll"
