@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=%CUDA_PATH%\bin;%PATH%"
"C:\AI\flash-next-test\Strata\.venv\Scripts\cmake.exe" -S "C:/AI/llama-src-qwen4-latest" -B "C:/AI/llama-kvmix-cuda2" -G Ninja "-DCMAKE_MAKE_PROGRAM=C:/AI/flash-next-test/Strata/.venv/Scripts/ninja.exe" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16"
echo CONFIGURE2_EXIT=%ERRORLEVEL%
