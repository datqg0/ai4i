@echo off
setlocal
cd /d "%~dp0"
set "AI4I_LORA_PATH=%~dp0models\adapters\ai4i_qwen3_lora.gguf"
if not exist "%AI4I_LORA_PATH%" (
    echo Missing adapter "%AI4I_LORA_PATH%".
    exit /b 1
)
set "PYTHONPATH=%~dp0work\llama_vulkan"
set "GGML_VK_VISIBLE_DEVICES=1"
set "AI4I_HOST=127.0.0.1"
if not defined AI4I_PORT set "AI4I_PORT=8000"
set "AI4I_BACKEND=llamacpp"
if not defined TESSDATA_PREFIX if exist "%~dp0work\tessdata\vie.traineddata" set "TESSDATA_PREFIX=%~dp0work\tessdata"
set "AI4I_MAX_MODEL_LEN=2048"
set "AI4I_EMBED_BACKEND=none"
set "AI4I_RERANK_ENABLED=0"
set "AI4I_SINGLE_LOW_CONF_MARGIN=0.30"
if exist "%~dp0models\vlm\*.gguf" (
    set "AI4I_VLM_ENABLED=1"
    set "AI4I_VLM_NAME=Qwen/Qwen3-VL-2B-Instruct"
    set "AI4I_VLM_PARAMS_B=2.13"
    set "AI4I_VLM_N_GPU_LAYERS=0"
    if not defined AI4I_VLM_MAX_SIDE set "AI4I_VLM_MAX_SIDE=640"
    if not defined AI4I_VLM_MAX_TOKENS set "AI4I_VLM_MAX_TOKENS=120"
)
echo AI4I chat will be available at http://127.0.0.1:%AI4I_PORT%/
"%~dp0work\.venv-rag\Scripts\python.exe" -m src.server
