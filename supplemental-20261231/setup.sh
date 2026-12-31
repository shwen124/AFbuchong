#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PIP_DISABLE_PIP_VERSION_CHECK=1
py="${PYTHON:-python3.12}"
"$py" -c 'import sys; assert sys.version_info[:2] == (3,12), "Python 3.12 required"'
python_env(){
 local target=.venvs/$1
 if [[ ! -x "$target/bin/python" ]]; then "$py" -m venv "$target"; fi
 local v="$target/bin/python"
 "$v" -m pip install 'pip>=24.2'
 "$v" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128'
 "$v" -m pip install "transformers==$2" "huggingface-hub==$3" "accelerate==1.12.0" "peft==0.18.0" "bitsandbytes==0.49.1" "tokenizers==0.22.1" "numpy==2.2.6" "scipy==1.15.3" "datasets==4.4.2" "sentencepiece==0.2.0" "safetensors==0.7.0" pillow protobuf einops "${@:4}"
 "$v" -m pip check
 "$v" -B -c 'import importlib,sys; sys.path[:0]=["srcs/www488_baselines"]; import launch,measurement,pane,apneap,revs_edit,ldede; print(launch.torch.__version__,launch.peft.__version__,launch.transformers.__version__)'
}
if [[ -d models/llama3-8B || -d models/qwen3-8b-base ]];then python_env default 4.57.3 0.36.0;fi
if [[ -d models/ministral-3-8b-base ]];then python_env ministral3 5.0.0rc0 1.24.0 'mistral-common==1.11.7';fi
"$py" -B srcs/www488_baselines/run_remaining.py --dry-run
