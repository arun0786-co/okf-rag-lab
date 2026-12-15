#!/bin/bash
# One-time setup on an ada GPU node: llama.cpp server for sm_61 (GTX 1080 Ti),
# the Qwen3-8B Q4_K_M model, and a python env for the client. Lives in ~/okf.
#SBATCH -J okf-setup
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -t 01:30:00
#SBATCH -o /home2/amalraj.m/ada-jobs/okf-setup-%j.out
set -e
module load u22/cuda/12.4
B=$HOME/okf
mkdir -p $B/models
[ -d $B/venv ] || python3 -m venv $B/venv
source $B/venv/bin/activate
pip install -q --timeout 120 --retries 10 -U pip cmake ninja
pip install -q --timeout 120 --retries 10 torch --index-url https://download.pytorch.org/whl/cpu
pip install -q --timeout 120 --retries 10 pyyaml numpy pyarrow httpx sentence-transformers pytest
cd $B
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp && git log -1 --format='llama.cpp %H %cd'
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_CURL=OFF
cmake --build build --target llama-server -j 8
M=$B/models/Qwen3-8B-Q4_K_M.gguf
[ -s $M ] || curl -sSL -o $M https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
sha256sum $M
cd $HOME/okf-rag-lab && PYTHONPATH=. python -m pytest -q tests
echo SETUP-OK
