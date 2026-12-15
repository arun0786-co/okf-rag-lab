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
# source sent from the Mac (ada's git clone drops on this network)
[ -f llama.cpp/CMakeLists.txt ] || { rm -rf llama.cpp; tar xzf $B/llama.cpp.tar.gz; }
# macOS tar metadata files (._x.cu) break the CUDA glob; drop them and any build that saw them
if find llama.cpp -name '._*' | grep -q .; then find llama.cpp -name '._*' -delete; rm -rf llama.cpp/build; fi
cd llama.cpp && echo "llama.cpp $(cat COMMIT)"
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_CURL=OFF
cmake --build build --target llama-server -j 8
M=$B/models/Qwen3-8B-Q4_K_M.gguf
for i in $(seq 1 30); do
  curl -sSL -C - --retry 5 --retry-all-errors -o $M https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf && break
  sleep 10
done
sha256sum $M
cd $HOME/okf-rag-lab && PYTHONPATH=. python -m pytest -q tests
echo SETUP-OK
