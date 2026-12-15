#!/bin/bash
# Project 1 main run: 4 llama-server instances (one per GTX 1080 Ti), Qwen3-8B Q4_K_M,
# then all six methods on 500 HotpotQA questions. Needs ada/setup.sh first.
#SBATCH -J okf-p1
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 16
#SBATCH --gres=gpu:4
#SBATCH --mem=60G
#SBATCH -t 08:00:00
#SBATCH -o /home2/amalraj.m/ada-jobs/okf-p1-%j.out
#SBATCH --nodelist=gnode047
set -e
module load u22/cuda/12.4
B=$HOME/okf
source $B/venv/bin/activate
N=${1:-500}
URLS=""
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g $B/llama.cpp/build/bin/llama-server -m $B/models/Qwen3-8B-Q4_K_M.gguf \
    -ngl 99 -c 32768 -np 4 --jinja --port $((8100+g)) --host 127.0.0.1 > $B/server$g.log 2>&1 &
  URLS="$URLS,http://127.0.0.1:$((8100+g))/v1"
done
trap 'kill $(jobs -p) 2>/dev/null' EXIT
for g in 0 1 2 3; do
  until curl -sf http://127.0.0.1:$((8100+g))/health >/dev/null; do sleep 5; done
done
echo "servers up $(date) on $(hostname)"
# llama.cpp falls back to the CPU when CUDA fails to start (seen on gnode011 and gnode042; gnode047, 008, 084 worked); stop instead of crawling
if grep -l "failed to initialize CUDA" $B/server*.log; then echo "CUDA failed, aborting"; exit 1; fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$2 < 4000 {bad=1} END {exit bad}' \
  || { echo "a GPU holds no model, aborting"; nvidia-smi; exit 1; }
export OKF_LLM_URL=${URLS#,} OKF_LLM_MODEL=qwen3-8b-q4km
cd $HOME/okf-rag-lab
nvidia-smi --query-gpu=index,name,memory.used --format=csv
python p1_okf_vs_rag/run.py --n $N --workers 16 \
  --methods closed,bm25,dense,okf-plain,okf-llm,okf-llm+src
echo "done $(date)"
