#!/bin/bash
#SBATCH --job-name=tb_oldeval_base_s0
#SBATCH --nodelist=gpu4
#SBATCH --partition=compute-gpu4
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/home/skavlak/finetuning/logs/oldeval_base_s0_%j.log
#SBATCH --error=/home/skavlak/finetuning/logs/oldeval_base_s0_%j.err

mkdir -p /home/skavlak/finetuning/logs
export CUDA_HOME=/home/skavlak/miniconda3/envs/autorag
export TRITON_CACHE_DIR=/tmp/triton_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/uss/skavlak/hf_models
export HF_TOKEN=$(cat /home/skavlak/.cache/huggingface/token)

PYTHON=/home/skavlak/venv/bin/python3

echo "=== oldeval untouched base model (no CPT, no SFT) shard 0/2 on old 800-Q mcq_eval.jsonl ==="
$PYTHON /home/skavlak/finetuning/5_evaluation/2_inference/evaluate_emcqa.py \
    --mcq        "/uss/skavlak/version_3/mcq_eval.jsonl" \
    --model      "meta-llama/Llama-3.1-8B-Instruct" \
    --tokenizer  "meta-llama/Llama-3.1-8B-Instruct" \
    --out        "/uss/skavlak/version_3/eval_results/oldeval_base_shard0.jsonl" \
    --batch-size 32 \
    --randomize-answers --seed 42 --resume \
    --shard-id 0 --num-shards 2
status=$?
if [ $status -ne 0 ]; then
    echo "SHARD 0 FAILED, exit $status"
    exit $status
fi
echo "oldeval_base_shard0 complete."
